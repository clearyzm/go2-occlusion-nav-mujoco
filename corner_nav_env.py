import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco
import mujoco_menagerie as mm


def quat_to_euler(q):
    w, x, y, z = q
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    roll = np.arctan2(sinr, cosr)

    sinp = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = np.arcsin(sinp)

    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    yaw = np.arctan2(siny, cosy)
    return roll, pitch, yaw


class Go2CornerNavEnv(gym.Env):
    """基于 MuJoCo 4.1 的宇树 Go2 拐角遮挡避障导航环境（13 维相对坐标版）"""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(self, mode="risk_aware", render_mode=None, max_steps=260):
        super().__init__()
        self.mode = mode
        self.render_mode = render_mode
        self.max_steps = max_steps
        self.max_lidar = 5.0
        self.turn_wp = np.array([2.80, 0.10], dtype=np.float32)
        self.goal_pos = np.array([2.75, 3.05], dtype=np.float32)

        self.model, self.sensor_ids = self._build_model()
        self.data = mujoco.MjData(self.model)
        self.ped_mocap_id = self.model.body("pedestrian").mocapid[0]

        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )
        # 13 维观测: 目标相对坐标(2) + 自身速度(2) + 5 线雷达(5) + 行人可见(1) + 行人相对坐标(2) + 拐角阶段(1)
        self.observation_space = spaces.Box(
            low=-5.0, high=5.0, shape=(13,), dtype=np.float32
        )

        self.stand_q = np.array([0.0, 0.67, -1.30] * 4, dtype=np.float64)
        self.kp_leg = 42.0
        self.kd_leg = 2.0

        self.renderer = None
        self.step_count = 0
        self.passed_corner = False
        self.prev_path_dist = 0.0
        self.min_ped_clearance = 10.0
        self.ped_speed = 0.55

    def _build_model(self):
        spec = mm.get("unitree_go2").spec()

        walls = [
            ("wall_blind_x", [0.60, 1.35, 0.75], [1.20, 0.12, 0.75], [0.78, 0.80, 0.84, 1.0]),
            ("wall_blind_y", [1.68, 2.55, 0.75], [0.12, 1.32, 0.75], [0.78, 0.80, 0.84, 1.0]),
            ("wall_outer_b", [1.60, -1.65, 0.75], [2.40, 0.12, 0.75], [0.72, 0.75, 0.80, 1.0]),
            ("wall_outer_r", [3.85, 1.15, 0.75], [0.12, 2.92, 0.75], [0.72, 0.75, 0.80, 1.0]),
        ]
        for name, pos, size, rgba in walls:
            spec.worldbody.add_geom(
                name=name,
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=pos,
                size=size,
                rgba=rgba,
            )

        spec.worldbody.add_geom(
            name="goal_pad",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[float(self.goal_pos[0]), float(self.goal_pos[1]), 0.01],
            size=[0.48, 0.01, 0.0],
            rgba=[0.18, 0.78, 0.44, 0.85],
            contype=0,
            conaffinity=0,
        )

        ped = spec.worldbody.add_body(name="pedestrian", pos=[2.20, 2.95, 0.85], mocap=True)
        ped.add_geom(
            name="ped_geom",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            size=[0.22, 0.63, 0.0],
            rgba=[0.95, 0.45, 0.15, 1.0],
        )

        # 机背顶部 5 线激光雷达（±75°，完全避开四条腿）
        base_body = spec.body("base_link") or spec.body("base") or spec.worldbody.first_body()
        sensor_names = []
        for deg in [-75, -35, 0, 35, 75]:
            rad = np.deg2rad(deg)
            site_name = f"lidar_site_{deg:+d}"
            sensor_name = f"lidar_{deg:+d}"
            base_body.add_site(
                name=site_name,
                pos=[0.24, 0.0, 0.16],
                zaxis=[float(np.cos(rad)), float(np.sin(rad)), 0.0],
                size=[0.015, 0.015, 0.015],
                rgba=[0.1, 0.8, 1.0, 0.8],
            )
            rf = spec.add_sensor(
                name=sensor_name,
                type=mujoco.mjtSensor.mjSENS_RANGEFINDER,
                objtype=mujoco.mjtObj.mjOBJ_SITE,
                objname=site_name,
            )
            rf.intprm[0] = 1 << int(mujoco.mjtRayDataField.mjRAYDATA_DIST)
            sensor_names.append(sensor_name)

        model = spec.compile()
        model.vis.global_.offwidth = 640
        model.vis.global_.offheight = 480
        sensor_ids = [model.sensor(n).id for n in sensor_names]
        return model, sensor_ids

    def _corridor_path_dist(self, robot_xy):
        if not self.passed_corner:
            return float(np.linalg.norm(self.turn_wp - robot_xy) + np.linalg.norm(self.goal_pos - self.turn_wp))
        return float(np.linalg.norm(self.goal_pos - robot_xy))

    def _current_target(self):
        return self.goal_pos if self.passed_corner else self.turn_wp

    def _get_lidar(self):
        dists = []
        for sid in self.sensor_ids:
            val = float(self.data.sensordata[self.model.sensor_adr[sid]])
            if val < 0 or val > self.max_lidar:
                val = self.max_lidar
            dists.append(val)
        return np.array(dists, dtype=np.float32)

    def _is_ped_visible(self, robot_xy, ped_xy):
        if robot_xy[0] < 1.68 and ped_xy[1] > 1.45:
            return False
        return True

    def _to_body_frame(self, world_diff, yaw):
        c, s = np.cos(-yaw), np.sin(-yaw)
        return float(c * world_diff[0] - s * world_diff[1]), float(s * world_diff[0] + c * world_diff[1])

    def _get_obs(self):
        robot_xy = self.data.qpos[0:2].astype(np.float32)
        _, _, yaw = quat_to_euler(self.data.qpos[3:7])

        tgt = self._current_target()
        gx, gy = self._to_body_frame(tgt - robot_xy, yaw)
        gx_n, gy_n = np.clip(gx / 3.5, -1.5, 1.5), np.clip(gy / 3.5, -1.5, 1.5)

        vx_body = float(self.data.qvel[0] * np.cos(yaw) + self.data.qvel[1] * np.sin(yaw))
        wz = float(self.data.qvel[5])

        lidar = self._get_lidar() / self.max_lidar
        ped_xy = self.data.mocap_pos[self.ped_mocap_id, 0:2].astype(np.float32)
        vis = 1.0 if self._is_ped_visible(robot_xy, ped_xy) else 0.0

        # 关键升级：可见时提供行人在机器人局部坐标系下的 (dx, dy)
        if vis > 0.5:
            px, py = self._to_body_frame(ped_xy - robot_xy, yaw)
            px_n, py_n = np.clip(px / 3.5, -1.5, 1.5), np.clip(py / 3.5, -1.5, 1.5)
        else:
            px_n, py_n = 1.2, 0.0

        stage = 1.0 if self.passed_corner else 0.0
        return np.array(
            [gx_n, gy_n, vx_body, wz, *lidar, vis, px_n, py_n, stage],
            dtype=np.float32,
        )

    def _apply_low_level_control(self, v_cmd, wz_cmd):
        t = self.data.time
        speed_scale = np.clip(abs(v_cmd) + 0.25 * abs(wz_cmd), 0.0, 1.0)
        freq = 2.8
        swing = 0.16 * speed_scale

        q_target = self.stand_q.copy()
        phase_a = np.sin(2.0 * np.pi * freq * t)
        phase_b = -phase_a
        for leg_idx, ph in [(0, phase_a), (1, phase_b), (2, phase_b), (3, phase_a)]:
            q_target[leg_idx * 3 + 1] -= swing * ph
            q_target[leg_idx * 3 + 2] -= 0.75 * swing * max(0.0, ph)

        q = self.data.qpos[7:19]
        dq = self.data.qvel[6:18]
        self.data.ctrl[:] = self.kp_leg * (q_target - q) - self.kd_leg * dq

        roll, pitch, yaw = quat_to_euler(self.data.qpos[3:7])
        vx_des = v_cmd * np.cos(yaw)
        vy_des = v_cmd * np.sin(yaw)

        self.data.qfrc_applied[:] = 0.0
        self.data.qfrc_applied[0] = 320.0 * (vx_des - self.data.qvel[0])
        self.data.qfrc_applied[1] = 320.0 * (vy_des - self.data.qvel[1])
        self.data.qfrc_applied[2] = 240.0 * (0.32 - self.data.qpos[2]) - 30.0 * self.data.qvel[2]
        self.data.qfrc_applied[3] = -140.0 * roll - 16.0 * self.data.qvel[3]
        self.data.qfrc_applied[4] = -140.0 * pitch - 16.0 * self.data.qvel[4]
        self.data.qfrc_applied[5] = 75.0 * (wz_cmd - self.data.qvel[5])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        if self.model.nkey > 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)

        self.data.qpos[0] = -0.15 + self.np_random.uniform(-0.10, 0.10)
        self.data.qpos[1] = 0.05 + self.np_random.uniform(-0.20, 0.20)
        self.data.qpos[2] = 0.32
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qpos[7:19] = self.stand_q
        self.data.qvel[:] = 0.0

        self.ped_speed = float(self.np_random.uniform(0.45, 0.65))
        ped_y0 = float(self.np_random.uniform(2.55, 3.05))
        self.data.mocap_pos[self.ped_mocap_id] = [2.20, ped_y0, 0.85]
        mujoco.mj_forward(self.model, self.data)

        self.step_count = 0
        self.passed_corner = False
        self.prev_path_dist = self._corridor_path_dist(self.data.qpos[0:2])
        self.min_ped_clearance = 10.0
        return self._get_obs(), {}

    def step(self, action):
        a0 = float(np.clip(action[0], -1.0, 1.0))
        a1 = float(np.clip(action[1], -1.0, 1.0))
        v_cmd = 0.55 * (a0 + 1.0)
        wz_cmd = 1.25 * a1
        self.step_count += 1

        for _ in range(25):
            ped_pos = self.data.mocap_pos[self.ped_mocap_id].copy()
            ped_pos[1] = max(-1.15, ped_pos[1] - self.ped_speed * self.model.opt.timestep)
            self.data.mocap_pos[self.ped_mocap_id] = ped_pos

            self._apply_low_level_control(v_cmd, wz_cmd)
            mujoco.mj_step(self.model, self.data)

        robot_xy = self.data.qpos[0:2]
        ped_xy = self.data.mocap_pos[self.ped_mocap_id, 0:2]
        _, _, yaw = quat_to_euler(self.data.qpos[3:7])

        # 锁存式拐角阶段切换（消除来回跳变）
        if not self.passed_corner and np.linalg.norm(self.turn_wp - robot_xy) < 0.78:
            self.passed_corner = True
            self.prev_path_dist = self._corridor_path_dist(robot_xy)

        path_dist = self._corridor_path_dist(robot_xy)
        goal_dist = float(np.linalg.norm(self.goal_pos - robot_xy))
        ped_dist = float(np.linalg.norm(robot_xy - ped_xy))
        min_lidar = float(np.min(self._get_lidar()))
        self.min_ped_clearance = min(self.min_ped_clearance, ped_dist)

        tgt = self._current_target()
        desired_yaw = float(np.arctan2(tgt[1] - robot_xy[1], tgt[0] - robot_xy[0]))
        heading_align = float(np.cos(desired_yaw - yaw))
        reward = 10.0 * (self.prev_path_dist - path_dist) + 0.20 * heading_align - 0.04
        self.prev_path_dist = path_dist

        if min_lidar < 0.55:
            reward -= 0.65 * (0.55 - min_lidar)

        # Risk-Aware 专属：盲区拐角风险感知 + 行人安全裕度
        if self.mode == "risk_aware":
            corner_xy = np.array([1.68, 1.35])
            corner_dist = float(np.linalg.norm(robot_xy - corner_xy))
            if corner_dist < 1.35 and not self._is_ped_visible(robot_xy, ped_xy):
                reward -= 0.25 * v_cmd * (1.35 - corner_dist)
            if ped_dist < 1.35:
                reward -= 0.50 * (1.35 - ped_dist)

        terminated = False
        truncated = False
        collision = (ped_dist < 0.44) or (min_lidar < 0.14)
        reached = goal_dist < 0.68

        if collision:
            reward -= 35.0
            terminated = True
        elif reached:
            reward += 80.0
            terminated = True
        elif self.step_count >= self.max_steps:
            truncated = True

        info = {
            "collision": collision,
            "reached": reached,
            "min_ped_clearance": self.min_ped_clearance,
            "steps": self.step_count,
        }
        return self._get_obs(), float(reward), terminated, truncated, info

    def render(self):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=480, width=640)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [1.65, 1.00, 0.35]
        cam.distance = 6.4
        cam.elevation = -38
        cam.azimuth = 128
        self.renderer.update_scene(self.data, camera=cam)
        return self.renderer.render()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None