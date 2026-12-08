import json
import numpy as np
import imageio.v2 as imageio
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from corner_nav_env import Go2CornerNavEnv


class VecRewardLogger(BaseCallback):
    def __init__(self, n_envs: int):
        super().__init__()
        self.cur = np.zeros(n_envs, dtype=np.float64)
        self.ep_steps = []
        self.ep_rewards = []

    def _on_step(self) -> bool:
        self.cur += self.locals["rewards"]
        for i, done in enumerate(self.locals["dones"]):
            if done:
                self.ep_steps.append(self.num_timesteps)
                self.ep_rewards.append(float(self.cur[i]))
                self.cur[i] = 0.0
        return True


def train_parallel(mode: str, total_timesteps: int = 200000, n_envs: int = 4):
    print(f"\n========== 4 核并行训练 [{mode}] PPO（共 {total_timesteps} 步）==========")
    vec_env = make_vec_env(
        Go2CornerNavEnv,
        n_envs=n_envs,
        seed=42,
        vec_env_cls=SubprocVecEnv,
        env_kwargs={"mode": mode},
    )
    cb = VecRewardLogger(n_envs)
    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=128,
        n_epochs=10,
        gamma=0.99,
        ent_coef=0.003,
        seed=42,
        verbose=1,
    )
    model.learn(total_timesteps=total_timesteps, callback=cb)
    model.save(f"ppo_{mode}_v2")
    vec_env.close()
    return model, cb.ep_steps, cb.ep_rewards


def evaluate_50(model, mode: str):
    env = Go2CornerNavEnv(mode=mode)
    records = []
    for seed in range(100, 150):
        obs, _ = env.reset(seed=seed)
        done, info = False, {}
        while not done:
            act, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(act)
            done = term or trunc
        records.append((seed, info))
    env.close()

    summary = {
        "success_rate_pct": round(100.0 * float(np.mean([r[1]["reached"] for r in records])), 1),
        "collision_rate_pct": round(100.0 * float(np.mean([r[1]["collision"] for r in records])), 1),
        "avg_min_clearance_m": round(float(np.mean([r[1]["min_ped_clearance"] for r in records])), 2),
        "avg_travel_time_s": round(float(np.mean([r[1]["steps"] * 0.05 for r in records])), 2),
    }
    return summary, records


def record_rollout(model, mode: str, seed: int):
    env = Go2CornerNavEnv(mode=mode, render_mode="rgb_array")
    obs, _ = env.reset(seed=seed)
    frames = [env.render()]
    done, info = False, {}
    while not done:
        act, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(act)
        frames.append(env.render())
        done = term or trunc
    env.close()
    return frames, info


def save_split_video(fl, il, fr, ir, out_path):
    n = max(len(fl), len(fr))
    bar_h = 48  # 480 + 48 = 528 (16 的整数倍，零编码警告)
    left_tag = f"Baseline PPO | Success: {il['reached']} | Min Dist: {il['min_ped_clearance']:.2f}m"
    right_tag = f"Risk-Aware PPO (Ours) | Success: {ir['reached']} | Min Dist: {ir['min_ped_clearance']:.2f}m"

    def stamp(frame, text, bg):
        h, w, _ = frame.shape
        c = Image.new("RGB", (w, h + bar_h), bg)
        c.paste(Image.fromarray(frame), (0, bar_h))
        ImageDraw.Draw(c).text((16, 17), text, fill=(245, 245, 245))
        return np.array(c)

    out = []
    for i in range(n):
        hl = stamp(fl[min(i, len(fl) - 1)], left_tag, (72, 32, 32))
        hr = stamp(fr[min(i, len(fr) - 1)], right_tag, (24, 62, 46))
        out.append(np.concatenate([hl, hr], axis=1))
    imageio.mimsave(out_path, out, fps=20)
    print(f"已导出分屏 3D 视频：{out_path}（共 {len(out)} 帧）")


def plot_curves(sb, rb, sr, rr):
    def smooth(y, w=15):
        return np.convolve(y, np.ones(w) / w, mode="valid") if len(y) >= w else y

    plt.figure(figsize=(7.5, 4.2), dpi=150)
    yb, yr = smooth(rb), smooth(rr)
    plt.plot(sb[: len(yb)], yb, label="Baseline PPO", color="#64748b", linewidth=2.0)
    plt.plot(sr[: len(yr)], yr, label="Risk-Aware PPO (Ours)", color="#2563eb", linewidth=2.2)
    plt.xlabel("Training Timesteps")
    plt.ylabel("Smoothed Episode Return")
    plt.title("Unitree Go2 Occlusion-Aware Navigation (MuJoCo 4.1, 4-Core PPO)")
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.legend()
    plt.tight_layout()
    plt.savefig("training_curves.png")
    plt.close()


if __name__ == "__main__":
    model_b, sb, rb = train_parallel("baseline", total_timesteps=200000, n_envs=4)
    model_r, sr, rr = train_parallel("risk_aware", total_timesteps=200000, n_envs=4)

    plot_curves(sb, rb, sr, rr)

    sum_b, rec_b = evaluate_50(model_b, "baseline")
    sum_r, rec_r = evaluate_50(model_r, "risk_aware")

    with open("eval_summary.json", "w", encoding="utf-8") as f:
        json.dump({"baseline": sum_b, "risk_aware": sum_r}, f, indent=2)

    print("\n========== 50 局同随机种子最终定量对比 ==========")
    print("Baseline PPO  :", sum_b)
    print("Risk-Aware PPO:", sum_r)

    # 自动筛选最佳展示种子（Ours 成功，且 Baseline 碰撞或安全距更小）
    best_seed = None
    fail_seed = None
    for (seed, ib), (_, ir) in zip(rec_b, rec_r):
        if ir["reached"] and (ib["collision"] or not ib["reached"]) and best_seed is None:
            best_seed = seed
        if ir["collision"] and fail_seed is None:
            fail_seed = seed

    if best_seed is None:
        best_seed = next((s for s, ir in rec_r if ir["reached"]), 100)

    fl, il = record_rollout(model_b, "baseline", best_seed)
    fr, ir = record_rollout(model_r, "risk_aware", best_seed)
    save_split_video(fl, il, fr, ir, "showcase_split.mp4")

    if fail_seed is not None:
        fl2, il2 = record_rollout(model_b, "baseline", fail_seed)
        fr2, ir2 = record_rollout(model_r, "risk_aware", fail_seed)
        save_split_video(fl2, il2, fr2, ir2, "failure_case.mp4")

    print("\n全部完成！快把最终 50 局数据和 showcase_split.mp4 发我验收！")