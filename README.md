# Occlusion-Aware Safe Navigation for Unitree Go2 in MuJoCo 4.1

A hierarchical reinforcement learning benchmark for **safe blind-corner human–robot navigation** on a 3D Unitree Go2 quadruped in **MuJoCo 4.1**, comparing a standard goal-directed **Baseline PPO** against an **Occlusion- & Risk-Aware PPO** planner.

<img src="assets/training_curves.png" alt="PPO Training Convergence Curves" width="100%">

> **Demo Video**: Watch `assets/showcase_split.mp4` — Left: Baseline PPO squeezes past the emerging pedestrian at `0.57 m`; Right: Risk-Aware PPO yields proactively with `1.03 m` clearance and smoothly completes the turn to the green goal pad.

## 1. Motivation & Hierarchical Architecture

Indoor mobile robots frequently encounter **line-of-sight occlusions** at hallway corners where pedestrians emerge abruptly. Pure goal-progress RL policies tend to hug the inner corner wall, violating human social-comfort and safety margins.

We decouple locomotion from navigation via a clean two-layer hierarchy:
- **High-Level Planner (Learned via PPO)**: Takes a 13-D observation—relative sub-goal `(dx, dy)`, ego velocity `(vx, wz)`, top-mounted 5-ray `±75°` LiDAR (`mjSENS_RANGEFINDER`), visibility-gated pedestrian relative coordinates, and corridor phase—and outputs normalized velocity commands `[vx, wz]`.
- **Low-Level Controller**: Combines a 12-DoF PD diagonal trotting gait with a 6-DoF attitude/velocity tracking stabilizer while preserving physical wall and obstacle contacts in MuJoCo.
- **Procedural Scene (`MjSpec`)**: Built programmatically on top of the official Unitree Go2 3D model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), adding an L-shaped blind-corner corridor, a randomized dynamic pedestrian, and top-mounted LiDAR sensors.

## 2. Quantitative Results (50 Paired Unseen Test Seeds)

Both policies are trained from scratch for **200,000 timesteps** using 4-core parallel `SubprocVecEnv` PPO (`explained_variance = 0.997`) and evaluated on the exact same 50 unseen seeds (`100–149`, randomized start pose, pedestrian speed `0.45–0.65 m/s`, and emergence offset):

| Metric (50 Paired Episodes) | Baseline PPO | Risk-Aware PPO (Ours) | Delta |
| :--- | :---: | :---: | :---: |
| **Success Rate** | 100.0% | 100.0% | Strong baseline maintained |
| **Collision Rate** | 0.0% | 0.0% | Zero physical collisions |
| **Avg. Min Pedestrian Clearance** | 0.57 m | **1.03 m** | **+80.7% safety margin** |
| **Avg. Travel Time** | **9.20 s** | 10.04 s | +0.84 s (+9.1% time cost) |

**Key Takeaway**: Incorporating blind-corner occlusion risk and proactive clearance shaping achieves a clear **Safety–Efficiency Pareto improvement**—boosting minimum human–robot clearance by **80.7%** at the cost of only **9.1%** additional travel time.

## 3. Quick Start

```bash
# Python 3.11+ required for MuJoCo 4.1
pip install -r requirements.txt

# Train both Baseline & Risk-Aware PPO (4-core parallel, ~3-4 min on CPU)
# Automatically outputs eval_summary.json, training_curves.png, and showcase_split.mp4
python train_parallel.py
