# Franka Flow Matching Minimal

Minimal, self-contained **Imitation Learning** implementation on a 7-DOF Franka Panda robotic arm in MuJoCo, focusing on only **two core concepts**:
1. **Action Chunking** (`obs_horizon=2`, `pred_horizon=16`, `exec_horizon=8`)
2. **Flow Matching** (linear interpolation velocity field $v_\theta(x_t, t, \text{cond}) \approx x_1 - x_0$ + 10-step Euler ODE sampling)

No camera encoder, no Hydra configs, and no complex diffusion noise schedules — the entire training + evaluation + GIF pipeline fits in one ~225-line script (`train_flow.py`) and runs end-to-end in **~74 seconds on Apple Silicon (MPS)**.

![Minimal Flow Matching Demo](flow_minimal_demo.gif)

---

## Results (40 Unseen Randomized Episodes, Single Seed)

| Model | Data | Training Hardware & Time | Success Rate |
| :--- | :--- | :--- | :--- |
| `FlowMatchingMLP` (3-layer 256-dim, raw scalar `t`) | 200 demos (13,692 chunks) | Mac MPS, 120 epochs (22s) | 4 / 40 (10.0%) |
| `FlowMatchingMLP` (512-dim Residual + LayerNorm + 32-dim sin/cos `t`) | 200 demos (13,692 chunks) | Mac MPS, 250 epochs (48.5s) | **39 / 40 (97.5%)** — Red: 19/20, Blue: 20/20 |

- **Observation (`11-D`)**: `[ee_pos(3), gripper(1), red_cube(3), blue_cube(3), task_id(1)]` stacked over 2 frames (`cond = 22-D`).
- **Action Chunk (`64-D`)**: 16 future steps × `[target_ee_xyz(3), gripper(1)]`, converted to 7-DOF joint targets via damped least-squares Jacobian IK.
- **Model size**: ~1.15M parameters (`flow_minimal.pt`, 4.4 MB).

---

## Repository Structure

```text
├── env_minimal.py          # 7-DOF Franka MuJoCo env (11-D state) + 7-phase scripted expert
├── train_flow.py           # Collect 200 demos -> train Flow Matching -> eval 40 episodes -> save GIF
├── demo.py                 # Interactive 3D MuJoCo viewer using flow_minimal.pt
├── flow_minimal.pt         # Pretrained checkpoint (97.5% on 40 unseen episodes)
├── flow_minimal_demo.gif   # Recorded red & blue pick-and-place rollout
├── scene_pick_place.xml    # MuJoCo scene definition
└── assets/                 # Official mujoco_menagerie Franka Emika Panda model
```

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Train from scratch + evaluate 40 unseen episodes + render GIF (~74s on Mac MPS)
python train_flow.py

# 2. Launch interactive 3D viewer (macOS uses mjpython; Linux/Windows use python)
mjpython demo.py
```

---

## Related Projects
- **Visuomotor RGB Version (BC vs. Diffusion Policy vs. Flow Matching)**: [Franka-Visuomotor-Policy-Comparison](https://github.com/kaorison/Franka-Visuomotor-Policy-Comparison)
- **Reinforcement Learning (SAC vs. PPO)**: [SAC-vs-PPO-Robotic-Arm-Comparison](https://github.com/kaorison/SAC-vs-PPO-Robotic-Arm-Comparison)
