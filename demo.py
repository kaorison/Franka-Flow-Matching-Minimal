from __future__ import annotations

import time
from collections import deque
from pathlib import Path

import mujoco.viewer
import numpy as np
import torch

from env_minimal import MinimalFrankaEnv, TASK_TEXTS
from train_flow import EXEC_HORIZON, FlowMatchingMLP, OBS_HORIZON, PRED_HORIZON


def main() -> None:
    root = Path(__file__).parent
    ckpt = torch.load(root / "flow_minimal.pt", map_location="cpu", weights_only=False)
    model = FlowMatchingMLP()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    c_min, c_scale = ckpt["c_min"], ckpt["c_scale"]
    a_min, a_scale = ckpt["a_min"], ckpt["a_scale"]

    env = MinimalFrankaEnv()
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        for ep in range(6):
            tid = ep % 2
            obs = env.reset(task_id=tid, seed=20000 + ep)
            hist = deque([obs] * OBS_HORIZON, maxlen=OBS_HORIZON)
            viewer.sync()
            print(f"[Demo {ep+1}/6] 指令: {TASK_TEXTS[tid]}")

            done, info = False, {"is_success": False, "step": 0}
            while not done and viewer.is_running():
                cond_np = np.concatenate(list(hist), axis=0)
                cond_t = torch.from_numpy(2.0 * (cond_np - c_min) / c_scale - 1.0).unsqueeze(0).float()
                chunk_n = model.sample(cond_t)[0].numpy()
                chunk = (0.5 * (chunk_n + 1.0) * a_scale + a_min).reshape(PRED_HORIZON, 4)

                for act in chunk[:EXEC_HORIZON]:
                    obs, done, info = env.step(act)
                    hist.append(obs)
                    viewer.sync()
                    time.sleep(0.03)
                    if done or not viewer.is_running():
                        break
            print(f"  -> {'成功' if info['is_success'] else '未完成'} (步数={info['step']})")
            time.sleep(0.6)
    env.close()


if __name__ == "__main__":
    main()
