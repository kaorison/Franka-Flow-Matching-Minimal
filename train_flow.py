from __future__ import annotations

import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, TensorDataset

from env_minimal import MinimalExpert, MinimalFrankaEnv, TASK_TEXTS

# =====================================================================
# 极简版核心超参数（只保留 2 个新知识点：Action Chunking + Flow Matching）
# =====================================================================
OBS_HORIZON = 2       # 看最近 2 帧状态
PRED_HORIZON = 16     # 一次性预测未来 16 步动作
EXEC_HORIZON = 8      # 执行前 8 步，再重新观测预测
NUM_DEMOS = 200       # 自动采集 200 条示范轨迹（100 红 + 100 蓝）
EPOCHS = 250          # 训练轮数
BATCH_SIZE = 256
INFER_STEPS = 10      # Flow Matching 10 步 Euler 积分


class FlowMatchingMLP(nn.Module):
    """极简 Flow Matching 策略网络（~45 行核心代码）：
    输入 (中间动作块 x_t, 时间 t, 最近 2 帧状态 cond) -> 输出速度场 v_theta。
    """

    def __init__(self, obs_dim: int = 11, act_dim: int = 4, hidden: int = 512) -> None:
        super().__init__()
        self.chunk_dim = PRED_HORIZON * act_dim  # 16 * 4 = 64
        self.t_dim = 32                          # 时间 t 用正弦/余弦编码成 32 维
        in_dim = self.chunk_dim + self.t_dim + OBS_HORIZON * obs_dim  # 64 + 32 + 22 = 118
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.Mish())
        self.block1 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.Mish(), nn.Linear(hidden, hidden))
        self.block2 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.Mish(), nn.Linear(hidden, hidden))
        self.out_proj = nn.Sequential(nn.LayerNorm(hidden), nn.Mish(), nn.Linear(hidden, self.chunk_dim))

    def _time_embed(self, t: torch.Tensor) -> torch.Tensor:
        half = self.t_dim // 2
        freqs = torch.exp(torch.linspace(0.0, -4.0, half, device=t.device))
        args = t * freqs * (2.0 * np.pi)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x_t: (B, 64), t: (B, 1), cond: (B, 22)
        h = self.in_proj(torch.cat([x_t, self._time_embed(t), cond], dim=-1))
        h = h + self.block1(h)
        h = h + self.block2(h)
        return self.out_proj(h)

    def compute_loss(self, cond: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        """核心训练公式：x_t = (1-t)*x0 + t*x1，最小化 ||v_theta(x_t, t, cond) - (x1 - x0)||^2"""
        b = x1.shape[0]
        x0 = torch.randn_like(x1)
        t = torch.rand((b, 1), device=x1.device)
        x_t = (1.0 - t) * x0 + t * x1
        target_v = x1 - x0
        pred_v = self.forward(x_t, t, cond)
        return F.mse_loss(pred_v, target_v)

    @torch.no_grad()
    def sample(self, cond: torch.Tensor, steps: int = INFER_STEPS) -> torch.Tensor:
        """核心推理公式：从纯噪声 x0 出发，按步长 dt = 1/steps 走 10 步 Euler 积分。"""
        b = cond.shape[0]
        x = torch.randn((b, self.chunk_dim), device=cond.device)
        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((b, 1), i * dt, device=cond.device)
            x = x + dt * self.forward(x, t, cond)
        return x.clamp(-1.0, 1.0)


def collect_chunks(num_demos: int = NUM_DEMOS) -> tuple[np.ndarray, np.ndarray]:
    """第 1 步：用专家脚本采集示范，并直接切成 (cond: 2帧状态, action_chunk: 16步动作)。"""
    env = MinimalFrankaEnv(seed=42)
    expert = MinimalExpert(env)
    conds, chunks = [], []
    collected = 0
    t0 = time.time()

    while collected < num_demos:
        obs = env.reset(task_id=collected % 2)
        expert.reset()
        ep_obs, ep_act = [], []
        done, info = False, {"is_success": False}
        while not done:
            act = expert.get_action().astype(np.float32)
            ep_obs.append(obs)
            ep_act.append(act)
            obs, done, info = env.step(act)

        if info["is_success"]:
            # 结尾补 4 帧稳态
            for _ in range(4):
                ep_obs.append(obs)
                ep_act.append(ep_act[-1].copy())
                obs, _, _ = env.step(ep_act[-1])
            n = len(ep_obs)
            for i in range(n):
                o_seq = [ep_obs[max(0, i - OBS_HORIZON + 1 + k)] for k in range(OBS_HORIZON)]
                a_seq = [ep_act[min(n - 1, i + k)] for k in range(PRED_HORIZON)]
                conds.append(np.concatenate(o_seq, axis=0))
                chunks.append(np.concatenate(a_seq, axis=0))
            collected += 1

    env.close()
    print(f"[1/3 采集完成] {num_demos} 条成功轨迹 -> {len(conds)} 个训练切片 (用时 {time.time()-t0:.1f}s)")
    return np.asarray(conds, dtype=np.float32), np.asarray(chunks, dtype=np.float32)


def main() -> None:
    root = Path(__file__).parent
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"运行设备: {device}")

    # 1. 采集数据并归一化到 [-1, 1]
    conds_raw, chunks_raw = collect_chunks(NUM_DEMOS)
    c_min, c_max = conds_raw.min(axis=0), conds_raw.max(axis=0)
    a_min, a_max = chunks_raw.min(axis=0), chunks_raw.max(axis=0)
    c_scale = np.maximum(c_max - c_min, 1e-6)
    a_scale = np.maximum(a_max - a_min, 1e-6)

    conds_norm = 2.0 * (conds_raw - c_min) / c_scale - 1.0
    chunks_norm = 2.0 * (chunks_raw - a_min) / a_scale - 1.0

    # 2. 训练极简 Flow Matching
    loader = DataLoader(
        TensorDataset(torch.from_numpy(conds_norm), torch.from_numpy(chunks_norm)),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    model = FlowMatchingMLP().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-5)

    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        model.train()
        tot, cnt = 0.0, 0
        for c_b, x1_b in loader:
            c_b, x1_b = c_b.to(device), x1_b.to(device)
            opt.zero_grad()
            loss = model.compute_loss(c_b, x1_b)
            loss.backward()
            opt.step()
            tot += float(loss.item())
            cnt += 1
        sched.step()
        if ep % 30 == 0 or ep == 1:
            print(f"[2/3 训练] Epoch {ep:3d}/{EPOCHS} | loss={tot/cnt:.5f} | 用时 {time.time()-t0:.1f}s")

    ckpt_path = root / "flow_minimal.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "c_min": c_min, "c_scale": c_scale,
            "a_min": a_min, "a_scale": a_scale,
        },
        ckpt_path,
    )

    # 3. 在 40 个未见过的随机场景评测 + 录制双任务 GIF
    model.eval()
    env = MinimalFrankaEnv()
    red_ok, blue_ok = 0, 0
    gif_frames: list[Image.Image] = []

    for i in range(40):
        tid = i % 2
        obs = env.reset(task_id=tid, seed=10000 + i)
        hist = deque([obs] * OBS_HORIZON, maxlen=OBS_HORIZON)
        done, info = False, {"is_success": False, "step": 0}
        rec = i in (0, 1)  # 录制第 1 局红 + 第 2 局蓝
        ep_imgs: list[Image.Image] = []

        while not done:
            cond_np = np.concatenate(list(hist), axis=0)
            cond_n = 2.0 * (cond_np - c_min) / c_scale - 1.0
            cond_t = torch.from_numpy(cond_n).unsqueeze(0).float().to(device)
            chunk_n = model.sample(cond_t)[0].cpu().numpy()
            chunk = (0.5 * (chunk_n + 1.0) * a_scale + a_min).reshape(PRED_HORIZON, 4)

            for act in chunk[:EXEC_HORIZON]:
                obs, done, info = env.step(act)
                hist.append(obs)
                if rec:
                    rgb = env.render_rgb(440, 340)
                    canvas = Image.new("RGB", (440, 372), (24, 30, 42))
                    canvas.paste(Image.fromarray(rgb), (0, 32))
                    draw = ImageDraw.Draw(canvas)
                    dot = (235, 64, 52) if tid == 0 else (52, 130, 235)
                    draw.ellipse((12, 9, 24, 21), fill=dot)
                    tag = " [SUCCESS]" if info["is_success"] else ""
                    draw.text((32, 9), f"[Minimal Flow Matching] {TASK_TEXTS[tid]}{tag}", fill=(245, 248, 255))
                    ep_imgs.append(canvas)
                if done:
                    break

        if info["is_success"]:
            if tid == 0:
                red_ok += 1
            else:
                blue_ok += 1
        if rec and ep_imgs:
            ep_imgs.extend([ep_imgs[-1]] * 10)
            gif_frames.extend(ep_imgs)

    env.close()
    tot_ok = red_ok + blue_ok
    print(f"[3/3 评测完成] 总成功率: {tot_ok}/40 ({100*tot_ok/40:.1f}%) | 红: {red_ok}/20 | 蓝: {blue_ok}/20")

    if gif_frames:
        gif_path = root / "flow_minimal_demo.gif"
        sampled = gif_frames[::2]
        sampled[0].save(gif_path, save_all=True, append_images=sampled[1:], duration=65, loop=0, optimize=True)
        print(f"GIF 已保存: {gif_path} ({gif_path.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
