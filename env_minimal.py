from __future__ import annotations

from pathlib import Path
from typing import Any

import mujoco
import numpy as np

TASK_TEXTS = {
    0: "pick red cube",
    1: "pick blue cube",
}


class MinimalFrankaEnv:
    """极简状态版 7-DOF Franka 双色方块抓取环境（无摄像头，直接输出 11 维状态向量）。"""

    HOME_QPOS = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853], dtype=np.float64)
    TARGET_ROT = np.array(
        [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64
    )
    TRAY_POS = np.array([0.48, 0.21, 0.014], dtype=np.float64)
    CUBE_X_RANGE = (0.40, 0.58)
    CUBE_Y_RANGE = (-0.18, 0.04)
    EE_LOW = np.array([0.30, -0.26, 0.018], dtype=np.float64)
    EE_HIGH = np.array([0.66, 0.28, 0.34], dtype=np.float64)

    def __init__(self, max_steps: int = 110, seed: int | None = None) -> None:
        # 加载当前目录下的官方 Franka Panda 场景 XML
        xml_path = Path(__file__).parent / "scene_pick_place.xml"
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)

        self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        self.red_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "red_cube")
        self.blue_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "blue_cube")
        self.red_qadr = self.model.jnt_qposadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "red_cube_joint")
        ]
        self.blue_qadr = self.model.jnt_qposadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "blue_cube_joint")
        ]
        self.q_low = self.model.jnt_range[:7, 0].copy()
        self.q_high = self.model.jnt_range[:7, 1].copy()

        self.task_id = 0
        self.step_count = 0
        self.renderer: mujoco.Renderer | None = None

    def get_ee_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.ee_site_id].copy()

    def get_grip(self) -> float:
        return float(np.clip(0.5 * (self.data.qpos[7] + self.data.qpos[8]) / 0.04, 0.0, 1.0))

    def get_cube_pos(self, color: str) -> np.ndarray:
        bid = self.red_body_id if color == "red" else self.blue_body_id
        return self.data.xpos[bid].copy()

    def get_obs(self) -> np.ndarray:
        """11 维状态: [ee(3), grip(1), red_cube(3), blue_cube(3), task_id(1)]。"""
        ee = self.get_ee_pos()
        red = self.get_cube_pos("red")
        blue = self.get_cube_pos("blue")
        return np.array(
            [ee[0], ee[1], ee[2], self.get_grip(), red[0], red[1], red[2], blue[0], blue[1], blue[2], float(self.task_id)],
            dtype=np.float32,
        )

    def _solve_ik(self, target_xyz: np.ndarray) -> np.ndarray:
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.ee_site_id)
        J = np.vstack([jacp[:, :7], jacr[:, :7]])

        pos_err = target_xyz - self.data.site_xpos[self.ee_site_id]
        n = float(np.linalg.norm(pos_err))
        if n > 0.06:
            pos_err = pos_err * (0.06 / n)

        cur_rot = self.data.site_xmat[self.ee_site_id].reshape(3, 3)
        rot_quat = np.zeros(4)
        mujoco.mju_mat2Quat(rot_quat, (self.TARGET_ROT @ cur_rot.T).flatten())
        rot_err = np.zeros(3)
        mujoco.mju_quat2Vel(rot_err, rot_quat, 1.0)

        err = np.concatenate([pos_err * 3.0, np.clip(rot_err, -0.5, 0.5) * 0.8])
        J_pinv = J.T @ np.linalg.inv(J @ J.T + (0.04**2) * np.eye(6))
        q_cur = self.data.qpos[:7]
        dq = J_pinv @ err + (np.eye(7) - J_pinv @ J) @ (0.15 * (self.HOME_QPOS - q_cur))
        return np.clip(q_cur + np.clip(dq, -0.25, 0.25), self.q_low, self.q_high)

    def reset(self, task_id: int | None = None, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        self.task_id = int(self.rng.integers(0, 2)) if task_id is None else int(task_id)
        self.step_count = 0

        self.data.qpos[:7] = self.HOME_QPOS.copy()
        self.data.qpos[7:9] = 0.04
        self.data.ctrl[:7] = self.HOME_QPOS.copy()
        self.data.ctrl[7] = 255.0

        for _ in range(100):
            rx, ry = float(self.rng.uniform(*self.CUBE_X_RANGE)), float(self.rng.uniform(*self.CUBE_Y_RANGE))
            bx, by = float(self.rng.uniform(*self.CUBE_X_RANGE)), float(self.rng.uniform(*self.CUBE_Y_RANGE))
            if np.hypot(rx - bx, ry - by) >= 0.11:
                break

        self.data.qpos[self.red_qadr : self.red_qadr + 7] = [rx, ry, 0.024, 1, 0, 0, 0]
        self.data.qpos[self.blue_qadr : self.blue_qadr + 7] = [bx, by, 0.024, 1, 0, 0, 0]
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        for _ in range(20):
            mujoco.mj_step(self.model, self.data)
        return self.get_obs()

    def _in_tray(self, color: str) -> bool:
        p = self.get_cube_pos(color)
        return bool(
            abs(p[0] - self.TRAY_POS[0]) <= 0.068
            and abs(p[1] - self.TRAY_POS[1]) <= 0.068
            and 0.020 <= p[2] <= 0.075
        )

    def is_success(self) -> bool:
        target = "red" if self.task_id == 0 else "blue"
        other = "blue" if self.task_id == 0 else "red"
        if not self._in_tray(target) or self._in_tray(other):
            return False
        ee, cube = self.get_ee_pos(), self.get_cube_pos(target)
        return bool(self.get_grip() > 0.55 and (ee[2] - cube[2]) > 0.035)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, bool, dict[str, Any]]:
        act = np.asarray(action, dtype=np.float64)
        target_xyz = np.clip(act[:3], self.EE_LOW, self.EE_HIGH)
        self.data.ctrl[7] = float(np.clip(act[3], 0.0, 1.0)) * 255.0
        for _ in range(25):
            self.data.ctrl[:7] = self._solve_ik(target_xyz)
            mujoco.mj_step(self.model, self.data)
        self.step_count += 1
        succ = self.is_success()
        done = succ or (self.step_count >= self.max_steps)
        return self.get_obs(), done, {"is_success": succ, "step": self.step_count}

    def render_rgb(self, width: int = 440, height: int = 340) -> np.ndarray:
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=height, width=width)
        self.renderer.update_scene(self.data, camera="front_cam")
        return self.renderer.render().copy()

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


class MinimalExpert:
    """7 阶段专家控制器（用于自动采集示范数据）。"""

    def __init__(self, env: MinimalFrankaEnv) -> None:
        self.env = env
        self.phase = 0
        self.hold = 0
        self.grasp_xy: np.ndarray | None = None

    def reset(self) -> None:
        self.phase, self.hold, self.grasp_xy = 0, 0, None

    def _step_to(self, goal: np.ndarray) -> np.ndarray:
        cur = self.env.get_ee_pos()
        diff = goal - cur
        d = float(np.linalg.norm(diff))
        return cur + diff * (0.028 / d) if d > 0.028 else goal.copy()

    def get_action(self) -> np.ndarray:
        cube = self.env.get_cube_pos("red" if self.env.task_id == 0 else "blue")
        ee, tray = self.env.get_ee_pos(), self.env.TRAY_POS

        if self.phase == 0:
            g = np.array([cube[0], cube[1], 0.14])
            if np.linalg.norm(ee - g) < 0.015:
                self.phase = 1
            return np.append(self._step_to(g), 1.0)
        if self.phase == 1:
            g = np.array([cube[0], cube[1], 0.020])
            if np.linalg.norm(ee - g) < 0.010:
                self.phase, self.hold, self.grasp_xy = 2, 0, np.array([cube[0], cube[1]])
            return np.append(self._step_to(g), 1.0)
        if self.phase == 2:
            gx, gy = self.grasp_xy if self.grasp_xy is not None else (cube[0], cube[1])
            self.hold += 1
            if self.hold >= 10:
                self.phase = 3
            return np.array([gx, gy, 0.020, 0.0])
        if self.phase == 3:
            gx, gy = self.grasp_xy if self.grasp_xy is not None else (cube[0], cube[1])
            g = np.array([gx, gy, 0.17])
            if ee[2] >= 0.155:
                self.phase = 4
            return np.append(self._step_to(g), 0.0)
        if self.phase == 4:
            g = np.array([tray[0], tray[1], 0.17])
            if np.hypot(ee[0] - g[0], ee[1] - g[1]) < 0.015:
                self.phase = 5
            return np.append(self._step_to(g), 0.0)
        if self.phase == 5:
            g = np.array([tray[0], tray[1], 0.058])
            if np.linalg.norm(ee - g) < 0.015:
                self.phase, self.hold = 6, 0
            return np.append(self._step_to(g), 0.0)
        if self.phase == 6:
            self.hold += 1
            if self.hold >= 5:
                self.phase = 7
            return np.array([tray[0], tray[1], 0.058, 1.0])
        return np.append(self._step_to(np.array([tray[0], tray[1], 0.16])), 1.0)
