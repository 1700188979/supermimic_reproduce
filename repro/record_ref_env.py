"""渲染参考动作（与 record.py 同一场景、同一相机），用于和策略视频逐帧对比。

用法（在 /mnt/workspace/supermimic 下）：
    VIDEO_TAG=<版本名> MUJOCO_GL=egl .venv/bin/python -u repro/record_ref_env.py \
        "<clip 绝对路径或 LAFAN1 下的名字>" [步数]

输出：/mnt/workspace/video/<VIDEO_TAG 或 reference>/NNN_ref_<clip名>.mp4
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg

import supermimic.tasks  # noqa: F401

clip = sys.argv[1]
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 400
mf = clip if clip.endswith(".npz") else f"/mnt/workspace/data/LAFAN1/{clip}.npz"

cfg = load_env_cfg("SuperMimic-GenCoord-G1", play=False)
cfg.scene.num_envs = 1
cfg.commands["motion"].motion_file = mf
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0"))

mjm = env.unwrapped.sim.mj_model          # 含地形与光照，和策略视频同场景
mjd = mujoco.MjData(mjm)
ren = mujoco.Renderer(mjm, 480, 640)
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
cam.trackbodyid = mjm.body("robot/pelvis").id
cam.distance, cam.azimuth, cam.elevation = 4.5, 90, -8

z = np.load(mf, allow_pickle=False)
root_p, root_q, joint_p = z["root_pos_w"], z["root_quat_w"], z["joint_pos"]

out = Path("/mnt/workspace/video") / os.environ.get("VIDEO_TAG", "reference")
out.mkdir(parents=True, exist_ok=True)
nums = [int(p.name[:3]) for p in out.glob("*.mp4") if p.name[:3].isdigit()]
idx = max(nums) + 1 if nums else 1
dst = out / f"{idx:03d}_ref_{Path(clip).stem}.mp4"

frames = []
for t in range(min(steps, joint_p.shape[0])):
    mjd.qpos[:] = 0
    mjd.qpos[0:3] = root_p[t]
    mjd.qpos[3:7] = root_q[t]
    mjd.qpos[7:7 + joint_p.shape[1]] = joint_p[t]
    mujoco.mj_forward(mjm, mjd)
    ren.update_scene(mjd, camera=cam)
    frames.append(ren.render())

imageio.mimsave(dst, frames, fps=25)
print("saved", dst, len(frames), "frames", flush=True)