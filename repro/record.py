import os
import sys, numpy as np, mujoco, imageio.v2 as imageio
from pathlib import Path
import torch
import mjlab.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
import supermimic.tasks  # noqa
from supermimic.representations import extract_actor_goal
from supermimic.runners.supermimic_runner import (
    SuperMimicRunnerCfg, build_actor, build_world_model)
from supermimic.tasks.task_spec import build_actor_obs_td

ckpt = Path(sys.argv[1]); clip = sys.argv[2]
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 500
out = Path('/mnt/workspace/video') / (os.environ.get('VIDEO_TAG') or ckpt.name); out.mkdir(exist_ok=True, parents=True)
dev = 'cuda:0'
cfg = load_env_cfg('SuperMimic-GenCoord-G1', play=False)
cfg.scene.num_envs = 1
mf = clip if clip.endswith('.npz') else f'/mnt/workspace/data/LAFAN1/{clip}.npz'
cfg.commands['motion'].motion_file = mf
cfg.commands['motion'].sampling_mode = "start"
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=dev))
rcfg = SuperMimicRunnerCfg()
wm = build_world_model(rcfg, env, dev)
wm.load_bundle(torch.load(ckpt / 'world_model.pt', map_location=dev)); wm.dynamics.eval()
actor = build_actor(rcfg, wm, dev)
actor.load_state_dict(torch.load(ckpt / 'actor.pt', map_location=dev)); actor.eval()
actor.set_slot_mix({'motion': 1.0})
rep, sctx, H = wm.representation, wm.sim_context, actor.history_length

mjm = env.unwrapped.sim.mj_model
mjd = mujoco.MjData(mjm)
ren = mujoco.Renderer(mjm, 480, 640)
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
cam.trackbodyid = mjm.body('robot/torso_link').id
cam.distance, cam.azimuth, cam.elevation = 3.0, 135, -12

out_ = env.reset(); obs = out_[0] if isinstance(out_, (tuple, list)) else out_
hist, frames = None, []
for t in range(steps):
    gts, goals = obs['full_state'], obs['goal']
    aux, rep_s = rep.extract_aux_state(gts), rep.represent(gts)
    sc = sctx.read(env.unwrapped)
    sensor = rep.compute_actor_sensor(
        rep_s, sc, sim_actor_obs=obs['actor'] if rep.actor_obs_mode == 'proprio' else None)
    if H == 1: hist = sensor.unsqueeze(1)
    elif hist is None: hist = sensor.unsqueeze(1).repeat(1, H, 1)
    else: hist = torch.cat([hist[:, 1:], sensor.unsqueeze(1)], dim=1)
    with torch.no_grad():
        act = actor(build_actor_obs_td({'motion': extract_actor_goal(goals)}, hist))
    obs, rew, dones, extras = env.step(act)
    if t % 2 == 0:
        sd = env.unwrapped.sim.data
        mjd.qpos[:] = sd.qpos[0].cpu().numpy()
        mjd.qvel[:] = sd.qvel[0].cpu().numpy()
        if hasattr(sd, 'mocap_pos'):
            mjd.mocap_pos[:] = sd.mocap_pos[0].cpu().numpy()
            mjd.mocap_quat[:] = sd.mocap_quat[0].cpu().numpy()
        mujoco.mj_forward(mjm, mjd)
        ren.update_scene(mjd, camera=cam)
        frames.append(ren.render())
    if bool(dones.any()):
        print(f'[TERM] t={t}', flush=True); break

dst = out / f"{(max([int(p.name[:3]) for p in out.glob('*.mp4') if p.name[:3].isdigit()] + [0]) + 1):03d}_pol_{Path(clip).stem}.mp4"
imageio.mimsave(dst, frames, fps=25)
print('saved', dst, len(frames), 'frames', flush=True)
