import sys, torch, numpy as np
from pathlib import Path
import mjlab.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
import supermimic.tasks  # noqa
from supermimic.representations import extract_actor_goal
from supermimic.runners.supermimic_runner import (
    SuperMimicRunnerCfg, build_actor, build_world_model)
from supermimic.tasks.task_spec import build_actor_obs_td

ckpt = Path(sys.argv[1]); steps = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
root = Path('/mnt/workspace/data')
names = (root / 'split' / 'test.txt').read_text().split()
files = [str(root / 'lafan1_final' / f'{n}.npz') for n in names]
dev = 'cuda:0'
cfg = load_env_cfg('SuperMimic-GenCoord-G1', play=False)
cfg.scene.num_envs = len(files) * 16
cfg.commands['motion'].motion_file = files
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=dev))
rcfg = SuperMimicRunnerCfg()
wm = build_world_model(rcfg, env, dev)
wm.load_bundle(torch.load(ckpt / 'world_model.pt', map_location=dev)); wm.dynamics.eval()
actor = build_actor(rcfg, wm, dev)
actor.load_state_dict(torch.load(ckpt / 'actor.pt', map_location=dev)); actor.eval()
actor.set_slot_mix({'motion': 1.0})
rep, sctx, H = wm.representation, wm.sim_context, actor.history_length
out = env.reset()
obs = out[0] if isinstance(out, (tuple, list)) else out
hist, acc, dones_total = None, {}, 0
print('clips:', names, flush=True)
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
    log = extras.get('log', {}) if isinstance(extras, dict) else {}
    for k, v in log.items():
        if k.startswith('Metrics/motion'):
            acc.setdefault(k, []).append(float(v))
    if bool(dones.any()):
        dones_total += int(dones.sum())
        print(f'[TERM] t={t} n={int(dones.sum())} total={dones_total}', flush=True)
print(f'\nsteps={steps} envs={len(files)} env-dones total={dones_total}', flush=True)
for k in sorted(acc):
    print(f'  {k:42s} {np.mean(acc[k]):.4f}')
