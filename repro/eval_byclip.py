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

ckpt = Path(sys.argv[1]); steps = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
root = Path('/mnt/workspace/data')
names = (root / 'split' / 'test.txt').read_text().split()
files = [str(root / 'LAFAN1' / f'{n}.npz') for n in names]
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
mc = env.unwrapped.command_manager.get_term('motion')
ends = mc.motion.motion_ends

out = env.reset(); obs = out[0] if isinstance(out, (tuple, list)) else out
hist, cnt = None, np.zeros(len(files), dtype=int)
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
    ts_before = mc.time_steps.clone()
    obs, rew, dones, extras = env.step(act)
    if bool(dones.any()):
        idx = torch.searchsorted(ends, ts_before[dones].long())
        for i in idx.tolist():
            if i < len(cnt): cnt[i] += 1
print('per-clip terminations (' + str(steps) + ' steps, ' + str(cfg.scene.num_envs) + ' envs):')
for n, c in sorted(zip(names, cnt.tolist()), key=lambda x: -x[1]):
    print(f'  {n:24s} {c:5d}   rate={c/(cfg.scene.num_envs*steps/1000):.2f}')
