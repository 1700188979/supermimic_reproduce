import os, sys, torch, numpy as np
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
mroot = Path(os.environ.get('MOTION_DIR', '/mnt/workspace/data/combined/test'))
lst = os.environ.get('MOTION_LIST')
if lst:
    ps = [Path(x) if x.endswith('.npz') else mroot / f'{x}.npz' for x in Path(lst).read_text().split()]
elif len(sys.argv) > 3:
    ps = [mroot / f'{sys.argv[3]}.npz']
else:
    ps = sorted(mroot.glob('*.npz'))
files = [str(x) for x in ps]
names = [x.stem for x in ps]
dev = 'cuda:0'
cfg = load_env_cfg('SuperMimic-GenCoord-G1', play=False)
cfg.scene.num_envs = int(os.environ.get("EVAL_ENVS", len(files) * 16))
cfg.commands['motion'].motion_file = files
cfg.commands['motion'].sampling_mode = 'start'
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
hist, acc, dones_total, reason = None, {}, 0, {}
ep_ret = None
ep_len = None
R_ep, L_ep = [], []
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
    dones = dones.reshape(-1).bool()
    rew = rew.reshape(-1)
    if bool(dones.any()) and hist is not None and hist.shape[0] > 1:
        hist[dones] = sensor[dones].unsqueeze(1).repeat(1, H, 1)
    log = extras.get('log', {}) if isinstance(extras, dict) else {}
    for k, v in log.items():
        if k.startswith('Metrics/motion'):
            acc.setdefault(k, []).append(float(v))
    if ep_ret is None:
        ep_ret = torch.zeros_like(rew.reshape(-1))
        ep_len = torch.zeros_like(rew.reshape(-1))
    ep_ret += rew.reshape(-1)
    ep_len += 1.0
    if bool(dones.any()):
        dones_total += int(dones.sum())
        R_ep.extend(ep_ret[dones].tolist())
        L_ep.extend(ep_len[dones].tolist())
        ep_ret[dones] = 0.0
        ep_len[dones] = 0.0
        tm = env.unwrapped.termination_manager
        for nm in ('anchor_pos', 'anchor_ori', 'motion_end', 'time_out'):
            try:
                v = tm.get_term(nm)
                if v is not None: reason[nm] = reason.get(nm, 0) + int(v[dones].sum())
            except Exception:
                pass
        print(f'[TERM] t={t} n={int(dones.sum())} total={dones_total}', flush=True)
import statistics as _st
if R_ep:
    _r = _st.mean(R_ep); _l = _st.mean(L_ep)
    print(f'episodes={len(R_ep)} mean_return={_r:.2f} mean_len={_l:.1f} '
          f'normalized={_r/50.0:.3f} (max=5.0*0.02*500)', flush=True)
print('by reason:', reason, flush=True)
print(f'\nsteps={steps} envs={len(files)} env-dones total={dones_total}', flush=True)
for k in sorted(acc):
    print(f'  {k:42s} {np.mean(acc[k]):.4f}')
