"""Register SuperMimic tasks."""

from mjlab.tasks.registry import load_rl_cfg, register_mjlab_task

from .env_cfgs import gencoord_env_cfg, maxcoord_env_cfg

# We reuse the RL config from the base tracking task
BASE_TASK_ID = "Mjlab-Tracking-Flat-Unitree-G1"

try:
  register_mjlab_task(
    task_id="SuperMimic-GenCoord-G1",
    env_cfg=gencoord_env_cfg(),
    play_env_cfg=gencoord_env_cfg(play=True),
    rl_cfg=load_rl_cfg(BASE_TASK_ID),
  )
except ValueError:
  # Already registered
  pass

try:
  register_mjlab_task(
    task_id="SuperMimic-MaxCoord-G1",
    env_cfg=maxcoord_env_cfg(),
    play_env_cfg=maxcoord_env_cfg(play=True),
    rl_cfg=load_rl_cfg(BASE_TASK_ID),
  )
except ValueError:
  # Already registered
  pass

# --- v1 显式负载条件化（PAYLOAD_OBS=1 生效；未设置或=0 时完全不生效）---
def _install_payload_obs():
  import os
  if os.environ.get("PAYLOAD_OBS", "0") != "1":
    return
  import supermimic.runners.supermimic_runner as _r
  from supermimic.representations_v1_payload import create_representation_v1
  _r.create_representation = create_representation_v1
  print("[v1] PAYLOAD_OBS=1: rep_state 追加负载维", flush=True)

_install_payload_obs()
