#!/usr/bin/env bash
export UV_CACHE_DIR=/mnt/workspace/.uv-cache
export MUJOCO_GL=egl
export PYTHONUTF8=1
V=/mnt/workspace/supermimic/.venv
[ -x $V/bin/python ] || { echo "[boot] venv missing"; exit 1; }
$V/bin/python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    torch.zeros(1).cuda(); print("gpu:", torch.cuda.get_device_name(0))
import warp
warp.init(); print("warp", warp.get_devices())
PY
