#!/usr/bin/env bash
cd /mnt/workspace/supermimic
export WANDB_MODE=offline MUJOCO_GL=egl PYTHONUTF8=1
export PAYLOAD_MAX=20
.venv/bin/python src/supermimic/scripts/train.py SuperMimic-GenCoord-G1 \
  --motion-file "/mnt/workspace/data/combined/train/*.npz" \
  --num-envs 1024 --runner.replay-ratio 32 \
  --runner.max-iterations 12000 --runner.log-interval 50 --runner.save-interval 1000 \
  --runner.run-name dr_payload20 2>&1 \
  | grep --line-buffered -v -e "iterations limit reached" -e "disable the print warning"
