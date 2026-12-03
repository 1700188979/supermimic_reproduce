#!/usr/bin/env bash
cd /mnt/workspace/supermimic
export WANDB_MODE=offline MUJOCO_GL=egl PYTHONUTF8=1
TRAIN=$(sed 's|^|/mnt/workspace/data/LAFAN1/|; s|$|.npz|' /mnt/workspace/data/combined/split/train.txt | paste -sd,)
.venv/bin/python src/supermimic/scripts/train.py SuperMimic-GenCoord-G1 \
  --motion-file "$TRAIN" --num-envs 1024 \
  --runner.replay-ratio 32 \
  --runner.max-iterations 6000 --runner.log-interval 50 --runner.save-interval 500 \
  --runner.run-name r6000 2>&1 \
  | grep --line-buffered -v -e "iterations limit reached" -e "disable the print warning"
