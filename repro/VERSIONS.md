
## Baseline (r6000, 6000 iters, 1024 envs, replay_ratio 32)
ckpt: logs/SuperMimic-GenCoord-G1/2026-11-29_16-51-29
train: motion_body_pos 0.047 -> 0.75, anchor_pos term 13.3% -> 0.5%
eval @ test8, 60s: error_body_pos 0.124 m, body_rot 0.572 rad,
                   anchor_pos 1.235 m, dones (见日志)

## Eval (ckpt 2026-11-29_16-51-29)
train 32 clips / 20s: term rate 0.106 /env/s, err_body_pos 0.191, err_anchor_pos 0.796
test   8 clips / 60s: term rate 0.106 /env/s, err_body_pos 0.149, err_anchor_pos 1.357
=> same termination rate on seen vs unseen: no overfitting signal; anchor drift is time-dependent (systemic)
753377b2dc62038b4101a8151a08e886ed99cd6f
