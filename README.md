# SuperMimic 复现（个人）

基于 HybridRobotics/supermimic（Apache-2.0）的独立复现，本科毕业设计课题：
人形全身动作跟踪策略在躯干负载下的性能退化。

## 环境
- 驱动受 DSW 限制（CUDA 12.8 上限）→ torch 2.14.1+cu126、warp-lang 1.19.0+cu12
- 依赖固定见 pyproject.toml / uv.lock；本地改动见 patches/local-env.patch
- 已验证训练规模：A10 24 GB，--num-envs 1024 --runner.replay-ratio 32 --runner.max-iterations 6000

## 数据（不入库）
LAFAN1 重定向到 Unitree G1 的 40 条轨迹，来自 HF wty-yy/LAFAN1_g1（50 Hz、30 刚体、29 关节）。
需重排关节/刚体顺序为 mjlab 模型顺序并用正向运动学校验，步骤见 docs/复现记录.md。
切分：训练 32 条（repro/train.txt）、测试 8 条（repro/test.txt）。

## 用法
    bash repro/boot.sh                                    # 环境自检
    bash repro/run.sh                                     # 训练（A10 约 35 分钟）
    python repro/eval_test.py <ckpt目录> 3000              # 测试集评测
    python repro/record.py <ckpt目录> walk1_subject1 500   # 录制策略视频

## 已知结果（基线）
- 训练：6000 次迭代，跟踪奖励 0.047 → 约 0.75，偏离终止率 13.3% → 约 0.5%
- 测试集 8 条 / 60 s：刚体位置误差 0.149 m，终止率 0.106 次/(环境·秒)，与训练集一致

## 许可
代码沿用上游 Apache-2.0（见 LICENSE / docs/upstream-README.md）。
LAFAN1 原始动捕数据为 CC BY-NC-ND 4.0（Ubisoft），仅用于非商业研究。
