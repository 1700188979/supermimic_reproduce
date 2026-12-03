# 复现实验

本文档覆盖四个实验的完整步骤：**基线训练**、**负载扫描**、**组 D（域随机化）**、**组 E（显式条件化）**，以及统一的评测协议与已知陷阱。

所有命令均在云机 `/mnt/workspace` 下执行，Python 一律用 `supermimic/.venv/bin/python`（**不要用 `uv run`/`uv sync`**，见「陷阱」一节）。

---

## 1. 环境

| 组件 | 版本 | 备注 |
|---|---|---|
| GPU | A10 24 GB | A100/H100 亦可，显存 ≥16 GB |
| 驱动 | R570（CUDA 12.8 上限） | 决定只能用 cu12 轮子 |
| Python | 3.13（uv 托管） | 路径 `/root/.local/share/uv/python/cpython-3.13.*` |
| torch | `2.14.1+cu126` | 来自 `download.pytorch.org/whl/cu126` |
| warp-lang | `1.19.0+cu12` | 本地 wheel，见 `wheels/` |
| mjlab | 见 `mjlab_research/` | MuJoCo Warp 后端 |

环境恢复（换机器时）：

```bash
cd /mnt/workspace && tar xzf env/venv.tgz          # 解出 supermimic/.venv
supermimic/.venv/bin/python -c "import torch, warp; print(torch.__version__, torch.version.cuda, warp.__version__)"
# 期望 2.14.1+cu126 / 12.6 / 1.19.0
```

无 tgz 时的离线备选：

```bash
pip install --no-index --find-links=/mnt/workspace/wheels \
  torch==2.14.1+cu126 warp-lang==1.19.0
```

---

## 2. 数据

原始数据：ModelScope `magicyyc/g1_motion_npz`（BONES-SEED 的 G1 重定向子集，4048 条 / 12.0 h，约为完整过滤集 129,900 条 / 264 h 的 3%），外加 LAFAN1 重定向的 40 条。

目录结构：

```
/mnt/workspace/data/
  BONES_SEED/<date>/<clip>.npz     # 4048 条，mjlab 8 字段格式
  LAFAN1/<clip>.npz                # 40 条
  combined/
    train/*.npz                    # 2844 条软链接（BONES 2812 + LAFAN1 32）
    test/*.npz                     # 319 条软链接（BONES 313 + LAFAN1 8，剔除 2 条道具动作）
    split/
      keep_train_rel.txt           # BONES 训练清单（相对路径）
      keep_test_rel.txt            # BONES 测试清单
      train.txt / test.txt         # LAFAN1 清单
      dynamic_rel.txt              # 动态动作子集（697 条，测试集内 43 条）
      root_motion.csv              # 每条动作的根运动统计
      start_height.csv             # 首帧骨盆高度（判定道具依赖）
```

格式要求（mjlab）：8 个字段 `fps, joint_names, joint_pos, joint_vel, root_pos_w, root_quat_w, root_lin_vel_w, root_ang_vel_w`；`joint_names` 必须与 `fk.joint_names` 逐项相同；四元数 wxyz。

数据筛选（保留 3125/4048 = 77%）：

- 帧数 200–2500
- 关节速度 p99 ≤ 25 rad/s（剔除抖动）
- 根水平速度 ≤ 4 m/s
- 脚滑 p95 ≤ 0.8 m/s
- 脚最低点 ≥ −0.02 m（剔除穿地）

划分：`--test-frac 0.1 --seed 42`，得到 2812/313（BONES）+ 32/8（LAFAN1）。

**评测集额外剔除**：起始高度 > 0.95 m 或名称含 `ladder|climb|box|crate|stairs|platform|jump_form` 的动作（依赖道具，仿真中无支撑），共 5 条。

---

## 3. 评测协议

| 协议 | 用法 | 每档样本 | 适用 |
|---|---|---|---|
| **单 clip** | 1 条动作 × 64 环境 × 500 步 | 3.2 万环境步 | 子集分析、精确对照（**推荐**） |
| 多 clip | N 条动作 × 256 环境 × 500 步 | 12.8 万环境步 | 快速批量（绝对数值偏高 2–4 倍，只做同协议对比） |

500 步 = 10 s = 回合上限，因此每环境恰好一个回合。

```bash
# 单 clip
printf '%s\n' "$CLIP" > /tmp/one.txt
EVAL_ENVS=64 MOTION_DIR=/mnt/workspace/data/combined/test MOTION_LIST=/tmp/one.txt \
PAYLOAD_KG=0 MUJOCO_GL=egl .venv/bin/python -u repro/eval_test.py $CKPT 500

# 多 clip
EVAL_ENVS=256 MOTION_DIR=/mnt/workspace/data/combined/test \
MOTION_LIST=/mnt/workspace/out/lists/norm20.txt PAYLOAD_KG=20 \
MUJOCO_GL=egl .venv/bin/python -u repro/eval_test.py $CKPT 500
```

指标：**终止数 ÷ 环境步数 × 1000**（次/千环境步）；同时看 `by reason` 里的 `anchor_pos / anchor_ori / motion_end / time_out`。

### 归一化回报

脚本另打印一行 `episodes=… mean_return=… mean_len=… normalized=…`，其中
`normalized = mean(回合回报) / 50`，`50 = 5.0（正权重和） x 0.02（dt） x 500（最大步数）`，
与项目页官方定义一致（官方 0.856）。

**必须用 `sampling_mode="start"`**（脚本已内置）：从第 0 帧起跑、回合跑满。
若用 RSI 随机起始帧，平均回合仅约 200 步而分母固定按 10 s 计，归一化回报会被腰斩
（实测 0.326 vs 0.708），与官方不可比。

---

## 4. 实验

### A. 基线（无域随机化）

```bash
cd /mnt/workspace/supermimic
nohup bash repro/run_combined.sh > /mnt/workspace/logs/combined_base.log 2>&1 &
```

要点：2844 条动作、1024 环境、`replay-ratio 32`、12000 迭代、A10 约 1 小时。
产物：`logs/SuperMimic-GenCoord-G1/<时间戳>/`（`actor.pt / critic.pt / world_model.pt`）。

### B. 负载扫描

```bash
CKPT=logs/SuperMimic-GenCoord-G1/<基线时间戳>
for kg in 0 5 10 15 20; do
  EVAL_ENVS=256 MOTION_DIR=/mnt/workspace/data/combined/test \
  MOTION_LIST=/mnt/workspace/out/lists/norm20.txt PAYLOAD_KG=$kg \
  MUJOCO_GL=egl .venv/bin/python -u repro/eval_test.py $CKPT 500
done
```

负载由 `src/supermimic/tasks/env_cfgs.py` 的 `payload` 事件注入 `torso_link`（`dr.body_mass`, `operation="add"`）；`PAYLOAD_KG` 为评测固定值，`PAYLOAD_MAX` 为训练随机上界，**两者不要同时设置**。

### C. 组 D：随机负载（隐式适应）

```bash
nohup bash repro/run_dr_combined.sh > /mnt/workspace/logs/dr_payload20.log 2>&1 &
```

`repro/run_dr_combined.sh` 内 `export PAYLOAD_MAX=20`，其余参数与基线一致。

### D. 组 E：负载写入状态（显式条件化）

```bash
nohup bash repro/run_e_payload.sh > /mnt/workspace/logs/e_payload.log 2>&1 &
```

`repro/run_e_payload.sh` 内 `export PAYLOAD_OBS=1 PAYLOAD_MAX=20`。

机制：`src/supermimic/representations_v1_payload.py` 在 `rep_state` 末尾追加第 69 维
`(torso_mass - 7.818) / 20`（训练范围 0–20 kg → [0,1]），并由 `tasks/__init__.py`
在 `PAYLOAD_OBS=1` 时替换 `create_representation`。`PAYLOAD_OBS=0`（默认）时**不生效**，
v0 行为完全不变。

> ⚠️ 组 E 的 checkpoint 必须在 `PAYLOAD_OBS=1` 下加载，否则维度不匹配。

---

## 5. 期望结果

20 条常规动作抽样、多 clip 协议（256 环境 × 500 步），失败率（次/千环境步）：

| 模型 | 0 kg | 10 kg | 20 kg | 20/0 退化 |
|---|---|---|---|---|
| 基线 | 2.69 | 2.91 | 6.36 | 2.37× |
| 组 D | 2.59 | 2.71 | 3.00 | 1.16× |
| 组 E | 2.52 | 2.80 | 3.12 | 1.24× |

单 clip 协议下的子集对比：

| 子集 | 0 kg | 20 kg |
|---|---|---|
| 常规（20 条抽样） | 0.00 | 5.64 |
| 动态（43 条） | 0.86 | 4.37 |

---

## 6. 已知陷阱

1. **不要 `uv sync`**。它会重新解析依赖并把 torch 换成 cu13，导致 `libcudnn.so.9` 缺失。用 `.venv/bin/python` 直接跑。
2. **评测环境数不要超过 ~1024**。设成 `len(files)*16`（例如 321 条 → 5136 环境）会让终止率虚高数十倍。
3. **多回合评测必须重置观测历史**（已在 `repro/eval_test.py` 修复）：否则第二回合起 actor 输入被上一回合污染。
4. **单 clip 与多 clip 协议的数值不可混比**（差 2–4 倍），所有横向对比必须在同一协议内完成。
5. **按环境注入的特征必须逐环境校验**。组 E 首轮训练因 `represent()` 收到 `(B, T, D)` 时负载列错位而作废；验证方法是把 `rep[..., -1]` 与真实躯干质量逐行比对，二维/三维都应为 0。
6. **清单文件用 LF**。Windows 生成的 CRLF 会让路径匹配失败（表现为 `FileNotFoundError: ...npz.npz`）。
7. **道具动作不可复现**：爬梯/跳箱类参考要求机器人站在 1 m 高的物体上，仿真中无支撑，训练与评测都应剔除。
8. 记录视频时固定 `sampling_mode="start"` 并在首次终止时停止，否则画面会在重置处跳变。