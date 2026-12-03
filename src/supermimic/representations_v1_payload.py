"""v1：显式负载条件化（把负载作为 rep_state 的第 69 维）。

设计要点
--------
* 不改动 v0 的任何文件；通过 ``PAYLOAD_OBS=1`` + 新任务 ID 切换。
* 负载列追加在 ``rep_state`` **末尾**，值为 ``(torso_mass - 空载质量) / 20``，
  训练时 DR 范围 0–20 kg 正好映射到 [0, 1]。
* 负载在一回合内恒定，因此 :meth:`apply_prediction` 把它原样携带、
  不参与预测；其余按固定偏移解析 ``rep_state`` 的方法都在子类里
  「剥列 → 调父类 → 拼回」。
* 世界模型的 ``state_dim`` 与 actor 的输入宽度都从
  ``representation.rep_state_dim`` 推导，故加一维后自动同步。
"""
from __future__ import annotations

import torch

import supermimic.representations as _base

_TORSO_BODY = "robot/torso_link"
_PAYLOAD_SCALE = 20.0  # 归一化尺度：训练最大负载


class PayloadGenCoordRepresentation(_base.GenCoordRepresentation):
  """GenCoord 表示 + 末尾一维归一化负载。"""

  def __init__(self, num_joints: int, default_joint_pos: torch.Tensor):
    super().__init__(num_joints, default_joint_pos)
    self.rep_state_dim += 1
    self._payload_env = None
    self._torso_idx = None
    self._torso_base = None

  # ---- 取负载 ---------------------------------------------------------
  def bind(self, env, sim_context) -> None:
    super().bind(env, sim_context)
    self._payload_env = env
    mj_model = env.unwrapped.sim.mj_model
    self._torso_idx = mj_model.body(_TORSO_BODY).id
    self._torso_base = float(mj_model.body_mass[self._torso_idx])

  def payload_feature(self) -> torch.Tensor:
    """``(B, 1)`` 归一化负载，与 rep_state 同设备同精度。"""
    model = self._payload_env.unwrapped.sim.model
    mass = model.body_mass
    if mass.dim() == 1:
      col = mass[self._torso_idx]
    else:
      col = mass[:, self._torso_idx]
    col = col.reshape(-1, 1).to(torch.float32)
    return (col - self._torso_base) / _PAYLOAD_SCALE

  # ---- 表示 -----------------------------------------------------------
  def represent(self, full_state: torch.Tensor) -> torch.Tensor:
    rep = super().represent(full_state)
    _sh = getattr(type(self), '_seen_shapes', None) or set()
    if tuple(rep.shape) not in _sh:
      _sh.add(tuple(rep.shape)); type(self)._seen_shapes = _sh
      print(f'[v1] rep shape {tuple(rep.shape)}', flush=True)
    feat = self.payload_feature().to(dtype=rep.dtype, device=rep.device)  # (B,1)
    b = feat.shape[0]
    lead = rep.shape[:-1]
    if rep.dim() == 1:
      col = feat.reshape(1, 1)
    elif lead and lead[0] == b:
      # (B, ...) 布局：按环境广播
      col = feat.reshape(b, *([1] * (rep.dim() - 2)), 1).expand(*lead, 1)
    else:
      # 展平布局：行号按环境数循环
      rows = rep.numel() // rep.shape[-1]
      if rows % b != 0:
        raise RuntimeError(f"payload broadcast mismatch: rows={rows} envs={b}")
      col = feat.repeat(rows // b, 1).reshape(*lead, 1)
    return torch.cat([rep, col], dim=-1)

  # ---- 兼容按固定偏移解析 rep_state 的父类方法 --------------------------
  @staticmethod
  def _split(rep: torch.Tensor):
    return rep[..., :-1], rep[..., -1:]

  def apply_prediction(self, aux_state, curr_rep_state, prediction, dt):
    core, payload = self._split(curr_rep_state)
    next_aux, next_core = super().apply_prediction(aux_state, core, prediction, dt)
    return next_aux, torch.cat([next_core, payload], dim=-1)

  def reconstruct_full_state(self, aux_state, rep_state):
    core, _ = self._split(rep_state)
    return super().reconstruct_full_state(aux_state, core)

  def loss_blocks(self, rep_state, aux_state):
    core, _ = self._split(rep_state)
    return super().loss_blocks(core, aux_state)

  def joint_state(self, rep_state):
    core, _ = self._split(rep_state)
    return super().joint_state(core)


  def compute_wm_reward_from_reference(self, rep_state, *args, **kwargs):
    core, _ = self._split(rep_state)
    return super().compute_wm_reward_from_reference(core, *args, **kwargs)


def create_representation_v1(
  name: str,
  full_state_dim: int,
  num_actions: int,
  dt: float,
  decimation: int,
  default_joint_pos: torch.Tensor,
  actor_obs_mode: str,
):
  """先按 v0 工厂建好实例（保留其全部后处理），再换成带负载的子类。"""
  rep = _base.create_representation(
    name=name,
    full_state_dim=full_state_dim,
    num_actions=num_actions,
    dt=dt,
    decimation=decimation,
    default_joint_pos=default_joint_pos,
    actor_obs_mode=actor_obs_mode,
  )
  if name != "gencoord":
    return rep  # 其它表示暂不支持负载条件化
  rep.__class__ = PayloadGenCoordRepresentation
  rep.rep_state_dim += 1
  rep._payload_env = None
  rep._torso_idx = None
  rep._torso_base = None
  return rep