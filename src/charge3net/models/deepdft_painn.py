"""
DeepDFT PaiNN 基线模型（移植版，面向 QM/MM 数据集）
====================================================

原封不动移植 DeepDFT（github.com/peterbjorgensen/DeepDFT）的 PainnDensityModel
架构，对接 QM_encoder 的 HDF5 数据管道、GraphConstructor 和 LogMSELoss。

【2026-03-23 更新】加入 MM 静电场注入，使基线与 PaiNNSingleEncoder / PaiNNIterativeEncoder
保持完全一致的输入信息，保证对比实验的公平性和物理正确性：
  - 与 painn.py 的 PaiNNAtomEncoder 采用完全相同的 MM 嵌入方式
      potential_proj：MM 电势 V_i → 标量嵌入（Linear(1, F)）
      scalar_init_mlp：[atom_embed ‖ V_embed] → 初始标量特征（Linear(2F,F)+SiLU+Linear(F,F)）
      vector_init_proj：MM 电场 E_i → 初始矢量特征（Linear(1, F, bias=False)，SE(3) 等变）
  - 复用 data/layer.py 中的 MMPhysicsField（含 V_i 限幅 [-1000, 1000] eV 防 NaN）

设计原则：
  - 底层全部复用 src.charge3net.data.layer 中已有的组件（无重复实现）
      PaiNNInteraction、PaiNNInteractionOneWay、PaiNNUpdate
      sinc_expansion、calc_distance、calc_distance_to_probe
      pad_and_stack、unpad_and_cat
  - 与 PaiNNSingleEncoder 保持相同的外部接口：
      forward(input_dict)  → [B, P_max] log(ρ)
      atom_model(input_dict) → (scalar_list, vector_list)
      probe_model(input_dict, scalar_list, vector_list) → [B, P_max]
  - 输出为 log 密度，与 LogMSELoss 直接对接
      LogMSELoss 期望 pred = log(ρ)，target = ρ（物理密度）

与 PaiNNSingleEncoder 的剩余区别（架构上的，非输入信息上的）：
  - 无 MultiHeadJKNetAggregation（仅使用最后一层特征，无跨层融合）
  - 无 ScalarGatedVectorRefinement（无矢量门控提纯）
  - 简化读出 MLP：Linear(F,F) + SiLU + Linear(F,1)，输出即为 log(ρ)
"""

from typing import List, Dict, Optional, Tuple

import ase
import torch
from torch import nn

# ── 复用 QM_encoder 的所有底层组件 ─────────────────────────────────────────────
import src.charge3net.data.layer as layer_module
from src.charge3net.data.layer import (
    sinc_expansion,
    pad_and_stack,
    unpad_and_cat,
    PaiNNInteraction,
    PaiNNInteractionOneWay,
    PaiNNUpdate,
    calc_distance,
    calc_distance_to_probe,
    # ── 迁移至 layer.py 的共享工具（painn.py / deepdft_painn.py 共用）──────
    cum_offset,      # 批次内累积偏移量（局部索引 → 全局索引）
    MMPhysicsField,  # QM/MM Coulomb 电势/电场计算（含 NaN 防护）
)


# ==============================================================================
# §1  DeepDFT PaiNN 原子编码器（含 MM 静电场注入，与 PaiNNAtomEncoder 嵌入方式一致）
# ==============================================================================

class DeepDFTAtomEncoder(nn.Module):
    """
    DeepDFT 风格的 PaiNN 原子编码器（含 MM 静电场注入）。

    在原始 DeepDFT 架构基础上，采用与 painn.py PaiNNAtomEncoder 完全相同的
    MM 电势/电场注入方式，保证基线与升级版模型的输入信息完全一致：

      初始标量特征：
          s_atom = atom_embedding(Z_i)               ∈ R^F  原子类别嵌入
          s_pot  = potential_proj(V_i)               ∈ R^F  MM 电势投影
          s^(0)  = scalar_init_mlp([s_atom ‖ s_pot]) ∈ R^F  融合 MLP

      初始矢量特征（SE(3) 等变，无 bias）：
          v^(0)  = vector_init_proj(E_i[:, :, None])  ∈ R^{3×F}  MM 电场投影

    前向传播流程：
      1. 接收外部预计算的 V_flat [N, 1]、E_flat [N, 3]（由 DeepDFTPainnModel 传入）
      2. 融合原子嵌入 + MM 电势 → 初始标量特征 s^(0)
      3. MM 电场投影 → 初始矢量特征 v^(0)（保持等变性）
      4. sinc RBF 展开边距离 → 边特征
      5. L 层 PaiNNInteraction + PaiNNUpdate
      6. 收集每层输出，返回特征轨迹（列表）

    Args:
        num_interactions        (int):   消息传递层数 L
        hidden_size             (int):   隐藏层通道数基数 F
        cutoff                  (float): QM-QM 截断半径（Å）
        distance_embedding_size (int):   sinc RBF 展开维度
    """

    def __init__(
        self,
        num_interactions: int,
        hidden_size: int,
        cutoff: float,
        distance_embedding_size: int,
    ):
        super().__init__()
        self.num_interactions = num_interactions
        self.hidden_size = hidden_size
        self.cutoff = cutoff
        self.distance_embedding_size = distance_embedding_size
        F_dim = hidden_size

        # ── 原子类别嵌入（覆盖全部 ASE 元素，与 DeepDFT 原版一致）──────────
        self.atom_embeddings = nn.Embedding(
            len(ase.data.atomic_numbers), F_dim
        )

        # ── MM 电势投影：V_i ∈ R^1 → R^F（标量，允许 bias）──────────────────
        # 与 PaiNNAtomEncoder.potential_proj 完全相同
        self.potential_proj = nn.Linear(1, F_dim, bias=True)

        # ── 标量初始融合 MLP：[atom_embed ‖ V_embed] → s^(0) ─────────────────
        # 输入 2F 维（拼接），经两层线性 + SiLU 压缩到 F 维
        # 与 PaiNNAtomEncoder.scalar_init_mlp 完全相同
        self.scalar_init_mlp = nn.Sequential(
            nn.Linear(2 * F_dim, F_dim),
            nn.SiLU(),
            nn.Linear(F_dim, F_dim),
        )

        # ── MM 电场矢量投影：E_i ∈ R^3 → R^{3×F}（无 bias，保持 SE(3) 等变性）──
        # 与 PaiNNAtomEncoder.vector_init_proj 完全相同
        self.vector_init_proj = nn.Linear(1, F_dim, bias=False)

        # ── PaiNN 消息传递层（双向 QM-QM，复用 layer.py）───────────────────
        self.interactions = nn.ModuleList([
            PaiNNInteraction(F_dim, distance_embedding_size, cutoff)
            for _ in range(num_interactions)
        ])

        # ── PaiNN 更新层（标量-矢量交叉更新，复用 layer.py）────────────────
        self.scalar_vector_update = nn.ModuleList([
            PaiNNUpdate(F_dim)
            for _ in range(num_interactions)
        ])

    def forward(
        self,
        input_dict: Dict[str, torch.Tensor],
        V_flat: torch.Tensor,   # [N_total, 1]  各 QM 原子处的 MM 电势（由外部预计算传入）
        E_flat: torch.Tensor,   # [N_total, 3]  各 QM 原子处的 MM 电场矢量（由外部预计算传入）
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Args:
            input_dict: 图字典（同 DeepDFTPainnModel.forward 的输入）
            V_flat:     [N_total, 1]  MM 电势，由 DeepDFTPainnModel 调用 MMPhysicsField 后传入
            E_flat:     [N_total, 3]  MM 电场矢量，同上

        Returns:
            nodes_list_scalar: List[Tensor]  长度 L，每项 [N_total, F]
            nodes_list_vector: List[Tensor]  长度 L，每项 [N_total, 3, F]
        """
        # ── 展平原子间边（加入批次偏移）──────────────────────────────────────
        edges_displacement = unpad_and_cat(
            input_dict["atom_edges_displacement"],
            input_dict["num_atom_edges"],
        )
        edge_offset = cum_offset(input_dict["num_nodes"])[:, None, None]
        edges = unpad_and_cat(
            input_dict["atom_edges"] + edge_offset,
            input_dict["num_atom_edges"],
        )

        # ── 展平原子坐标与原子序数 ──────────────────────────────────────────
        atom_xyz = unpad_and_cat(input_dict["atom_xyz"], input_dict["num_nodes"])
        nodes_idx = unpad_and_cat(input_dict["nodes"], input_dict["num_nodes"])

        # ── 初始化节点标量特征（与 PaiNNAtomEncoder 完全相同的嵌入方式）──────
        # s_atom: [N, F]  原子类别嵌入
        # s_pot:  [N, F]  MM 电势投影
        # nodes_scalar = scalar_init_mlp([s_atom ‖ s_pot])
        s_atom = self.atom_embeddings(nodes_idx)           # [N, F]
        s_pot  = self.potential_proj(V_flat)               # [N, F]
        nodes_scalar = self.scalar_init_mlp(
            torch.cat([s_atom, s_pot], dim=-1)             # [N, 2F] → [N, F]
        )

        # ── 初始化节点矢量特征（SE(3) 等变，与 PaiNNAtomEncoder 完全相同）────
        # E_flat: [N, 3]，增加最后一维 → [N, 3, 1]，
        # vector_init_proj 沿最后一维将 1 映射到 F，得到 [N, 3, F]
        nodes_vector = self.vector_init_proj(E_flat[:, :, None])   # [N, 3, F]

        # ── 边距离 + sinc RBF 展开 ────────────────────────────────────────
        edges_distance, edges_diff = calc_distance(
            atom_xyz,
            input_dict["cell"],
            edges,
            edges_displacement,
            input_dict["num_atom_edges"],
            return_diff=True,
        )
        edge_state = sinc_expansion(
            edges_distance, [(self.distance_embedding_size, self.cutoff)]
        )

        # ── L 层 PaiNN 消息传递 + 更新 ────────────────────────────────────
        nodes_list_scalar: List[torch.Tensor] = []
        nodes_list_vector: List[torch.Tensor] = []

        for interact, update in zip(self.interactions, self.scalar_vector_update):
            nodes_scalar, nodes_vector = interact(
                nodes_scalar, nodes_vector,
                edge_state, edges_diff, edges_distance, edges,
            )
            nodes_scalar, nodes_vector = update(nodes_scalar, nodes_vector)
            nodes_list_scalar.append(nodes_scalar)
            nodes_list_vector.append(nodes_vector)

        return nodes_list_scalar, nodes_list_vector


# ==============================================================================
# §2  DeepDFT PaiNN 探针读出模型
# ==============================================================================

class DeepDFTProbeReadout(nn.Module):
    """
    DeepDFT 风格的 PaiNN 探针读出模型。

    完全对应 DeepDFT 的 PainnProbeMessageModel，但：
      - 复用 layer.py 的 PaiNNInteractionOneWay / PaiNNUpdate
      - 输出直接视为 log(ρ)，与 LogMSELoss 对接
      - 最终 Linear 层 bias 初始化为对数密度经验中值（加速收敛）

    前向传播流程：
      1. 展平探针边，计算探针-原子距离 + sinc 展开
      2. 零初始化探针标量/矢量状态
      3. L 层 PaiNNInteractionOneWay（单向：原子 → 探针）
         + PaiNNUpdate（探针自更新）
      4. 简化读出 MLP → 输出 [P_total]，re-stack 为 [B, P_max]

    Args:
        num_interactions        (int):   读出层数 L（与原子编码器层数对应）
        hidden_size             (int):   隐藏层通道数基数 F
        cutoff                  (float): 探针-原子截断半径（Å）
        distance_embedding_size (int):   sinc RBF 展开维度
        output_bias_init        (float): 最终 Linear 层 bias 初始化值
    """

    def __init__(
        self,
        num_interactions: int,
        hidden_size: int,
        cutoff: float,
        distance_embedding_size: int,
        output_bias_init: float = -6.10,
    ):
        super().__init__()
        self.num_interactions = num_interactions
        self.hidden_size = hidden_size
        self.cutoff = cutoff
        self.distance_embedding_size = distance_embedding_size

        # 单向 PaiNN 消息层（原子 → 探针，复用 layer.py）
        self.message_layers = nn.ModuleList([
            PaiNNInteractionOneWay(hidden_size, distance_embedding_size, cutoff)
            for _ in range(num_interactions)
        ])

        # 探针自更新层（复用 layer.py）
        self.scalar_vector_update = nn.ModuleList([
            PaiNNUpdate(hidden_size)
            for _ in range(num_interactions)
        ])

        # 读出 MLP：输出直接视为 log(ρ)
        self.readout_function = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, 1),
        )

        # 初始化最终层 bias 为对数密度经验中值，加速收敛
        nn.init.constant_(self.readout_function[-1].bias, output_bias_init)

    def forward(
        self,
        input_dict: Dict[str, torch.Tensor],
        atom_representation_scalar: List[torch.Tensor],
        atom_representation_vector: List[torch.Tensor],
    ) -> torch.Tensor:
        """
        Args:
            input_dict:                    图字典（同 PaiNNQMEncoder.forward 的输入）
            atom_representation_scalar:    L 层原子标量特征列表，每项 [N_total, F]
            atom_representation_vector:    L 层原子矢量特征列表，每项 [N_total, 3, F]

        Returns:
            probe_output: [B, P_max]  每个探针处的预测 log(ρ)
        """
        device = atom_representation_scalar[0].device

        # ── 展平坐标 ──────────────────────────────────────────────────────────
        atom_xyz  = unpad_and_cat(input_dict["atom_xyz"],  input_dict["num_nodes"])
        probe_xyz = unpad_and_cat(input_dict["probe_xyz"], input_dict["num_probes"])

        # ── 展平探针边（加入双偏移：原子侧 + 探针侧）─────────────────────────
        atom_offset  = cum_offset(input_dict["num_nodes"])[:, None, None]
        probe_offset = cum_offset(input_dict["num_probes"])[:, None, None]
        combined_offset = torch.cat([atom_offset, probe_offset], dim=2)  # [B,1,2]

        probe_edges = unpad_and_cat(
            input_dict["probe_edges"] + combined_offset,
            input_dict["num_probe_edges"],
        )
        probe_edges_displacement = unpad_and_cat(
            input_dict["probe_edges_displacement"],
            input_dict["num_probe_edges"],
        )

        # ── 探针-原子距离 + sinc RBF ─────────────────────────────────────────
        probe_edges_distance, probe_edges_diff = calc_distance_to_probe(
            atom_xyz,
            probe_xyz,
            input_dict["cell"],
            probe_edges,
            probe_edges_displacement,
            input_dict["num_probe_edges"],
            return_diff=True,
        )
        edge_state = sinc_expansion(
            probe_edges_distance, [(self.distance_embedding_size, self.cutoff)]
        )

        # ── 初始化探针状态 ────────────────────────────────────────────────────
        P_total = int(input_dict["num_probes"].sum().item())
        probe_state_scalar = torch.zeros(
            (P_total, self.hidden_size), device=device,
            dtype=atom_representation_scalar[0].dtype,
        )
        probe_state_vector = torch.zeros(
            (P_total, 3, self.hidden_size), device=device,
            dtype=atom_representation_scalar[0].dtype,
        )

        # ── L 层单向消息传递（原子 → 探针）+ 探针自更新 ──────────────────────
        for msg, upd, atom_s, atom_v in zip(
            self.message_layers,
            self.scalar_vector_update,
            atom_representation_scalar,
            atom_representation_vector,
        ):
            probe_state_scalar, probe_state_vector = msg(
                atom_s, atom_v,
                probe_state_scalar, probe_state_vector,
                edge_state,
                probe_edges_diff,
                probe_edges_distance,
                probe_edges,
            )
            probe_state_scalar, probe_state_vector = upd(
                probe_state_scalar, probe_state_vector
            )

        # ── 读出 → re-stack 为批次格式 ────────────────────────────────────────
        # readout_function 输出 [P_total, 1]，squeeze 后为 [P_total]
        probe_output = self.readout_function(probe_state_scalar).squeeze(1)

        probe_output = pad_and_stack(
            torch.split(
                probe_output,
                input_dict["num_probes"].tolist(),
                dim=0,
            )
        )  # [B, P_max]

        return probe_output


# ==============================================================================
# 顶层容器：DeepDFT PaiNN 移植版模型（含 MM 静电场注入）
# ==============================================================================

class DeepDFTPainnModel(nn.Module):
    """
    DeepDFT PaiNN 密度预测模型（含 MM 静电场注入版）。

    对接 QM_encoder 全套设施：
      - 数据管道：HDF5 + GraphConstructor（与 PaiNNSingleEncoder 共用同一 input_dict 格式）
      - 损失函数：LogMSELoss（输出 log(ρ)，target 为物理密度 ρ）
      - 训练器：Trainer（DDP + NaN 防护 + TensorBoard）

    与 PaiNNSingleEncoder 相同的输入处理：
      ✓ MMPhysicsField（Coulomb 电势/电场，与 painn.py 共用同一实现）

    与 PaiNNSingleEncoder 相同的底层组件（layer.py）：
      PaiNNInteraction、PaiNNInteractionOneWay、PaiNNUpdate
      sinc_expansion、calc_distance、calc_distance_to_probe
      pad_and_stack、unpad_and_cat

    与 PaiNNSingleEncoder 的剩余架构区别（仅架构，非输入信息）：
      - 无 MultiHeadJKNetAggregation（使用每层独立特征，不做跨层融合）
      - 无 ScalarGatedVectorRefinement（无矢量门控提纯）
      - 简化读出：Linear(F,F) + SiLU + Linear(F,1)

    Args:
        num_interactions        (int):   PaiNN 消息传递层数 L（默认 3）
        hidden_size             (int):   隐藏层通道数基数 F（默认 128）
        cutoff                  (float): QM-QM / 探针-原子截断半径（Å，默认 3.0）
        distance_embedding_size (int|None): sinc RBF 展开维度，None → hidden_size // 2
        output_bias_init        (float): 最终 Linear 层 bias 初始化值（log 密度均值）
        mm_eps                  (float): MMPhysicsField 数值稳定小量（防除零）
    """

    def __init__(
        self,
        num_interactions: int = 3,
        hidden_size: int = 128,
        cutoff: float = 3.0,
        distance_embedding_size: Optional[int] = None,
        output_bias_init: float = -6.10,
        mm_eps: float = 1e-8,
    ):
        super().__init__()
        self.num_interactions = num_interactions
        self.hidden_size = hidden_size
        self.cutoff = cutoff

        _dist_emb = (
            distance_embedding_size
            if distance_embedding_size is not None
            else hidden_size // 2
        )
        self.distance_embedding_size = _dist_emb

        # §0：MM 静电物理场（复用 painn.py 的 MMPhysicsField，含 V 限幅防 NaN）
        self.mm_physics = MMPhysicsField(eps=mm_eps)

        # §1：原子编码器（含 MM 电势/电场嵌入注入）
        self.atom_encoder = DeepDFTAtomEncoder(
            num_interactions=num_interactions,
            hidden_size=hidden_size,
            cutoff=cutoff,
            distance_embedding_size=_dist_emb,
        )

        # §2：探针读出（与 DeepDFT 原版相同）
        self.probe_readout = DeepDFTProbeReadout(
            num_interactions=num_interactions,
            hidden_size=hidden_size,
            cutoff=cutoff,
            distance_embedding_size=_dist_emb,
            output_bias_init=output_bias_init,
        )

    # ──────────────────────────────────────────────────────────────────────────
    # 内部辅助：计算 MM 物理场（电势 + 电场）
    # ──────────────────────────────────────────────────────────────────────────

    def _compute_mm_physics(
        self,
        input_dict: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        调用 MMPhysicsField，返回展平后的 MM 电势和电场。

        Returns:
            V_flat: [N_total, 1]   各 QM 原子处的 MM 电势（已限幅至 [-1000, 1000] eV）
            E_flat: [N_total, 3]   各 QM 原子处的 MM 电场矢量
        """
        atom_xyz_flat = unpad_and_cat(
            input_dict["atom_xyz"], input_dict["num_nodes"]
        )
        V_flat, E_flat = self.mm_physics(
            qm_positions = atom_xyz_flat,
            mm_positions = input_dict["mm_positions"],
            mm_charges   = input_dict["mm_charges"],
            num_nodes    = input_dict["num_nodes"],
            num_mm_atoms = input_dict["num_mm_atoms"],
        )
        return V_flat, E_flat

    # ──────────────────────────────────────────────────────────────────────────
    # 与 PaiNNSingleEncoder 对齐的分步接口（供 Trainer._test_step 缓存复用）
    # ──────────────────────────────────────────────────────────────────────────

    def atom_model(
        self,
        input_dict: Dict[str, torch.Tensor],
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        仅执行原子编码，返回 (scalar_list, vector_list)。
        供 Trainer._test_step 在大批次探针时缓存原子特征复用。
        接口与 PaiNNSingleEncoder.atom_model() 对齐。
        """
        V_flat, E_flat = self._compute_mm_physics(input_dict)
        return self.atom_encoder(input_dict, V_flat, E_flat)

    def probe_model(
        self,
        input_dict: Dict[str, torch.Tensor],
        atom_repr_scalar: List[torch.Tensor],
        atom_repr_vector: List[torch.Tensor],
    ) -> torch.Tensor:
        """
        仅执行探针读出，复用已缓存的原子特征。
        接口与 PaiNNSingleEncoder.probe_model() 对齐。
        """
        return self.probe_readout(input_dict, atom_repr_scalar, atom_repr_vector)

    # ──────────────────────────────────────────────────────────────────────────
    # 完整前向传播
    # ──────────────────────────────────────────────────────────────────────────

    def forward(
        self,
        input_dict: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        完整前向传播：QM/MM 输入 → 探针 log(ρ) 预测。

        流程：
            MMPhysicsField → (V_flat, E_flat)
            DeepDFTAtomEncoder(V_flat, E_flat) → (scalar_list, vector_list)
            DeepDFTProbeReadout → [B, P_max] log(ρ)

        Returns:
            probe_output: [B, P_max]  各探针处的预测对数密度 log(ρ)
        """
        V_flat, E_flat = self._compute_mm_physics(input_dict)
        atom_repr_scalar, atom_repr_vector = self.atom_encoder(
            input_dict, V_flat, E_flat
        )
        return self.probe_readout(input_dict, atom_repr_scalar, atom_repr_vector)
