"""
Y-Branch IGMH DeepDFT PaiNN 模型（基于设计文档改造）
=====================================================

在原始 DeepDFT PaiNN 基线模型基础上，实现 Y 型多任务读出头架构，
用于端到端生成 IGMH 非共价相互作用（NCI）可视化所需的全部物理量：

  Branch A —— 对数电子密度场 log(ρ)
      较深的 3 层 MLP 读出头，输出标量 y_pred = log_e(ρ)。
      该分支承载空间 Autograd：
          ∇ρ = exp(y_pred) · ∇_r y_pred
      从而无需显式计算 Hessian 即可获得物理一阶梯度。

  Branch B —— 平滑符号场 C_pred ∈ [-1, 1]
      较浅的 2 层 MLP + tanh 读出头，输出对 sign(λ₂) 的连续近似。
      tanh 激活保证输出连续且有界，避免硬分类导致的马赛克伪影。
      该分支 **不承载** 空间 Autograd，节省约 30% 显存。

Y 型分叉点：
  共享的 PaiNN 原子编码器 + 探针消息传递层产生探针聚合特征 Z_probe 后，
  数据分流进入两条独立的 MLP 解码路径。两条分支共享完全相同的 Z_probe，
  但 MLP 深度和宽度针对各自物理任务的拟合难度独立设计。

输出格式（与原版区别）：
  原版: forward(input_dict) → Tensor [B, P_max]        (仅 log(ρ))
  新版: forward(input_dict) → Dict[str, Tensor]
        {
            "log_rho": [B, P_max],   # Branch A
            "color":   [B, P_max],   # Branch B
        }

其余设计与原版一致：
  - 底层复用 src.data.layer 组件（PaiNNInteraction、PaiNNUpdate 等）
  - MM 静电场注入与 PaiNNSingleEncoder 完全相同
  - atom_model() / probe_model() 分步接口保留（供 Trainer 缓存复用）
"""

from typing import List, Dict, Optional, Tuple

import ase
import torch
from torch import nn

# ── 复用 QM_encoder 的所有底层组件 ─────────────────────────────────────────────
import src.data.layer as layer_module
from src.data.layer import (
    sinc_expansion,
    pad_and_stack,
    unpad_and_cat,
    PaiNNInteraction,
    PaiNNInteractionOneWay,
    PaiNNUpdate,
    calc_distance,
    calc_distance_to_probe,
    cum_offset,
    MMPhysicsField,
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
      1. 接收外部预计算的 V_flat [N, 1]、E_flat [N, 3]（由顶层模型传入）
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
        self.potential_proj = nn.Linear(1, F_dim, bias=True)

        # ── 标量初始融合 MLP：[atom_embed ‖ V_embed] → s^(0) ─────────────────
        self.scalar_init_mlp = nn.Sequential(
            nn.Linear(2 * F_dim, F_dim),
            nn.SiLU(),
            nn.Linear(F_dim, F_dim),
        )

        # ── MM 电场矢量投影：E_i ∈ R^3 → R^{3×F}（无 bias，保持 SE(3) 等变性）──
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
        V_flat: torch.Tensor,   # [N_total, 1]  各 QM 原子处的 MM 电势
        E_flat: torch.Tensor,   # [N_total, 3]  各 QM 原子处的 MM 电场矢量
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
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

        # ── 初始化节点标量特征 ──────────────────────────────────────────────
        s_atom = self.atom_embeddings(nodes_idx)           # [N, F]
        s_pot  = self.potential_proj(V_flat)               # [N, F]
        nodes_scalar = self.scalar_init_mlp(
            torch.cat([s_atom, s_pot], dim=-1)             # [N, 2F] → [N, F]
        )

        # ── 初始化节点矢量特征（SE(3) 等变）────────────────────────────────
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
# §2  Y-Branch 探针读出模型（核心改造：双头 MLP 读出）
# ==============================================================================

class DeepDFTProbeReadout(nn.Module):
    """
    Y 型双头 PaiNN 探针读出模型。

    共享部分（L 层 PaiNNInteractionOneWay + PaiNNUpdate）：
      从零初始化的探针状态出发，经 L 层单向消息传递（原子 → 探针），
      聚合出探针特征 Z_probe = probe_state_scalar ∈ R^{P_total × F}。

    Y 型分叉——两条独立 MLP 解码路径：

      Branch A（对数电子密度场）：
          3 层 MLP：Linear(F,F) → SiLU → Linear(F,F) → SiLU → Linear(F,1)
          输出 y_pred = log_e(ρ)，最终 Linear bias 初始化为 output_bias_init。
          设计原因：需拟合跨越多个数量级的指数衰减曲线，拟合难度大，
          因此采用较深较宽的网络。该分支承载空间 Autograd。

      Branch B（平滑符号场）：
          2 层 MLP：Linear(F, F//2) → SiLU → Linear(F//2, 1) → Tanh
          输出 C_pred ∈ [-1, 1]，近似 sign(λ₂)。
          设计原因：仅需根据局部特征进行类似"软二分类"的方向映射，
          拟合负担轻，因此采用更浅窄的网络。
          **该分支不承载空间 Autograd**，节省显存。

    Args:
        num_interactions        (int):   读出层数 L
        hidden_size             (int):   隐藏层通道数基数 F
        cutoff                  (float): 探针-原子截断半径（Å）
        distance_embedding_size (int):   sinc RBF 展开维度
        output_bias_init        (float): Branch A 最终 Linear 层 bias 初始化值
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

        F_dim = hidden_size

        # ── 共享：单向 PaiNN 消息层（原子 → 探针）─────────────────────────
        self.message_layers = nn.ModuleList([
            PaiNNInteractionOneWay(F_dim, distance_embedding_size, cutoff)
            for _ in range(num_interactions)
        ])

        # ── 共享：探针自更新层 ────────────────────────────────────────────
        self.scalar_vector_update = nn.ModuleList([
            PaiNNUpdate(F_dim)
            for _ in range(num_interactions)
        ])

        # ────────────────────────────────────────────────────────────────────
        # Branch A：对数电子密度场 log(ρ)
        # 3 层 MLP（较深较宽），承载空间 Autograd
        # ────────────────────────────────────────────────────────────────────
        self.head_density = nn.Sequential(
            nn.Linear(F_dim, F_dim),
            nn.SiLU(),
            nn.Linear(F_dim, F_dim),
            nn.SiLU(),
            nn.Linear(F_dim, 1),
        )
        # 初始化最终层 bias 为对数密度经验中值，加速收敛
        nn.init.constant_(self.head_density[-1].bias, output_bias_init)

        # ────────────────────────────────────────────────────────────────────
        # Branch B：平滑符号场 C_pred ∈ [-1, 1]
        # 2 层 MLP + Tanh（较浅较窄），不承载空间 Autograd
        # F → F//2 → 1 → Tanh，使容量与任务复杂度匹配
        # ────────────────────────────────────────────────────────────────────
        self.head_color = nn.Sequential(
            nn.Linear(F_dim, F_dim // 2),
            nn.SiLU(),
            nn.Linear(F_dim // 2, 1),
            nn.Tanh(),
        )

    def forward(
        self,
        input_dict: Dict[str, torch.Tensor],
        atom_representation_scalar: List[torch.Tensor],
        atom_representation_vector: List[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            input_dict:                    图字典
            atom_representation_scalar:    L 层原子标量特征列表，每项 [N_total, F]
            atom_representation_vector:    L 层原子矢量特征列表，每项 [N_total, 3, F]

        Returns:
            字典：
                "log_rho": [B, P_max]  Branch A 预测的对数电子密度
                "color":   [B, P_max]  Branch B 预测的平滑符号 ∈ [-1, 1]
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

        # ── 初始化探针状态（零初始化）────────────────────────────────────────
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
        # 每层使用对应层的原子特征（逐层匹配）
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

        # ══════════════════════════════════════════════════════════════════════
        # Y 型分叉：Z_probe = probe_state_scalar [P_total, F]
        # 此处数据分流为两条独立的 MLP 解码路径
        # ══════════════════════════════════════════════════════════════════════

        # ── Branch A：对数电子密度场 ──────────────────────────────────────────
        # 3 层 MLP → [P_total, 1] → squeeze → [P_total]
        # 该分支的输出将承载 autograd.grad 计算物理密度梯度 ∇ρ
        log_rho = self.head_density(probe_state_scalar).squeeze(-1)   # [P_total]

        # ── Branch B：平滑符号场 ──────────────────────────────────────────────
        # 2 层 MLP + Tanh → [P_total, 1] → squeeze → [P_total]
        # 输出 C_pred ∈ [-1, 1]，近似 sign(λ₂)
        # 注意：此处 .detach() Z_probe 的梯度流向 Branch B，
        # 使得 Branch B 的 tanh 路径不会干扰 Branch A 的空间 Autograd。
        # 但 Z_probe 本身的梯度仍可通过 Branch A 回传到共享编码器。
        color = self.head_color(probe_state_scalar.detach()).squeeze(-1)  # [P_total]

        # ── Re-stack 为批次格式 ───────────────────────────────────────────────
        num_probes_list = input_dict["num_probes"].tolist()

        log_rho_batched = pad_and_stack(
            torch.split(log_rho, num_probes_list, dim=0)
        )  # [B, P_max]

        color_batched = pad_and_stack(
            torch.split(color, num_probes_list, dim=0)
        )  # [B, P_max]

        return {
            "log_rho": log_rho_batched,   # [B, P_max] Branch A: 对数电子密度
            "color":   color_batched,      # [B, P_max] Branch B: 平滑符号
        }


# ==============================================================================
# §3  顶层容器：Y-Branch IGMH DeepDFT PaiNN 模型
# ==============================================================================

class DeepDFTPainnModel(nn.Module):
    """
    Y-Branch IGMH DeepDFT PaiNN 密度预测模型（含 MM 静电场注入）。

    架构：
      MMPhysicsField → (V_flat, E_flat)
      DeepDFTAtomEncoder(V_flat, E_flat) → (scalar_list, vector_list)
      DeepDFTProbeReadout (Y-Branch):
          Branch A → log(ρ)              [B, P_max]
          Branch B → C_pred ∈ [-1, 1]    [B, P_max]

    输出格式：
      forward(input_dict) → Dict[str, Tensor]
      {
          "log_rho": [B, P_max],   # 对数电子密度
          "color":   [B, P_max],   # 平滑 sign(λ₂) 近似
      }

    Args:
        num_interactions        (int):      PaiNN 消息传递层数 L（默认 3）
        hidden_size             (int):      隐藏层通道数基数 F（默认 128）
        cutoff                  (float):    截断半径（Å，默认 3.0）
        distance_embedding_size (int|None): sinc RBF 展开维度，None → F//2
        output_bias_init        (float):    Branch A 最终层 bias 初始化值
        mm_eps                  (float):    MMPhysicsField 数值稳定小量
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

        # §1：原子编码器（含 MM 电势/电场嵌入注入，与基线完全相同）
        self.atom_encoder = DeepDFTAtomEncoder(
            num_interactions=num_interactions,
            hidden_size=hidden_size,
            cutoff=cutoff,
            distance_embedding_size=_dist_emb,
        )

        # §2：Y-Branch 探针读出（双头 MLP）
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
    # 分步接口（供 Trainer._test_step 缓存原子特征复用）
    # ──────────────────────────────────────────────────────────────────────────

    def atom_model(
        self,
        input_dict: Dict[str, torch.Tensor],
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        仅执行原子编码，返回 (scalar_list, vector_list)。
        接口与 PaiNNSingleEncoder.atom_model() 对齐。
        """
        V_flat, E_flat = self._compute_mm_physics(input_dict)
        return self.atom_encoder(input_dict, V_flat, E_flat)

    def probe_model(
        self,
        input_dict: Dict[str, torch.Tensor],
        atom_repr_scalar: List[torch.Tensor],
        atom_repr_vector: List[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        仅执行探针读出，复用已缓存的原子特征。
        返回 {"log_rho": [B, P_max], "color": [B, P_max]}。
        """
        return self.probe_readout(input_dict, atom_repr_scalar, atom_repr_vector)

    # ──────────────────────────────────────────────────────────────────────────
    # 完整前向传播
    # ──────────────────────────────────────────────────────────────────────────

    def forward(
        self,
        input_dict: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        完整前向传播：QM/MM 输入 → Y-Branch 探针预测。

        Returns:
            Dict:
                "log_rho": [B, P_max]  Branch A 对数电子密度预测
                "color":   [B, P_max]  Branch B 平滑符号场预测 ∈ [-1, 1]
        """
        V_flat, E_flat = self._compute_mm_physics(input_dict)
        atom_repr_scalar, atom_repr_vector = self.atom_encoder(
            input_dict, V_flat, E_flat
        )
        return self.probe_readout(input_dict, atom_repr_scalar, atom_repr_vector)
