"""
损失函数模块

提供用于量子环境编码器预训练的两个损失函数类：

1. LogMSELoss（保留，向后兼容）
   经典对数均方误差，仅监督电子密度标量。

2. DensityGradLoss（新增，联合训练主损失）
   同时监督电子密度和密度梯度，由三个分项组成：

   (a) L_rho  ——对数域 Huber 损失（密度标量）
       物理动机：ρ 跨越多个数量级，对数空间使各量级误差近似等权；
       Huber 而非 MSE 可对超出 δ=1 的大误差施加线性惩罚，防止极端异常点主导训练。

   (b) L_mag  ——相对梯度 MSE（梯度幅度）
       预测相对梯度 = ∇_{r} log(ρ̂)（对预测对数密度求探针坐标的导数，通过 autograd 计算）
       真实相对梯度 = g_k / (ρ_k + ε)（QM 计算的绝对梯度归一化到相对梯度）
       两者均为"相对变化率"，量纲一致，直接比较 MSE。

   (c) L_dir  ——密度加权余弦损失（梯度方向，可选）
       关注梯度的方向对齐程度；以真实密度值作为自适应权重，
       低密度区域（ρ < 1e-4）梯度方向主要是数值噪声，权重接近零自动忽略。

   总损失：L_total = λ_rho * L_rho + λ_mag * L_mag + λ_dir * L_dir

物理量纲备注（以 Ångström 为空间单位）：
    probe_target : e/Å³  （面积密度）
    probe_grad   : e/Å⁴  （密度梯度，Pipeline_prep.py 已完成 Bohr→Å 转换）
    log(probe_target) : 无量纲
    相对梯度 v_k = g_k / (ρ_k + ε) : Å⁻¹  （两者量纲相同，可直接对比）
"""

import torch
import torch.nn as nn
from typing import Optional


class LogMSELoss(nn.Module):
    """
    Log-MSE 损失函数（对数均方误差）。

    注意：模型现在应该直接输出对数密度 (Log Density)，而不是物理密度。
    本损失函数仅对真实标签 (target) 取对数，然后与模型的预测值直接计算 MSE。

    同时支持一个可调的"混合系数"：在训练初期加入一小部分标准 MSE，
    有助于稳定训练（避免极小密度值导致的梯度爆炸）。

    Args:
        eps         (float): log 计算的数值稳定小量，默认 1e-8。
        mse_weight  (float): 混合的标准 MSE 权重（0 表示纯 Log-MSE），默认 0.0。
                             若希望辅助稳定训练，可设为 0.01 ~ 0.1。
        reduction   (str):   归约方式，'mean' 或 'sum'，默认 'mean'。
    """

    def __init__(
        self,
        eps:        float = 1e-8,
        mse_weight: float = 0.0,
        reduction:  str   = "mean",
    ):
        super().__init__()
        self.eps        = eps
        self.mse_weight = mse_weight
        self.reduction  = reduction

        # 内置 MSE loss（用于可选的混合损失）
        self._mse = nn.MSELoss(reduction=reduction)

    def forward(
            self,
            pred: torch.Tensor,   # 预测的对数密度
            target: torch.Tensor, # 真实的物理密度
        ) -> torch.Tensor:
        """
            计算 Log-MSE 损失（可选混合标准 MSE）。

            Args:
                pred:   模型预测的对数密度，通常为 [B, P]（batch × probe 数量）
                target: 真实物理密度标签，与 pred 形状相同

            Returns:
                标量损失值
        """
        # 形状对齐与截断防御
        target = target.view_as(pred)
        pred = torch.clamp(pred, min=-30.0, max=5.0)

        # 【新增防御】生成有效掩码：忽略 target 极小的 Padding 区域
        # 物理空间中的电子密度通常不会绝对为 0，为 0 的点是图批处理的填充占位符
        valid_mask = (target.abs() > 1e-12).float()

        # 计算稳定对数
        log_target = torch.log(target.abs() + self.eps)

        # 计算误差，并用 valid_mask 将 Padding 位置的误差强制归零
        diff_log = (pred - log_target) * valid_mask
        
        # 先计算出一个安全的分母，如果没有任何有效探针，分母保底为 1.0 (防止除 0)
        safe_denominator = torch.clamp(valid_mask.sum(), min=1.0)

        if self.reduction == "mean":
            # 必须除以有效探针的总数，而不是整个 Tensor 的大小
            log_mse = (diff_log ** 2).sum() / safe_denominator
            if log_mse.isnan() or log_mse.isinf():
                print(f"diff_log: {diff_log}", f"valid_mask: {valid_mask}", f"safe_denominator: {safe_denominator}",f"pred: {pred}",f"log_target: {log_target}")
        elif self.reduction == "sum":
            log_mse = (diff_log ** 2).sum()
        else:
            raise ValueError(f"reduction 必须是 'mean' 或 'sum'，收到 '{self.reduction}'")

        if self.mse_weight > 0.0:
            physical_pred = torch.exp(pred)
            # 同样对物理 MSE 施加掩码
            mse_diff = (physical_pred - target) * valid_mask
            mse_loss = (mse_diff ** 2).sum() / safe_denominator
            loss = log_mse + self.mse_weight * mse_loss
        else:
            loss = log_mse
            
        return loss

    def __repr__(self):
        return (
            f"{self.__class__.__name__}("
            f"eps={self.eps}, "
            f"mse_weight={self.mse_weight}, "
            f"reduction='{self.reduction}')"
        )


# =============================================================================
# 新损失函数：密度 + 梯度联合训练
# =============================================================================

class DensityGradLoss(nn.Module):
    """
    蛋白质-配体接触面电子密度与梯度联合训练损失函数。
    (a) L_rho  ——对数域 Huber 损失（密度标量监督）
        将真实密度转换到对数空间，用 δ=1 的 Huber 损失计算模型输出（已为对数密度）
        与目标对数密度之间的误差。相比 MSE，Huber 对个别极端异常点更鲁棒。

    (b) L_mag  ——相对梯度 MSE（梯度幅度监督，可选）
        - 预测相对梯度：v̂_k = ∇_{r_k} ŷ_k，其中 ŷ_k = log(ρ̂(r_k)) 是模型输出，
          对探针坐标 r_k 求导由调用方（Trainer）通过 torch.autograd.grad 完成，
          结果以 pred_grad 参数传入，形状 [B, P, 3]，单位 Å⁻¹。
        - 真实相对梯度：v_k = g_k / (ρ_k + ε)，
          其中 g_k = probe_grad（e/Å⁴），ρ_k = probe_target（e/Å³），
          归一化后量纲为 Å⁻¹。
        - 损失：L_mag = (1/N_valid) Σ_k ||v̂_k - v_k||²_2

    (c) L_dir  ——密度加权余弦损失（梯度方向监督，可选）
        - 权重：w_k = ρ_k / (max_j(ρ_j) + ε)，低密度区域权重接近零。
        - 余弦相似度：S_k = (v̂_k · v_k) / (||v̂_k|| ||v_k||)
        - 损失：L_dir = (1/N_valid) Σ_k w_k (1 - S_k)

    总损失：L_total = λ_rho * L_rho + λ_mag * L_mag + λ_dir * L_dir

    forward 的返回值：
        若 as_dict=False（默认）：返回标量 L_total
        若 as_dict=True          ：返回字典 {"loss": L_total, "loss_rho": ..., "loss_mag": ..., "loss_dir": ...}

    Args:
        eps         (float): 数值稳定小量，用于 log 和除法，默认 1e-8。
        lambda_rho  (float): 密度分项权重，默认 1.0。
        lambda_mag  (float): 梯度幅度分项权重，默认 0.1；设为 0 可禁用梯度监督。
        lambda_dir  (float): 梯度方向分项权重，默认 0.0；设为正值启用余弦损失。
        huber_delta (float): Huber 损失的折点 δ（对数空间），默认 1.0。
    """

    def __init__(
        self,
        eps:         float = 1e-8,
        lambda_rho:  float = 1.0,
        lambda_mag:  float = 0.1,
        lambda_dir:  float = 0.0,
        huber_delta: float = 1.0,
    ):
        super().__init__()
        self.eps         = eps
        self.lambda_rho  = lambda_rho
        self.lambda_mag  = lambda_mag
        self.lambda_dir  = lambda_dir
        self.huber_delta = huber_delta

        # Huber 损失在对数空间逐元素计算，reduction='none' 由本类自行处理 valid_mask
        self._huber = nn.HuberLoss(reduction="none", delta=huber_delta)

    # -------------------------------------------------------------------------
    # 主接口
    # -------------------------------------------------------------------------

    def forward(
        self,
        pred_log_rho:  torch.Tensor,                 # 模型输出对数密度，[B, P]
        target_rho:    torch.Tensor,                 # 真实物理密度，[B, P]，单位 e/Å³
        pred_grad:     Optional[torch.Tensor] = None,# 预测对数密度对探针坐标的梯度，[B, P, 3]，单位 Å⁻¹
        target_grad:   Optional[torch.Tensor] = None,# 真实密度梯度，[B, P, 3]，单位 e/Å⁴（绝对梯度）
        as_dict:       bool = False,                 # 是否返回各分项的字典
    ):
        """
        计算联合损失 L_total = λ_rho * L_rho + λ_mag * L_mag + λ_dir * L_dir。

        Args:
            pred_log_rho : 模型预测的对数密度，形状 [B, P]。
            target_rho   : 真实物理密度（非对数），形状 [B, P]，单位 e/Å³。
            pred_grad    : 模型预测对数密度关于探针坐标 r_k 的梯度，形状 [B, P, 3]，
                           由 Trainer 通过 torch.autograd.grad 计算后传入。
                           若为 None 或 lambda_mag=0，则跳过梯度分项。
            target_grad  : 真实密度绝对梯度（e/Å⁴），形状 [B, P, 3]，
                           来自 batch["probe_grad"]（HDF5 新增字段）。
            as_dict      : True 时返回包含各分项的字典，方便记录到 TensorBoard。

        Returns:
            标量损失（as_dict=False）或字典（as_dict=True）。
        """
        # 形状对齐
        target_rho    = target_rho.view_as(pred_log_rho)           # [B, P]
        pred_log_rho  = torch.clamp(pred_log_rho, min=-30.0, max=5.0)

        # 有效探针掩码：target == 0 的点是 collate 填充的占位符，不参与损失
        # 物理密度在真实探针处绝对不会精确为 0
        valid_mask = (target_rho.abs() > 1e-12)                    # [B, P] bool
        n_valid    = valid_mask.float().sum().clamp(min=1.0)       # 标量，有效探针总数

        # ── (a) 密度 Huber 损失（对数域）──────────────────────────────────────
        loss_rho = self._compute_density_loss(pred_log_rho, target_rho, valid_mask, n_valid)

        # ── (b) 相对梯度 MSE ───────────────────────────────────────────────────
        loss_mag = torch.zeros(1, device=pred_log_rho.device, dtype=pred_log_rho.dtype)
        if self.lambda_mag > 0 and pred_grad is not None and target_grad is not None:
            loss_mag = self._compute_grad_mag_loss(
                pred_grad, target_grad, target_rho, valid_mask, n_valid
            )

        # ── (c) 密度加权余弦损失（方向，可选）────────────────────────────────
        loss_dir = torch.zeros(1, device=pred_log_rho.device, dtype=pred_log_rho.dtype)
        if self.lambda_dir > 0 and pred_grad is not None and target_grad is not None:
            loss_dir = self._compute_grad_dir_loss(
                pred_grad, target_grad, target_rho, valid_mask, n_valid
            )

        # ── 加权合并 ──────────────────────────────────────────────────────────
        total = (
            self.lambda_rho * loss_rho
            + self.lambda_mag * loss_mag
            + self.lambda_dir * loss_dir
        )

        if as_dict:
            return {
                "loss":     total,
                "loss_rho": loss_rho.detach(),
                "loss_mag": loss_mag.detach(),
                "loss_dir": loss_dir.detach(),
            }
        return total

    # -------------------------------------------------------------------------
    # 分项计算（私有方法）
    # -------------------------------------------------------------------------

    def _compute_density_loss(
        self,
        pred_log_rho: torch.Tensor,   # [B, P] 模型输出对数密度（已 clamp）
        target_rho:   torch.Tensor,   # [B, P] 真实物理密度
        valid_mask:   torch.Tensor,   # [B, P] bool
        n_valid:      torch.Tensor,   # 标量，有效探针数
    ) -> torch.Tensor:
        """
        对数域 Huber 损失（文档 1.1 节）：
            y_k = log(max(ρ_k, ε))
            L_rho = (1/N) Σ Huber_δ(ŷ_k - y_k)

        将真实密度转换到对数空间后，与模型的对数密度预测做 Huber 比较。
        使用 δ=1 使大误差从二次惩罚切换为线性惩罚，提升对异常探针的鲁棒性。
        """
        # 真实对数密度（目标侧转换）
        log_target = torch.log(target_rho.abs().clamp(min=self.eps))  # [B, P]

        # 逐元素 Huber，再用 valid_mask 屏蔽填充点
        huber_elem = self._huber(pred_log_rho, log_target)            # [B, P]
        loss = (huber_elem * valid_mask.float()).sum() / n_valid
        return loss

    def _compute_grad_mag_loss(
        self,
        pred_grad:   torch.Tensor,   # [B, P, 3] 预测对数密度关于 r_k 的梯度（Å⁻¹）
        target_grad: torch.Tensor,   # [B, P, 3] 真实密度绝对梯度（e/Å⁴）
        target_rho:  torch.Tensor,   # [B, P]    真实密度（e/Å³）
        valid_mask:  torch.Tensor,   # [B, P]    bool
        n_valid:     torch.Tensor,   # 标量
    ) -> torch.Tensor:
        """
        相对梯度 MSE（文档 1.2 节）：
            v̂_k = pred_grad  （对数密度关于探针坐标的梯度，已由 Trainer 通过 autograd 计算）
            v_k  = g_k / (ρ_k + ε)  （真实绝对梯度归一化为相对梯度，量纲统一为 Å⁻¹）
            L_mag = (1/N) Σ ||v̂_k - v_k||²_2

        两侧均为"对数密度的空间变化率"（Å⁻¹），量纲一致，可直接做 MSE。
        """
        # 计算真实相对梯度：v_k = g_k / (ρ_k + ε)
        # target_rho: [B, P], target_grad: [B, P, 3]
        rho_expanded    = target_rho.unsqueeze(-1) + self.eps          # [B, P, 1]
        target_rel_grad = target_grad / rho_expanded                   # [B, P, 3]，单位 Å⁻¹

        # 逐探针向量的 L2 平方差，然后对三个空间分量求和
        diff_sq = ((pred_grad - target_rel_grad) ** 2).sum(dim=-1)     # [B, P]

        # 用 valid_mask 屏蔽 padding 点（扩展到 [B, P] 的 bool mask 已经是二维）
        loss = (diff_sq * valid_mask.float()).sum() / n_valid
        return loss

    def _compute_grad_dir_loss(
        self,
        pred_grad:   torch.Tensor,   # [B, P, 3] 预测相对梯度（Å⁻¹）
        target_grad: torch.Tensor,   # [B, P, 3] 真实绝对梯度（e/Å⁴）
        target_rho:  torch.Tensor,   # [B, P]    真实密度（e/Å³），用于权重和相对梯度归一化
        valid_mask:  torch.Tensor,   # [B, P]    bool
        n_valid:     torch.Tensor,   # 标量
    ) -> torch.Tensor:
        """
        密度加权余弦损失（文档 1.3 节）：
            w_k = ρ_k / (max_j(ρ_j) + ε)
            S_k = cos(v̂_k, v_k)
            L_dir = (1/N) Σ w_k (1 - S_k)

        低密度区域（ρ_k < 1e-4）梯度方向由数值噪声主导，权重接近零可自动忽略。
        余弦相似度通过 F.cosine_similarity 计算，分母有 eps 防止零向量除零。
        """
        import torch.nn.functional as F

        # 真实相对梯度（方向归一化比较）
        rho_expanded    = target_rho.unsqueeze(-1) + self.eps          # [B, P, 1]
        target_rel_grad = target_grad / rho_expanded                   # [B, P, 3]

        # 余弦相似度，dim=-1 对三个空间分量计算，eps 防止零向量
        cos_sim = F.cosine_similarity(pred_grad, target_rel_grad, dim=-1, eps=1e-8)  # [B, P]

        # 密度归一化权重：w_k = ρ_k / (max_k(ρ_k) + ε)
        # 每个 batch 样本独立归一化（dim=-1 对 P 维求 max）
        rho_max    = target_rho.abs().amax(dim=-1, keepdim=True) + self.eps           # [B, 1]
        weights    = target_rho.abs() / rho_max                        # [B, P] ∈ [0, 1]

        # 加权余弦距离，屏蔽 padding
        dir_loss_elem = weights * (1.0 - cos_sim)                      # [B, P]
        loss = (dir_loss_elem * valid_mask.float()).sum() / n_valid
        return loss

    def __repr__(self):
        return (
            f"{self.__class__.__name__}("
            f"eps={self.eps}, "
            f"lambda_rho={self.lambda_rho}, "
            f"lambda_mag={self.lambda_mag}, "
            f"lambda_dir={self.lambda_dir}, "
            f"huber_delta={self.huber_delta})"
        )