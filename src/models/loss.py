"""
Y-Branch IGMH 多任务损失函数（含精确 Hirshfeld 分片 δg 计算）
================================================================

为 Y 型 IGMH 多任务网络设计的统一损失函数，包含四个物理约束分项、
基于同方差不确定性的自适应加权、课程学习式的阶段调度、以及
基于 STO 自由原子密度的精确 IGMH δg 计算模块。

四个损失分项（对应文档第 3 节）：

  (a) L_ρ  —— 对数域 Huber 损失（密度保真）
      对 Branch A 的对数密度预测施加监督，确保全局物理场的相对数量级正确。
      Huber 损失在 δ 折点处从二次惩罚切换为线性惩罚，对极端异常探针鲁棒。

  (b) L_color —— 颜色映射平滑损失（符号场监督）
      对 Branch B 的平滑符号输出 C_pred 施加监督：
          L_color = (1/N) Σ (C_pred - tanh(k · λ₂_true))²
      超参数 k 由稳健统计学推导（文档第 4 节）：k = 2.0 / λ₉₅。

  (c) L_∇ρ —— 相对梯度损失（形状/方向约束）
      由两部分组成：L_∇ρ = L_mag + α · L_dir
      - L_mag: 相对梯度 MSE（幅度），v̂ = ∇_r log(ρ̂) vs v = ∇ρ/(ρ+ε)
      - L_dir: 密度加权余弦损失（方向），低密度区域自动降权

  (d) L_IGMH —— 精确 Hirshfeld 分片 IGMH 损失（NCI 精聚焦）
      使用 ProMolecularField 在 GPU 上实时计算 STO 自由原子密度，
      通过精确 Hirshfeld 分片公式计算 δg_pred：
          对每个片段 f：
              grad_f = (ρ_f/ρ_pro)·∇ρ_pred - (ρ_pred/ρ_pro)·G_f
                     + (ρ_pred·ρ_f/ρ_pro²)·∇ρ_pro
          δg_pred = |grad_lig| + |grad_poc| - |∇ρ_pred|
      与 visual_IGMH 项目的 compute_igmh_dg_inter() 公式完全一致。
      - 前景精聚焦 L_fg: 在 NCI 掩码 M 内 MAE(|∇ρ_pred|, |∇ρ_true|)
      - 背景假阳性抑制 L_bg: 在 ¬M 中 hinge(δg_pred - margin)

自适应加权（附录第 1 节 — Kendall et al., 2018）：
  L_total = Σ_k λ_k(t) · (½·exp(-s_k)·L_k + ½·s_k)
  其中 s_k = log(σ_k²) 为可学习参数，自动平衡各分项梯度量级。

课程调度（附录第 2 节）：
  Phase 1 (0 ~ T₁): 仅 L_ρ（建立密度基础认知）
  Phase 2 (T₁ ~ T₂): 线性渐入 L_∇ρ + L_color（引入形状与符号感知）
  Phase 3 (T₂+): 全部四项激活（NCI 精细化）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Union


# =============================================================================
# ProMolecularField：GPU 上的 STO 自由原子密度/梯度实时计算模块
# =============================================================================

class ProMolecularField(nn.Module):
    """
    GPU 端 STO 自由原子密度场计算模块。

    从 free_atom_sto.h5 加载 Slater 型轨道（STO）拟合参数，
    在 GPU 上实时计算每个探针点处的前分子（promolecular）物理量：

      ρ_pro   = Σ_a ρ_free(a)           —— 全体原子的自由态密度之和
      ∇ρ_pro  = Σ_a ∇ρ_free(a)          —— 全体原子的自由态梯度之和
      ρ_lig   = Σ_{a∈lig} ρ_free(a)     —— 配体片段的自由态密度
      G_lig   = Σ_{a∈lig} ∇ρ_free(a)    —— 配体片段的自由态梯度

    STO 公式（与 igmh_cube_generator.py eval_free_atom_density_gradient 一致）：
      ρ_free(r) = Σ_i C_i · exp(−α_i · r)              （球对称）
      ∂ρ_free/∂x_k = −Σ_i C_i · α_i · exp(−α_i·r)/r · (x_k − x_atom,k)
      当 r = 0 时梯度置零（球对称性）；r² > cutoff² 时全部置零。

    单位约定：
      内部将 STO 参数从原子单位（Bohr）转换为 Å，与神经网络的坐标体系一致：
        C_Å = C_Bohr / a₀³       α_Å = α_Bohr / a₀       cutoff_Å = cutoff_Bohr × a₀
      其中 a₀ = 0.529177249 Å (Bohr 半径)。
      转换后所有密度单位为 e/Å³，梯度单位为 e/Å⁴。

    Args:
        sto_h5_path    (str):  free_atom_sto.h5 的路径
        max_elements   (int):  支持的最大原子序数（默认 103，覆盖 H~Lr）
        max_nsto       (int):  每个元素的最大 STO 基函数数（默认 10，按零填充）
        eps            (float): 距离为零时的数值稳定小量
    """

    # Bohr 半径（Å），用于原子单位 ↔ Å 的换算
    BOHR_TO_ANG = 0.529177249

    def __init__(
        self,
        sto_h5_path: str,
        max_elements: int = 103,
        max_nsto: int = 10,
        eps: float = 1e-30,
    ):
        super().__init__()
        self.eps = eps
        self.max_nsto = max_nsto
        a0 = self.BOHR_TO_ANG

        # ── 初始化 STO 参数表（全零填充，未使用的 STO 项 C_i=0 不贡献）──────
        coeffs_all    = torch.zeros(max_elements + 1, max_nsto, dtype=torch.float32)
        exps_all      = torch.zeros(max_elements + 1, max_nsto, dtype=torch.float32)
        cutoff_sq_all = torch.zeros(max_elements + 1, dtype=torch.float32)

        # ── 从 HDF5 加载并转换单位 ─────────────────────────────────────────────
        import h5py
        with h5py.File(sto_h5_path, "r") as hf:
            for key in hf.keys():
                if not key.startswith("element_"):
                    continue
                Z = int(key.split("_")[1])
                if Z > max_elements:
                    continue
                grp = hf[key]
                nsto = int(grp.attrs["nSTO"])
                cutoff_bohr = float(grp.attrs["cutoff_bohr"])
                c = grp["coefficients"][()]      # [nSTO] float64, e/Bohr³ 量级
                a = grp["exponents"][()]          # [nSTO] float64, 1/Bohr 量级

                # 单位转换：Bohr → Å
                # ρ(r_Å) = Σ_i (C_i/a₀³) · exp(−(α_i/a₀)·r_Å)
                coeffs_all[Z, :nsto] = torch.tensor(c / a0 ** 3, dtype=torch.float32)
                exps_all[Z, :nsto]   = torch.tensor(a / a0, dtype=torch.float32)
                cutoff_sq_all[Z]     = (cutoff_bohr * a0) ** 2  # Å²

        # 注册为 buffer（随模型 .to(device) 自动迁移，不参与梯度优化）
        self.register_buffer("coeffs", coeffs_all)          # [104, 10]
        self.register_buffer("exps", exps_all)              # [104, 10]
        self.register_buffer("cutoff_sq", cutoff_sq_all)    # [104]

    @torch.no_grad()
    def forward(
        self,
        probe_xyz:     torch.Tensor,   # padded [B, P_max, 3]  探针坐标 (Å)
        atom_xyz:      torch.Tensor,   # padded [B, N_max, 3]  原子坐标 (Å)
        atom_Z:        torch.Tensor,   # padded [B, N_max]     原子序数 (long)
        fragment_mask: torch.Tensor,   # padded [B, N_max]     片段归属 (0=lig, 1=poc)
        num_nodes:     torch.Tensor,   # [B]  每个样本的真实原子数
        num_probes:    torch.Tensor,   # [B]  每个样本的真实探针数
    ) -> tuple:
        """
        计算前分子密度场的四个关键量。

        Returns:
            rho_pro:  [B, P_max]    前分子密度 (e/Å³)
            grad_pro: [B, P_max, 3] 前分子梯度 (e/Å⁴)
            rho_lig:  [B, P_max]    配体片段前分子密度 (e/Å³)
            grad_lig: [B, P_max, 3] 配体片段前分子梯度 (e/Å⁴)
        """
        B, P_max = probe_xyz.shape[0], probe_xyz.shape[1]
        device = probe_xyz.device
        dtype  = probe_xyz.dtype

        rho_pro_out  = torch.zeros(B, P_max, device=device, dtype=dtype)
        grad_pro_out = torch.zeros(B, P_max, 3, device=device, dtype=dtype)
        rho_lig_out  = torch.zeros(B, P_max, device=device, dtype=dtype)
        grad_lig_out = torch.zeros(B, P_max, 3, device=device, dtype=dtype)

        for b in range(B):
            N = int(num_nodes[b].item())
            P = int(num_probes[b].item())
            if N == 0 or P == 0:
                continue

            # ── 取出当前样本的有效原子与探针 ──────────────────────────────────
            atoms_b  = atom_xyz[b, :N]                         # [N, 3]
            probes_b = probe_xyz[b, :P]                        # [P, 3]
            Z_b      = atom_Z[b, :N].long()                    # [N]
            is_lig_b = (fragment_mask[b, :N] == 0).float()     # [N] 1.0=配体

            # ── 探针-原子位移向量与距离 ──────────────────────────────────────
            # dr[p, a] = probe_p − atom_a，与 igmh_cube_generator 中一致
            dr = probes_b[:, None, :] - atoms_b[None, :, :]    # [P, N, 3]
            r2 = (dr ** 2).sum(dim=-1)                         # [P, N]
            r  = torch.sqrt(r2.clamp(min=self.eps))            # [P, N]

            # ── 查找每个原子的 STO 参数 ──────────────────────────────────────
            c      = self.coeffs[Z_b]                          # [N, nSTO]
            a      = self.exps[Z_b]                            # [N, nSTO]
            cut_sq = self.cutoff_sq[Z_b]                       # [N]

            # ── 径向截断掩码 ─────────────────────────────────────────────────
            # 对应 Fortran: if (r2 < atmrhocutsqr(iele)) then
            mask = (r2 < cut_sq[None, :]).float()              # [P, N]

            # ── STO 密度求值 ─────────────────────────────────────────────────
            # ρ_free(r) = Σ_i C_i · exp(−α_i · r)
            # exp_terms: [P, N, nSTO]
            exp_terms = torch.exp(-a[None, :, :] * r[:, :, None])
            rho_a = (c[None, :, :] * exp_terms).sum(dim=-1)   # [P, N]
            rho_a = rho_a * mask                               # 截断外置零

            # ── STO 梯度求值 ─────────────────────────────────────────────────
            # ∂ρ/∂x_k = −Σ_i C_i·α_i·exp(−α_i·r)/r · (x_k − x_atom,k)
            # 对应 Fortran lines 3981-3984
            safe_r    = torch.where(r > 1e-20, r, torch.ones_like(r))
            r_nonzero = (r > 1e-20)

            # 径向因子: Σ_i C_i · α_i · exp(−α_i · r)
            grad_radial = (c[None, :, :] * a[None, :, :] * exp_terms).sum(dim=-1)
            # 除以 r（r=0 处置零，对应 Fortran line 3980: if (r/=0)）
            grad_radial = torch.where(r_nonzero, grad_radial / safe_r,
                                      torch.zeros_like(grad_radial))
            grad_radial = grad_radial * mask                   # 截断外置零
            # 完整梯度向量
            grad_a = -grad_radial[:, :, None] * dr             # [P, N, 3]

            # ── 累加：全体原子 → ρ_pro, ∇ρ_pro ────────────────────────────
            rho_pro_out[b, :P]  = rho_a.sum(dim=1)            # [P]
            grad_pro_out[b, :P] = grad_a.sum(dim=1)           # [P, 3]

            # ── 累加：配体原子 → ρ_lig, G_lig ─────────────────────────────
            rho_lig_out[b, :P]  = (rho_a * is_lig_b[None, :]).sum(dim=1)
            grad_lig_out[b, :P] = (grad_a * is_lig_b[None, :, None]).sum(dim=1)

        return rho_pro_out, grad_pro_out, rho_lig_out, grad_lig_out


# =============================================================================
# IGMHMultiTaskLoss：四分项多任务损失函数
# =============================================================================

class IGMHMultiTaskLoss(nn.Module):
    """
    Y-Branch IGMH 四分项多任务损失函数。

    四个损失分项：L_ρ、L_color、L_∇ρ、L_IGMH
    搭配同方差不确定性自适应加权 + 课程学习阶段调度。

    Args:
        # ── 数值稳定 ──────────────────────────────────────────────────
        eps             (float): log 和除法的数值稳定小量
        huber_delta     (float): 对数域 Huber 损失的折点 δ（单位 nats）

        # ── Branch B 色彩监督 ─────────────────────────────────────────
        k_tanh          (float): tanh 平滑系数，k = 2.0/λ₉₅
                                 控制 tanh(k·λ₂) 的饱和速度

        # ── 梯度损失 ─────────────────────────────────────────────────
        alpha_dir       (float): L_∇ρ 中方向分项权重：L_∇ρ = L_mag + α·L_dir

        # ── IGMH 空间掩码 ────────────────────────────────────────────
        rho_min         (float): NCI 密度下界 (e/Å³)，≡ 0.0001 a.u.
        rho_max         (float): NCI 密度上界 (e/Å³)，≡ 0.15 a.u.
        dg_threshold    (float): δg_inter 显著性阈值 (e/Å⁴)，≡ 0.005 a.u.
        dg_safe_margin  (float): 背景 hinge loss 安全缓冲 (e/Å⁴)

        # ── 课程调度 ─────────────────────────────────────────────────
        phase1_end      (int):   Phase 1 结束步（仅 L_ρ 激活）
        phase2_end      (int):   Phase 2 结束步（L_∇ρ + L_color 渐入完成）

        # ── STO 自由原子参数 ────────────────────────────────────────
        sto_h5_path     (str):   free_atom_sto.h5 文件路径（精确 IGMH δg 计算必需）
                                 若为 None，L_IGMH 将被禁用（兼容纯密度训练）
    """

    def __init__(
        self,
        # 数值稳定
        eps: float = 1e-8,
        huber_delta: float = 1.0,
        # Branch B 色彩
        k_tanh: float = 30.0,
        # 梯度损失
        alpha_dir: float = 0.1,
        # IGMH 空间掩码
        rho_min: float = 0.000675,
        rho_max: float = 1.012,
        dg_threshold: float = 0.0638,
        dg_safe_margin: float = 0.0638,
        # 课程调度
        phase1_end: int = 5000,
        phase2_end: int = 15000,
        # STO 自由原子参数文件
        sto_h5_path: Optional[str] = None,
    ):
        super().__init__()

        # ── 标量超参数 ──────────────────────────────────────────────────────
        self.eps            = eps
        self.huber_delta    = huber_delta
        self.k_tanh         = k_tanh
        self.alpha_dir      = alpha_dir
        self.rho_min        = rho_min
        self.rho_max        = rho_max
        self.dg_threshold   = dg_threshold
        self.dg_safe_margin = dg_safe_margin
        self.phase1_end     = phase1_end
        self.phase2_end     = phase2_end

        # ── Huber 损失（逐元素，reduction='none'，由本类自行掩码）─────────
        self._huber = nn.HuberLoss(reduction="none", delta=huber_delta)

        # ── 同方差不确定性加权：4 个可学习的对数方差参数 ────────────────────
        # s_k = log(σ_k²)，初始化为 0 → σ² = 1 → 初始权重 = 0.5
        # 命名：s_rho, s_color, s_grad, s_igmh
        self.log_var = nn.Parameter(torch.zeros(4))

        # ── 前分子密度场计算模块（精确 IGMH δg 计算所必需）────────────────
        # 若未提供 sto_h5_path，L_IGMH 将完全禁用
        if sto_h5_path is not None:
            self.promolecular = ProMolecularField(sto_h5_path)
        else:
            self.promolecular = None

    # =========================================================================
    # 主接口
    # =========================================================================

    def forward(
        self,
        pred_log_rho:   torch.Tensor,                      # [B, P] Branch A 输出
        pred_color:     torch.Tensor,                      # [B, P] Branch B 输出
        target_rho:     torch.Tensor,                      # [B, P] 真实密度 ρ (e/Å³)
        target_lambda2: Optional[torch.Tensor] = None,     # [B, P] λ₂ (a.u.)
        target_delta_g: Optional[torch.Tensor] = None,     # [B, P] δg_inter (e/Å⁴)
        pred_grad:      Optional[torch.Tensor] = None,     # [B, P, 3] autograd 梯度
        target_grad:    Optional[torch.Tensor] = None,     # [B, P, 3] 真实梯度 (e/Å⁴)
        input_dict:     Optional[Dict[str, torch.Tensor]] = None,  # collated 批次字典
        step:           int = 0,                           # 当前训练步数（课程调度）
        as_dict:        bool = False,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        计算四分项多任务损失。

        Args:
            pred_log_rho    : Branch A 预测的对数密度 [B, P]
            pred_color      : Branch B 预测的平滑符号 [B, P]，∈ [-1, 1]
            target_rho      : 真实物理密度 [B, P]，单位 e/Å³
            target_lambda2  : Hessian 中间特征值 λ₂ [B, P]，原子单位 a.u.
            target_delta_g  : IGMH δg_inter [B, P]，单位 e/Å⁴
            pred_grad       : ∂(log ρ̂)/∂r [B, P, 3]，由 Trainer autograd 传入
            target_grad     : 真实密度梯度 ∇ρ [B, P, 3]，单位 e/Å⁴
            input_dict      : collated 批次字典，含 probe_xyz, atom_xyz, nodes,
                              fragment_mask, num_nodes, num_probes
                              （精确 IGMH δg 计算所需，可选）
            step            : 当前训练步数，用于课程调度
            as_dict         : True 返回各分项字典，False 返回标量

        Returns:
            标量 L_total 或字典 {"loss", "loss_rho", "loss_color",
            "loss_grad", "loss_igmh", "sigma_rho", ...}
        """
        # ── 预处理 ──────────────────────────────────────────────────────────
        target_rho   = target_rho.view_as(pred_log_rho)
        pred_log_rho = torch.clamp(pred_log_rho, min=-30.0, max=5.0)

        # 有效探针掩码：target=0 是 collate 填充占位符
        valid_mask = (target_rho.abs() > 1e-12)                    # [B, P] bool
        n_valid    = valid_mask.float().sum().clamp(min=1.0)

        # ── 课程调度权重 ────────────────────────────────────────────────────
        # Phase 1: 仅 L_ρ | Phase 2: 渐入 grad+color | Phase 3: 全部
        w_grad  = self._phase_weight(step, self.phase1_end, self.phase2_end)
        w_color = self._phase_weight(step, self.phase1_end, self.phase2_end)
        w_igmh  = self._phase_weight(step, self.phase2_end, self.phase2_end + 5000)

        # ── (a) L_ρ：对数域 Huber 损失 ────────────────────────────────────
        loss_rho = self._loss_density(pred_log_rho, target_rho, valid_mask, n_valid)

        # ── (b) L_color：平滑符号 MSE ─────────────────────────────────────
        loss_color = torch.tensor(0.0, device=pred_log_rho.device, dtype=pred_log_rho.dtype)
        if w_color > 0 and target_lambda2 is not None and target_lambda2.abs().sum() > 0:
            loss_color = self._loss_color(
                pred_color, target_lambda2, valid_mask, n_valid
            )

        # ── (c) L_∇ρ：相对梯度损失 ───────────────────────────────────────
        loss_grad = torch.tensor(0.0, device=pred_log_rho.device, dtype=pred_log_rho.dtype)
        if w_grad > 0 and pred_grad is not None and target_grad is not None:
            loss_grad = self._loss_gradient(
                pred_grad, target_grad, target_rho, valid_mask, n_valid
            )

        # ── (d) L_IGMH：精确 Hirshfeld 分片 IGMH 损失 ──────────────────
        loss_igmh = torch.tensor(0.0, device=pred_log_rho.device, dtype=pred_log_rho.dtype)
        if (w_igmh > 0
                and self.promolecular is not None
                and pred_grad is not None
                and target_grad is not None
                and target_delta_g is not None
                and target_delta_g.abs().sum() > 0
                and input_dict is not None):
            loss_igmh = self._loss_igmh(
                pred_log_rho, pred_grad, target_grad, target_rho,
                target_delta_g, valid_mask, input_dict
            )

        # ── 同方差不确定性加权 + 课程乘子 ──────────────────────────────────
        # L_total = Σ_k w_k(t) · (½·exp(-s_k)·L_k + ½·s_k)
        # w_k(t): 课程调度权重（0→1 线性渐入）
        # s_k:    可学习对数方差参数（自动平衡梯度量级）
        s = self.log_var        
        # 动态权重掩码。如果某个分支的 loss 只是常数 0 (没有 requires_grad)，
        # 则强制将该分支当步的课程权重设为 0，彻底切断优化器钻空子的途径。                            
        losses = torch.stack([loss_rho, loss_color, loss_grad, loss_igmh])
        actual_w_color = w_color if loss_color.requires_grad else 0.0
        actual_w_grad  = w_grad if loss_grad.requires_grad else 0.0
        actual_w_igmh  = w_igmh if loss_igmh.requires_grad else 0.0

        phase_weights = torch.tensor(
            [1.0, actual_w_color, actual_w_grad, actual_w_igmh],
            device=s.device, dtype=s.dtype,
        )

        # 核心加权公式：phase_weight * (0.5 * exp(-s_k) * L_k + 0.5 * s_k)
        weighted = phase_weights * (0.5 * torch.exp(-s) * losses + 0.5 * s)
        total = weighted.sum()

        if as_dict:
            # 导出各分项原始值（未加权）和学习到的 σ 值，便于 TensorBoard 监控
            with torch.no_grad():
                sigma = torch.exp(0.5 * s)   # σ_k = exp(s_k / 2)
            return {
                "loss":         total,
                "loss_rho":     loss_rho.detach(),
                "loss_color":   loss_color.detach(),
                "loss_grad":    loss_grad.detach(),
                "loss_igmh":    loss_igmh.detach(),
                "sigma_rho":    sigma[0].detach(),
                "sigma_color":  sigma[1].detach(),
                "sigma_grad":   sigma[2].detach(),
                "sigma_igmh":   sigma[3].detach(),
                "w_grad":       torch.tensor(w_grad),
                "w_color":      torch.tensor(w_color),
                "w_igmh":       torch.tensor(w_igmh),
            }
        return total

    # =========================================================================
    # 分项计算（私有方法）
    # =========================================================================

    def _loss_density(
        self,
        pred_log_rho: torch.Tensor,   # [B, P]
        target_rho:   torch.Tensor,   # [B, P]
        valid_mask:   torch.Tensor,   # [B, P] bool
        n_valid:      torch.Tensor,
    ) -> torch.Tensor:
        """
        (a) 对数域 Huber 损失（文档 §3.1）：
            L_ρ = (1/N) Σ Huber_δ(ŷ, log(ρ_true + ε))

        将真实密度转换到对数空间后，与模型的对数密度预测做 Huber 比较。
        δ=1 时大误差从二次惩罚切换为线性惩罚，提升对异常探针的鲁棒性。
        """
        log_target = torch.log(target_rho.abs().clamp(min=self.eps))
        huber_elem = self._huber(pred_log_rho, log_target)          # [B, P]
        return (huber_elem * valid_mask.float()).sum() / n_valid

    def _loss_color(
        self,
        pred_color:     torch.Tensor,   # [B, P] ∈ [-1, 1]
        target_lambda2: torch.Tensor,   # [B, P] a.u.
        valid_mask:     torch.Tensor,   # [B, P] bool
        n_valid:        torch.Tensor,
    ) -> torch.Tensor:
        """
        (b) 颜色映射平滑损失（文档 §3.3）：
            L_color = (1/N) Σ (C_pred - tanh(k · λ₂_true))²

        目标 tanh(k·λ₂) 将真实 λ₂ 映射到 [-1, 1] 的软标签。
        超参数 k 由稳健统计学推导：k = 2.0/λ₉₅（文档第 4 节），
        确保 95% 的正常 NCI 交互在 tanh 饱和区内获得纯色映射，
        同时将 5% 的极端碰撞点自动截断。
        """
        color_target = torch.tanh(self.k_tanh * target_lambda2)     # [B, P]
        color_err_sq = (pred_color - color_target) ** 2             # [B, P]
        return (color_err_sq * valid_mask.float()).sum() / n_valid

    def _loss_gradient(
        self,
        pred_grad:   torch.Tensor,   # [B, P, 3] 预测对数密度梯度 (Å⁻¹)
        target_grad: torch.Tensor,   # [B, P, 3] 真实绝对梯度 (e/Å⁴)
        target_rho:  torch.Tensor,   # [B, P] (e/Å³)
        valid_mask:  torch.Tensor,   # [B, P] bool
        n_valid:     torch.Tensor,
    ) -> torch.Tensor:
        """
        (c) 相对梯度损失（文档 §3.2）：
            L_∇ρ = L_mag + α · L_dir

        L_mag（幅度 MSE）：
            v̂_k = pred_grad（对数密度的空间梯度，已由 Trainer autograd 计算，Å⁻¹）
            v_k  = target_grad / (target_rho + ε)（真实绝对梯度归一化为相对梯度，Å⁻¹）
            L_mag = (1/N) Σ ||v̂_k - v_k||²

        L_dir（方向余弦损失）：
            w_k = ρ_k / (max_j(ρ_j) + ε)（密度归一化权重，低密度自动降权）
            L_dir = (1/N) Σ w_k · (1 - cos(v̂_k, v_k))
        """
        # 真实相对梯度：v_k = ∇ρ / (ρ + ε)，量纲 Å⁻¹
        rho_expanded    = target_rho.unsqueeze(-1) + self.eps          # [B, P, 1]
        target_rel_grad = target_grad / rho_expanded                   # [B, P, 3]

        # ── L_mag：幅度 MSE ───────────────────────────────────────────────
        diff_sq  = ((pred_grad - target_rel_grad) ** 2).sum(dim=-1)    # [B, P]
        loss_mag = (diff_sq * valid_mask.float()).sum() / n_valid

        # ── L_dir：密度加权余弦损失 ──────────────────────────────────────
        loss_dir = torch.zeros_like(loss_mag)
        if self.alpha_dir > 0:
            cos_sim = F.cosine_similarity(
                pred_grad, target_rel_grad, dim=-1, eps=1e-8
            )                                                          # [B, P]

            # 密度归一化权重：w_k = ρ_k / (max_k(ρ_k) + ε)
            rho_max = target_rho.abs().amax(dim=-1, keepdim=True) + self.eps
            weights = target_rho.abs() / rho_max                       # [B, P]

            dir_loss_elem = weights * (1.0 - cos_sim)                  # [B, P]
            loss_dir = (dir_loss_elem * valid_mask.float()).sum() / n_valid

        return loss_mag + self.alpha_dir * loss_dir

    def _loss_igmh(
        self,
        pred_log_rho:   torch.Tensor,                      # [B, P]
        pred_grad:      torch.Tensor,                      # [B, P, 3] ∇log(ρ̂), Å⁻¹
        target_grad:    torch.Tensor,                      # [B, P, 3] ∇ρ_true, e/Å⁴
        target_rho:     torch.Tensor,                      # [B, P] ρ_true, e/Å³
        target_delta_g: torch.Tensor,                      # [B, P] δg_true, e/Å⁴
        valid_mask:     torch.Tensor,                      # [B, P] bool
        input_dict:     Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        (d) 精确 IGMH Hirshfeld 分片损失（文档 §3.4）。

        与 visual_IGMH/igmh_cube_generator.py compute_igmh_dg_inter() 完全一致。
        仅将 ρ_real → ρ_pred、∇ρ_real → ∇ρ_pred 替换为神经网络输出，
        其余前分子密度（STO 自由原子）、Hirshfeld 权重等保持原始计算。

        === 算法流程 ===

        1. 从 ProMolecularField 获取前分子量（@torch.no_grad，不参与反向传播）：
           ρ_pro, ∇ρ_pro   —— 全体原子的自由态密度/梯度
           ρ_lig, G_lig     —— 配体片段的自由态密度/梯度

        2. 构建 NCI 作用域掩码 M（使用真实标签，非网络预测）：
           M = { r | ρ_min < ρ_true < ρ_max ∧ δg_true > δg_threshold }

        3. 前景精聚焦 L_fg（在 M 内）：
           L_fg = E_{r∈M} [ ||∇ρ_pred(r)| - |∇ρ_true(r)|| ]

        4. 背景假阳性抑制 L_bg（在 ¬M 中），使用精确 Hirshfeld 分片：
           对每个片段 f ∈ {lig, poc}：
               grad_f_pred = (ρ_f/ρ_pro)·∇ρ_pred - (ρ_pred/ρ_pro)·G_f
                           + (ρ_pred·ρ_f/ρ_pro²)·∇ρ_pro
           δg_pred = |grad_lig_pred| + |grad_poc_pred| - |∇ρ_pred|
           L_bg = E_{r∉M} [ max(0, δg_pred - δg_safe_margin) ]
        """
        device = pred_log_rho.device
        dtype  = pred_log_rho.dtype

        # ── 从 input_dict 提取 IGMH 所需字段 ──────────────────────────────
        probe_xyz     = input_dict["probe_xyz"]          # [B, P_max, 3]
        atom_xyz      = input_dict["atom_xyz"]           # [B, N_max, 3]
        atom_Z        = input_dict["nodes"]              # [B, N_max]
        fragment_mask = input_dict["fragment_mask"]       # [B, N_max]
        num_nodes     = input_dict["num_nodes"]          # [B]
        num_probes    = input_dict["num_probes"]         # [B]

        # ── Step 1: 计算前分子量（GPU，无梯度）─────────────────────────────
        # rho_pro:  [B, P] 前分子密度 (e/Å³)
        # grad_pro: [B, P, 3] 前分子梯度 (e/Å⁴)
        # rho_lig:  [B, P] 配体片段前分子密度 (e/Å³)
        # G_lig:    [B, P, 3] 配体片段前分子梯度 (e/Å⁴)
        rho_pro, grad_pro, rho_lig, G_lig = self.promolecular(
            probe_xyz, atom_xyz, atom_Z, fragment_mask,
            num_nodes, num_probes,
        )

        # ── 检查前分子密度是否有效（旧数据无 fragment_mask 时 δg_pred ≡ 0）──
        has_two_fragments = (rho_pro - rho_lig).abs().sum() > 1e-12
        if not has_two_fragments:
            return torch.tensor(0.0, device=device, dtype=dtype)

        # ── Step 2: 从网络输出恢复物理密度和梯度 ──────────────────────────
        # ρ_pred = exp(log_ρ̂)                               [B, P] e/Å³
        # ∇ρ_pred = ρ_pred · ∇log(ρ̂) = ρ_pred · pred_grad  [B, P, 3] e/Å⁴
        rho_pred = torch.exp(pred_log_rho.clamp(min=-30.0, max=5.0))
        grad_phys_pred = rho_pred.unsqueeze(-1) * pred_grad          # [B, P, 3]

        # ── 计算梯度幅度（用于前景损失）──────────────────────────────────
        grad_pred_norm = torch.norm(grad_phys_pred, dim=-1)          # [B, P]
        grad_true_norm = torch.norm(target_grad, dim=-1)             # [B, P]

        # ── Step 2b: NCI 掩码 M（使用真实标签定义）────────────────────────
        fg_mask = (
            valid_mask
            & (target_rho > self.rho_min)
            & (target_rho < self.rho_max)
            & (target_delta_g > self.dg_threshold)
        )                                                            # [B, P]
        bg_mask = valid_mask & (~fg_mask)                            # [B, P]

        n_fg = fg_mask.float().sum().clamp(min=1.0)
        n_bg = bg_mask.float().sum().clamp(min=1.0)

        # ── Step 3: 前景 L_fg（NCI 区域梯度幅度 MAE）────────────────────
        fg_mae = torch.abs(grad_pred_norm - grad_true_norm)          # [B, P]
        loss_fg = (fg_mae * fg_mask.float()).sum() / n_fg

        # ── Step 4: 背景 L_bg（精确 Hirshfeld 分片 δg_pred hinge loss）──
        #
        # 精确 IGMH δg 计算（与 igmh_cube_generator.py 公式一致）：
        #
        # 对片段 f，Hirshfeld 分片后的 IGMH 梯度为：
        #   grad_f = (ρ_f/ρ_pro) · ∇ρ_pred                    ← t1
        #          - (ρ_pred/ρ_pro) · G_f                      ← t2
        #          + (ρ_pred · ρ_f / ρ_pro²) · ∇ρ_pro         ← t3
        #
        # 其中：
        #   ρ_f:  片段 f 的前分子密度（STO 计算，常量）
        #   G_f:  片段 f 的前分子梯度（STO 计算，常量）
        #   ρ_pro, ∇ρ_pro: 全体原子的前分子密度/梯度（STO 计算，常量）
        #   ρ_pred, ∇ρ_pred: 神经网络预测的电子密度/梯度（参与反向传播）
        #
        # δg_pred = |grad_lig| + |grad_poc| - |∇ρ_pred|
        #   ≥ 0（三角不等式保证）

        # 安全除法：ρ_pro=0 的点不参与 IGMH 计算
        safe_rho_pro = rho_pro.clamp(min=self.eps)                   # [B, P]

        # ── 配体片段 IGMH 梯度 ───────────────────────────────────────────
        # H_lig = ρ_lig / ρ_pro（Hirshfeld 权重和）
        H_lig = rho_lig / safe_rho_pro                               # [B, P]
        # ρ_pred / ρ_pro（密度比）
        rho_ratio = rho_pred / safe_rho_pro                          # [B, P]

        # grad_lig_pred = H_lig · ∇ρ_pred - (ρ_pred/ρ_pro) · G_lig
        #              + (ρ_pred · ρ_lig / ρ_pro²) · ∇ρ_pro
        # 注：ρ_pred·ρ_lig/ρ_pro² = rho_ratio · H_lig
        grad_lig_pred = (
            H_lig.unsqueeze(-1) * grad_phys_pred                     # t1: [B, P, 3]
            - rho_ratio.unsqueeze(-1) * G_lig                        # t2: [B, P, 3]
            + (rho_ratio * H_lig).unsqueeze(-1) * grad_pro           # t3: [B, P, 3]
        )

        # ── 口袋片段 IGMH 梯度（互补关系）───────────────────────────────
        # ρ_poc = ρ_pro − ρ_lig，G_poc = ∇ρ_pro − G_lig
        rho_poc = rho_pro - rho_lig                                  # [B, P]
        G_poc   = grad_pro - G_lig                                   # [B, P, 3]
        H_poc   = rho_poc / safe_rho_pro                             # [B, P]

        grad_poc_pred = (
            H_poc.unsqueeze(-1) * grad_phys_pred
            - rho_ratio.unsqueeze(-1) * G_poc
            + (rho_ratio * H_poc).unsqueeze(-1) * grad_pro
        )

        # ── δg_pred = |grad_lig| + |grad_poc| − |∇ρ_pred| ──────────────
        # 三角不等式保证 δg ≥ 0，数值误差可能产生极小负值
        grad_lig_norm = torch.norm(grad_lig_pred, dim=-1)            # [B, P]
        grad_poc_norm = torch.norm(grad_poc_pred, dim=-1)            # [B, P]
        dg_pred = (grad_lig_norm + grad_poc_norm - grad_pred_norm).clamp(min=0.0)

        # ── 背景 hinge loss：仅当 δg_pred 超出安全缓冲时惩罚 ────────────
        hinge = torch.clamp(dg_pred - self.dg_safe_margin, min=0.0)  # [B, P]
        loss_bg = (hinge * bg_mask.float()).sum() / n_bg

        return loss_fg + loss_bg

    # =========================================================================
    # 课程调度辅助
    # =========================================================================

    @staticmethod
    def _phase_weight(step: int, start: int, end: int) -> float:
        """
        线性渐入权重：在 [start, end] 步数区间内从 0 线性增长到 1。
        step < start → 0.0（未激活）
        step ≥ end   → 1.0（完全激活）
        """
        if step < start:
            return 0.0
        if step >= end:
            return 1.0
        return (step - start) / max(end - start, 1)

    # =========================================================================
    # 调试/日志
    # =========================================================================

    def __repr__(self):
        promol_info = "enabled" if self.promolecular is not None else "disabled"
        return (
            f"{self.__class__.__name__}(\n"
            f"  eps={self.eps}, huber_delta={self.huber_delta},\n"
            f"  k_tanh={self.k_tanh}, alpha_dir={self.alpha_dir},\n"
            f"  rho_min={self.rho_min}, rho_max={self.rho_max},\n"
            f"  dg_threshold={self.dg_threshold}, dg_safe_margin={self.dg_safe_margin},\n"
            f"  phase1_end={self.phase1_end}, phase2_end={self.phase2_end},\n"
            f"  promolecular={promol_info},\n"
            f"  log_var={self.log_var.data.tolist()}\n"
            f")"
        )
