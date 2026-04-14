"""
test.py — IGMH 推理引擎
========================
封装模型加载、批量推理（含 autograd 梯度计算）及 IGMH δg_inter 物理量计算。

使用方式:
    from src.test import IGMHInferenceEngine

    engine = IGMHInferenceEngine(config_path, checkpoint_path, sto_h5_path, device)
    results = engine.predict_grid(
        qm_coords, qm_Z, fragment_mask,
        mm_coords, mm_charges,
        grid_points_angs, batch_size=5000,
    )
    # results: dict with keys rho, grad_rho, color, sl2r, dg_inter
"""

import os
import sys
import yaml
import numpy as np
import torch
from functools import partial

# 确保项目根目录在 sys.path 中
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.train_qmmm import build_model
from src.data.graph_construction import GraphConstructor
from src.data.collate import collate_list_of_dicts
from src.models.loss import ProMolecularField


class IGMHInferenceEngine:
    """
    IGMH 端到端推理引擎。

    功能:
      1. 加载训练好的 DeepDFTPainnModel 权重
      2. 对任意空间探针点进行密度/梯度/符号场推理
      3. 利用 ProMolecularField (GPU STO) 计算 Hirshfeld δg_inter
    """

    def __init__(self, config_path, checkpoint_path, sto_h5_path, device,
                 cutoff=None):
        """
        Parameters
        ----------
        config_path     : str   训练配置 YAML 路径
        checkpoint_path : str   checkpoint.pt 路径
        sto_h5_path     : str   free_atom_sto.h5 路径
        device          : torch.device
        cutoff          : float 截断半径 (A), None 则从配置中读取
        """
        self.device = device
        # >>> 新增：丝滑指定设备的核心逻辑 >>>
        # 如果传入的是 GPU 设备，强制让当前 PyTorch 进程认这块卡为 "老大"
        # 这样后面的 torch.cuda.empty_cache() 就只会去清空你指定的卡，再也不会去碰 GPU 0 了！
        if self.device.type == 'cuda':
            torch.cuda.set_device(self.device)

        # ── 1. 解析配置 ─────────────────────────────────────────────
        with open(config_path, 'r', encoding='utf-8') as f:
            self.cfg = yaml.safe_load(f)

        self.cutoff = cutoff or self.cfg['graph']['cutoff']

        # ── 2. 构建并加载模型 ───────────────────────────────────────
        self.model = build_model(self.cfg, cutoff=self.cutoff)
        self._load_checkpoint(checkpoint_path)
        self.model.to(self.device)
        self.model.eval()
        print(f"[Engine] Model loaded on {self.device}, cutoff={self.cutoff} A")
        
        # >>> 新增：冻结权重，挽救 80% 的显存占用 >>> 放心加，绝对不会影响你算 probe_xyz 的空间梯度
        for param in self.model.parameters():
            param.requires_grad = False

        # ── 3. 图构建器 (不限制探针数量) ───────────────────────────
        self.graph_ctor = GraphConstructor(cutoff=self.cutoff, num_probes=None)

        # ── 4. ProMolecularField (GPU STO 计算) ────────────────────
        self.promol = ProMolecularField(sto_h5_path=sto_h5_path)
        self.promol.to(self.device)
        self.promol.eval()
        print(f"[Engine] ProMolecularField loaded from {sto_h5_path}")

    def _load_checkpoint(self, checkpoint_path):
        """加载权重, 处理 DDP module. 前缀"""
        ckpt = torch.load(checkpoint_path, map_location='cpu')
        if 'model' in ckpt:
            state_dict = ckpt['model']
        elif 'state_dict' in ckpt:
            state_dict = ckpt['state_dict']
        else:
            state_dict = ckpt

        # 去除 DDP 的 module. 前缀
        cleaned = {}
        for k, v in state_dict.items():
            new_k = k.replace('module.', '', 1) if k.startswith('module.') else k
            cleaned[new_k] = v

        self.model.load_state_dict(cleaned)
        print(f"[Engine] Checkpoint loaded: {checkpoint_path}")

    # ─────────────────────────────────────────────────────────────────
    # 单批次推理
    # ─────────────────────────────────────────────────────────────────
    def predict_batch(self, qm_coords, qm_Z, fragment_mask,
                      mm_coords, mm_charges, probe_points_angs):
        """
        对一批探针点执行推理, 返回全部 IGMH 所需物理量。

        Parameters
        ----------
        qm_coords        : ndarray [N, 3] float32 (Angstrom)
        qm_Z             : ndarray [N] int32
        fragment_mask     : ndarray [N] int8 (0=ligand, 1=pocket)
        mm_coords         : ndarray [M, 3] float32 (Angstrom)
        mm_charges        : ndarray [M] float32
        probe_points_angs : ndarray [P, 3] float32 (Angstrom)

        Returns
        -------
        dict:
            rho       : ndarray [P] (e/A^3)
            grad_rho  : ndarray [P, 3] (e/A^4)
            color     : ndarray [P] ([-1, 1])
            sl2r      : ndarray [P] (color * rho)
            dg_inter  : ndarray [P] (e/A^4)
        """
        # ── 构建图字典 ──────────────────────────────────────────────
        # 注意: 训练数据中 MM 原子数量均为 0, 模型从未见过 MM 静电场输入。
        # 因此传入空 MM 数组以匹配训练分布, 避免 MMPhysicsField 产生 。但是后期需要调试
        # 非零 V/E 导致 NaN。
        data_dict = {
            'qm_positions': qm_coords.astype(np.float32),
            'qm_numbers': qm_Z.astype(np.int64),
            'qm_fragment_mask': fragment_mask.astype(np.int8),
            'mm_positions': mm_coords.astype(np.float32),
            'mm_charges': mm_charges.astype(np.float32),
            'probe_xyz': probe_points_angs.astype(np.float32),
        }
        graph_dict = self.graph_ctor(data_dict)

        # 构建 batch (单样本)
        batch = collate_list_of_dicts([graph_dict], pin_memory=False)
        batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}
        # >>> 添加这行诊断代码 >>>
        print(f"[DEBUG] QM原子数: {batch['num_nodes'][0]}, "
              f"QM-QM边数: {batch['num_atom_edges'][0]}, "
              f"探针-QM边数: {batch['num_probe_edges'][0]}")
        # <<< 诊断代码结束 <<<
        # ── 开启探针坐标梯度追踪 ───────────────────────────────────
        probe_xyz = batch['probe_xyz'].detach().requires_grad_(True)
        batch['probe_xyz'] = probe_xyz

        # ── 前向传播 ───────────────────────────────────────────────
        output = self.model(batch)

        if isinstance(output, dict):
            pred_log_rho = output['log_rho']   # [1, P]
            pred_color = output.get('color')   # [1, P] or None
        else:
            pred_log_rho = output
            pred_color = None

        # ── autograd 求 ∇log(ρ) ────────────────────────────────────
        grad_log_rho = torch.autograd.grad(
            outputs=pred_log_rho.sum(),
            inputs=probe_xyz,
            create_graph=False,
        )[0]  # [1, P, 3]

        # ── 物理量还原 ─────────────────────────────────────────────
        # 训练数据 rho ∈ [0.000675, 1.012] e/Å³, 限制到合理范围防止外推
        RHO_MAX_LOG = 0.5   # ln(1.65) — 略高于训练上界, 防止离谱预测
        rho = torch.exp(torch.clamp(pred_log_rho, min=-30.0, max=RHO_MAX_LOG))  # [1, P]
        grad_rho = rho.unsqueeze(-1) * grad_log_rho   # [1, P, 3] (e/A^4)

        # ── sign(λ₂)·ρ ≈ color * rho (continuous) ─────────────────
        P = int(batch['num_probes'][0].item())
        if pred_color is not None:
            sl2r = pred_color[0, :P] * rho[0, :P]
        else:
            sl2r = rho[0, :P]

        # ── δg_inter (Hirshfeld 分片) ──────────────────────────────
        dg_inter = self._compute_dg_inter(
            rho=rho,
            grad_rho=grad_rho,
            batch=batch,
            P=P,
        )

        # ── 转 numpy ───────────────────────────────────────────────
        rho_np = rho[0, :P].detach().cpu().numpy()
        grad_rho_np = grad_rho[0, :P].detach().cpu().numpy()
        color_np = pred_color[0, :P].detach().cpu().numpy() if pred_color is not None else np.zeros(P)
        sl2r_np = sl2r.detach().cpu().numpy()
        dg_np = dg_inter[:P]

        return {
            'rho': rho_np,
            'grad_rho': grad_rho_np,
            'color': color_np,
            'sl2r': sl2r_np,
            'dg_inter': dg_np,
        }

    def _compute_dg_inter(self, rho, grad_rho, batch, P):
        """
        利用 ProMolecularField 计算 Hirshfeld δg_inter。
        公式与 loss.py _loss_igmh 完全一致。

        Returns: ndarray [P] (e/A^4)
        """
        # rho_pro 过小时 Hirshfeld 除法数值不稳, 用物理下界保护
        # 0.001 e/Å³ ≈ 0.00015 a.u., 远低于 NCI 区域密度
        RHO_PRO_FLOOR = 1e-3  # e/Å³

        # ProMolecularField 计算 STO 前分子量
        with torch.no_grad():
            rho_pro, grad_pro, rho_lig, G_lig = self.promol(
                batch['probe_xyz'],
                batch['atom_xyz'],
                batch['nodes'],
                batch['fragment_mask'],
                batch['num_nodes'],
                batch['num_probes'],
            )

        # 安全除法 — 物理下界
        safe_rho_pro = rho_pro.clamp(min=RHO_PRO_FLOOR)  # [1, P_max]
        H_lig = rho_lig / safe_rho_pro              # [1, P]
        rho_1p = rho / safe_rho_pro                  # [1, P]

        # 配体片段 IGMH 梯度
        grad_lig = (
            H_lig.unsqueeze(-1) * grad_rho
            - rho_1p.unsqueeze(-1) * G_lig
            + (rho_1p * H_lig).unsqueeze(-1) * grad_pro
        )  # [1, P, 3]

        # 口袋片段 (互补)
        rho_poc = rho_pro - rho_lig
        G_poc = grad_pro - G_lig
        H_poc = rho_poc / safe_rho_pro

        grad_poc = (
            H_poc.unsqueeze(-1) * grad_rho
            - rho_1p.unsqueeze(-1) * G_poc
            + (rho_1p * H_poc).unsqueeze(-1) * grad_pro
        )

        # δg_inter = |grad_lig| + |grad_poc| - |grad_rho|
        grad_lig_norm = torch.norm(grad_lig[0, :P], dim=-1)
        grad_poc_norm = torch.norm(grad_poc[0, :P], dim=-1)
        grad_rho_norm = torch.norm(grad_rho[0, :P], dim=-1)

        dg = (grad_lig_norm + grad_poc_norm - grad_rho_norm).clamp(min=0.0)

        # 在 rho_pro 极低区域 (远离原子) 置零, 抑制数值噪声
        promol_valid = (rho_pro[0, :P] > RHO_PRO_FLOOR).float()
        dg = dg * promol_valid

        return dg.detach().cpu().numpy()

    # ─────────────────────────────────────────────────────────────────
    # 大规模网格推理 (分批循环)
    # ─────────────────────────────────────────────────────────────────
    def predict_grid(self, qm_coords, qm_Z, fragment_mask,
                     mm_coords, mm_charges,
                     grid_points_angs, batch_size=5000):
        """
        对大规模网格点分批推理。

        Parameters
        ----------
        grid_points_angs : ndarray [N_total, 3] (Angstrom)
        batch_size       : int 每批探针点数

        Returns
        -------
        dict: 同 predict_batch, 但结果拼接为完整网格
        """
        N = len(grid_points_angs)
        n_batches = (N + batch_size - 1) // batch_size

        all_rho = []
        all_grad = []
        all_color = []
        all_sl2r = []
        all_dg = []

        print(f"[Engine] Predicting {N} points in {n_batches} batches (bs={batch_size})")

        for i in range(n_batches):
            start = i * batch_size
            end = min(start + batch_size, N)
            probe_batch = grid_points_angs[start:end]

            result = self.predict_batch(
                qm_coords, qm_Z, fragment_mask,
                mm_coords, mm_charges,
                probe_batch,
            )

            all_rho.append(result['rho'])
            all_grad.append(result['grad_rho'])
            all_color.append(result['color'])
            all_sl2r.append(result['sl2r'])
            all_dg.append(result['dg_inter'])

            if (i + 1) % 20 == 0 or (i + 1) == n_batches:
                print(f"  batch {i+1}/{n_batches} done")


        return {
            'rho': np.concatenate(all_rho),
            'grad_rho': np.concatenate(all_grad),
            'color': np.concatenate(all_color),
            'sl2r': np.concatenate(all_sl2r),
            'dg_inter': np.concatenate(all_dg),
        }
