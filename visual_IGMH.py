"""
visual_IGMH.py — 端到端 IGMH 可视化生成 (集成全自动管线版)
===========================================================
从原始 Protein 和 Ligand 结构出发，全自动完成：
  1. AMBER 复合物参数化 (prep_amber)
  2. QM/MM 区域智能划分与屏蔽 (cut_qmmm)
  3. ORCA 拓扑提取与转换 (write_orca)
  4. 载入 DeepDFT PaiNN 模型进行密度与 IGMH 推理
  5. 生成供 VMD 可视化的 sl2r 和 dg_inter cube 文件
  6. 提取 NCI 虚拟锚点并生成交互式 HTML 3D 图表

使用方法:
  python visual_IGMH.py \
      -p /home/hk/project/test_complex/3rfm.pdb \
      -l /home/hk/project/test_complex/3rfm_B_CFF.sdf \
      -w ./amber_complex_out \
      --config configs/train_IGMH_painn_mm_config.yaml \
      --checkpoint results/deepdft_painn_igmh_mm/checkpoint.pt \
      --gpu_id 3 \
      --clean
"""

import os
import sys
import argparse
import time
import shutil
import numpy as np
import torch
import plotly.graph_objects as go

# 确保项目根目录在 sys.path 中
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
    
# =========================================================================
# 导入即将重构的子模块接口 (提前定义好握手协议)
# =========================================================================
from tools_complex.parse_struct_file import parse_complex_for_igmh
from src.test import IGMHInferenceEngine
from tools_complex.IGMH_functions import (
    BOHR_TO_ANGS, ANGS_TO_BOHR,
    setup_grid, generate_grid_points, prescreen_grid, write_cube_file,
    load_sto_table, compute_pro_density, extract_nci_anchors_meanshift
)
from tools_complex.amber_prep import run_amber_prep
from tools_complex.cut_qmmm import run_cut
from tools_complex.write_orca import write_orca_inp


def run_igmh_inference(source_path, config, checkpoint, gpu_id=0, 
                       grid_spacing=0.20, aug3d=2.0, igm_vdwscl=1.5, 
                       batch_size=5000, sto_h5=None, rho_pro_max=0.15):
    """
    核心的深度学习推理模块，不涉及文件 IO，纯计算并返回数据矩阵。
    """
    t_start = time.time()

    # ================================================================
    # 1. 解析复合物文件夹
    # ================================================================
    print("=" * 60)
    print("[Step 4] 解析复合物结构特征 (Parsing complex structure)...")
    print("=" * 60)

    data = parse_complex_for_igmh(source_path)

    qm_coords = data['qm_coords']          # [N, 3] Angstrom
    qm_Z = data['qm_Z']                    # [N]
    fragment_mask = data['fragment_mask']    # [N] int8
    ligand_indices = data['ligand_indices']  # list
    pocket_indices = data['pocket_indices']  # list
    mm_coords = data['mm_coords']           # [M, 3] Angstrom
    mm_charges = data['mm_charges']         # [M]

    system_name = os.path.basename(source_path.rstrip('/'))
    print(f"  System: {system_name}")
    print(f"  QM atoms: {len(qm_Z)} (Ligand={len(ligand_indices)}, Pocket={len(pocket_indices)})")
    print(f"  MM atoms: {len(mm_charges)}")

    # ================================================================
    # 2. 初始化推理引擎
    # ================================================================
    print("\n" + "=" * 60)
    print("[Step 5] 载入模型与推理引擎 (Loading model and engine)...")
    print("=" * 60)

    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")

    import yaml
    with open(config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    sto_h5_path = sto_h5 or cfg.get('loss', {}).get('sto_h5_path',
                    os.path.join(_PROJECT_ROOT, 'free_atom_sto.h5'))

    engine = IGMHInferenceEngine(
        config_path=config,
        checkpoint_path=checkpoint,
        sto_h5_path=sto_h5_path,
        device=device,
    )

    # ================================================================
    # 3. 构建三维网格并预筛选
    # ================================================================
    print("\n" + "=" * 60)
    print("[Step 6] 构建三维网格与预筛选 (Building 3D grid)...")
    print("=" * 60)

    qm_coords_bohr = qm_coords * ANGS_TO_BOHR
    grid_info = setup_grid(qm_coords_bohr, grid_spacing=grid_spacing, aug3d=aug3d)
    all_grid_points_bohr = generate_grid_points(grid_info)

    active_mask = prescreen_grid(
        all_grid_points_bohr, qm_coords_bohr, qm_Z,
        ligand_indices, pocket_indices,
        igm_vdwscl=igm_vdwscl,
        grid_info=grid_info,
    )

    active_points_bohr = all_grid_points_bohr[active_mask]
    n_active = len(active_points_bohr)
    print(f"  Active grid points (vdW prescreen): {n_active}")

    print(f"\n  Applying Great Filter (rho_pro <= {rho_pro_max} a.u.) ...")
    sto_table = load_sto_table(sto_h5_path)
    rho_pro_active = compute_pro_density(qm_coords_bohr, qm_Z, active_points_bohr, sto_table)
    nci_mask = rho_pro_active <= rho_pro_max

    nci_points_bohr = active_points_bohr[nci_mask]
    nci_points_angs = nci_points_bohr * BOHR_TO_ANGS
    n_nci = len(nci_points_angs)
    print(f"  NCI-safe grid points: {n_nci}/{n_active} ({n_nci/max(n_active,1)*100:.1f}%)")

    # ================================================================
    # 4. 批量推理
    # ================================================================
    print("\n" + "=" * 60)
    print("[Step 7] 神经网络批量推理 (Running NN inference)...")
    print("=" * 60)

    t_infer = time.time()
    results = engine.predict_grid(
        qm_coords=qm_coords,
        qm_Z=qm_Z,
        fragment_mask=fragment_mask,
        mm_coords=mm_coords,
        mm_charges=mm_charges,
        grid_points_angs=nci_points_angs,
        batch_size=batch_size,
    )
    print(f"  Inference time: {time.time() - t_infer:.1f}s")

    # ================================================================
    # 5. 组装完整三维标量场结果
    # ================================================================
    N_total = grid_info['n_total']
    active_indices = np.where(active_mask)[0]
    nci_global_indices = active_indices[nci_mask]

    BOHR3 = BOHR_TO_ANGS ** 3
    sl2r_nci_au = results['sl2r'] * BOHR3
    BOHR4 = BOHR_TO_ANGS ** 4
    dg_nci_au = results['dg_inter'] * BOHR4

    sl2r_nci_au = np.nan_to_num(sl2r_nci_au, nan=0.0, posinf=0.0, neginf=0.0)
    dg_nci_au = np.nan_to_num(dg_nci_au, nan=0.0, posinf=0.0, neginf=0.0)
    sl2r_nci_au = np.clip(sl2r_nci_au, -0.05, 0.05)
    dg_nci_au = np.clip(dg_nci_au, 0.0, 1.0)

    sl2r_full = np.zeros(N_total, dtype=np.float64)
    sl2r_full[nci_global_indices] = sl2r_nci_au
    dg_full = np.zeros(N_total, dtype=np.float64)
    dg_full[nci_global_indices] = dg_nci_au

    print(f"  Total Neural Network step time: {time.time() - t_start:.1f}s")

    # 封装计算结果并返回
    return {
        "system_name": system_name,
        "qm_coords_bohr": qm_coords_bohr,
        "qm_Z": qm_Z,
        "fragment_mask": fragment_mask,
        "grid_info": grid_info,
        "all_grid_points_bohr": all_grid_points_bohr,
        "active_mask": active_mask,
        "sl2r_full": sl2r_full,
        "dg_full": dg_full
    }

def visualize_anchors_plotly(
    atom_coords_bohr, atom_Z, qm_fragment_mask, 
    anchors_angs, anchor_colors, 
    output_html="nci_anchors_view.html"
):
    """
    使用 Plotly 渲染 QM 配体、QM 蛋白质和 NCI 虚拟锚点
    qm_fragment_mask: 0=配体(紫色), 1=蛋白质口袋(绿色)
    """
    BOHR_TO_ANGS = 0.529177210903
    coords_angs = atom_coords_bohr * BOHR_TO_ANGS

    # 分离配体和蛋白质原子
    ligand_mask = (qm_fragment_mask == 0)
    pocket_mask = (qm_fragment_mask == 1)

    ligand_coords = coords_angs[ligand_mask]
    pocket_coords = coords_angs[pocket_mask]

    fig = go.Figure()

    # 1. 绘制蛋白质口袋原子 (绿色，较小透明度)
    if len(pocket_coords) > 0:
        fig.add_trace(go.Scatter3d(
            x=pocket_coords[:, 0], y=pocket_coords[:, 1], z=pocket_coords[:, 2],
            mode='markers',
            marker=dict(size=4, color='lightgreen', opacity=0.4),
            name='Pocket Atoms'
        ))

    # 2. 绘制配体原子 (紫色，不透明)
    if len(ligand_coords) > 0:
        fig.add_trace(go.Scatter3d(
            x=ligand_coords[:, 0], y=ligand_coords[:, 1], z=ligand_coords[:, 2],
            mode='markers',
            marker=dict(size=6, color='purple', opacity=0.9),
            name='Ligand Atoms'
        ))

    # 3. 绘制 NCI 虚拟锚点 (根据受力类型着色，更大尺寸)
    if len(anchors_angs) > 0:
        fig.add_trace(go.Scatter3d(
            x=anchors_angs[:, 0], y=anchors_angs[:, 1], z=anchors_angs[:, 2],
            mode='markers',
            marker=dict(
                size=12, 
                color=anchor_colors, 
                symbol='diamond', # 用钻石形状区分物理原子
                opacity=1.0,
                line=dict(color='black', width=1) # 加个黑边看起来更立体
            ),
            name='NCI Anchors'
        ))

    # 设置布局参数，保持三轴比例一致 (防止分子变形)
    fig.update_layout(
        scene=dict(
            aspectmode='data', 
            xaxis_title='X (Å)',
            yaxis_title='Y (Å)',
            zaxis_title='Z (Å)'
        ),
        title="IGMH NCI Anchors vs QM System",
        margin=dict(l=0, r=0, b=0, t=40)
    )

    fig.write_html(output_html)
    print(f"[Plotly] 可视化文件已保存至: {output_html}")

def main():
    parser = argparse.ArgumentParser(description="End-to-End Pipeline: From PDB/Ligand to IGMH Cubes & Anchors")
    
    # ── 流程前端参数 (前置准备) ──
    pipeline_group = parser.add_argument_group("1. Pipeline Input Options")
    pipeline_group.add_argument("-p", "--protein", required=True, help="Input protein PDB file")
    pipeline_group.add_argument("-l", "--ligand", required=True, help="Input ligand file (mol2/sdf)")
    pipeline_group.add_argument("-w", "--workdir", default="./output_complex", help="Working directory for intermediate and final files")
    pipeline_group.add_argument("--cutoff", type=float, default=5.0, help="QM Pocket cutoff distance (default: 10.0)")
    pipeline_group.add_argument("--clean", action="store_true", help="Clean up temporary files in workdir after generation")
    
    # ── 深度学习模型参数 (后置推理) ──
    nn_group = parser.add_argument_group("2. Neural Network Options")
    nn_group.add_argument("--config", type=str, default="configs/train_IGMH_painn_noMM_config.yaml", help="Training config YAML")
    nn_group.add_argument("--checkpoint", type=str, default="results/deepdft_painn_igmh_nomm/checkpoint.pt", help="Model checkpoint .pt")
    nn_group.add_argument("--gpu_id", type=int, default=0, help="GPU device ID")
    nn_group.add_argument("--grid_spacing", type=float, default=0.20, help="Grid spacing in Bohr")
    nn_group.add_argument("--batch_size", type=int, default=20000, help="Probe points per batch")

    args = parser.parse_args()

    # 统一前缀名，所有中间文件将以这个前缀开头，避免命名推断错误
    system_prefix = "system"
    workdir = os.path.abspath(args.workdir)
    os.makedirs(workdir, exist_ok=True)
    
    # 固定的最终输出文件夹
    final_output_dir = os.path.abspath("./igmh_nn_output")
    os.makedirs(final_output_dir, exist_ok=True)

    pipeline_start = time.time()
    print(f"\n🚀 [PIPELINE START] 正在启动端到端 IGMH 生成管线...")
    print(f"工作目录设定为: {workdir}")
    print(f"最终输出设定为: {final_output_dir}\n")

    # ================================================================
    # 步骤 1: AMBER 预处理 (加氢、查参、组装)
    # ================================================================
    prmtop_path, dry_pdb_path = run_amber_prep(
        protein_path=args.protein,
        ligand_path=args.ligand,
        workdir=workdir,
        prefix=system_prefix
    )

    # ================================================================
    # 步骤 2: 划定 QM/MM 边界并进行电荷屏蔽，生成绝对坐标系
    # ================================================================
    qm_indices, qm_pdb_path, xyz_path, qm_total_charge = run_cut(
        prmtop_path=prmtop_path,
        pdb_path=dry_pdb_path,
        workdir=workdir,
        cutoff=args.cutoff,
        qm_mode=0,            # 默认提取 口袋+配体 作为 QM 区
        prefix=system_prefix
    )

    # ================================================================
    # 步骤 3: ORCA 力场转换与输入文件生成
    # ================================================================
    write_orca_inp(
        qm_indices=qm_indices,
        total_charge=qm_total_charge,
        prmtop_path=prmtop_path,
        xyz_path=xyz_path,
        workdir=workdir,
        prefix=system_prefix
    )

    # ================================================================
    # 步骤 4: 调用深度学习模型，获取空间标量场预测, infer_out 包含了所有必要的配体蛋白质信息、坐标、网格信息、dg_inter和预测结果
    # ================================================================
    infer_out = run_igmh_inference(
        source_path=workdir,
        config=args.config,
        checkpoint=args.checkpoint,
        gpu_id=args.gpu_id,
        grid_spacing=args.grid_spacing,
        batch_size=args.batch_size
    )
    
    # ================================================================
    # 步骤 5: 利用返回数据生成 Cube 文件
    # ================================================================
    print("\n" + "=" * 60)
    print("[Step 8] 生成 Cube 文件与交互图表 (Outputs Generation)...")
    print("=" * 60)
    
    sys_name = infer_out['system_name']
    
    write_cube_file(
        filepath=os.path.join(final_output_dir, f"{sys_name}_sl2r.cube"),
        comment1=f"sign(lambda2)*rho from NN — {sys_name}",
        comment2="Generated by visual_IGMH.py (QM_encoder)",
        atom_coords_bohr=infer_out['qm_coords_bohr'],
        atom_Z=infer_out['qm_Z'],
        grid_info=infer_out['grid_info'],
        data_3d=infer_out['sl2r_full'],
    )

    write_cube_file(
        filepath=os.path.join(final_output_dir, f"{sys_name}_dg_inter.cube"),
        comment1=f"IGMH dg_inter from NN — {sys_name}",
        comment2="Generated by visual_IGMH.py (QM_encoder)",
        atom_coords_bohr=infer_out['qm_coords_bohr'],
        atom_Z=infer_out['qm_Z'],
        grid_info=infer_out['grid_info'],
        data_3d=infer_out['dg_full'],
    )

    print(f"\n✨ VMD visualization hint:")
    print(f"  vmd -m {final_output_dir}/{sys_name}_dg_inter.cube {final_output_dir}/{sys_name}_sl2r.cube")

    # ================================================================
    # 步骤 6: 聚类提取虚拟锚点并绘制 Plotly
    # ================================================================
    print(f"\n[Step 9] 进行高斯均值漂移聚类，生成 NCI 虚拟锚点...")
    
    anchors_angs, anchor_colors = extract_nci_anchors_meanshift(
        grid_points_bohr=infer_out['all_grid_points_bohr'], 
        dg_inter=infer_out['dg_full'], 
        sl2r=infer_out['sl2r_full'], 
        active_mask=infer_out['active_mask'], 
        bandwidth_angs=1.5,     # 设定锚点的空间分辨率
        dg_threshold=0.002,      # 忽略背景噪音
        min_dist_angs=0.8,  # 新增: 最小排斥距离
    )
    
    if len(anchors_angs) > 0:
        html_out = os.path.join(final_output_dir, f"{sys_name}_nci_anchors.html")
        visualize_anchors_plotly(
            atom_coords_bohr=infer_out['qm_coords_bohr'],
            atom_Z=infer_out['qm_Z'],
            qm_fragment_mask=infer_out['fragment_mask'],
            anchors_angs=anchors_angs,
            anchor_colors=anchor_colors,
            output_html=html_out
        )

    # ================================================================
    # 步骤 7: 可选的临时文件清理环节
    # ================================================================
    if args.clean:
        print("\n" + "=" * 60)
        print(f"🧹 [CLEANUP] 正在清理临时工作目录: {workdir} ...")
        print("=" * 60)
        try:
            shutil.rmtree(workdir)
            print("  清理完成！临时文件已全部删除。")
        except Exception as e:
            print(f"  清理时遇到警告: {e}")

    print(f"\n🎉 [PIPELINE FINISHED] 整体流水线运行完毕！总耗时: {time.time() - pipeline_start:.1f}s")


if __name__ == "__main__":
    main()