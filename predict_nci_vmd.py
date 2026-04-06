"""
    此代码文件实现了一个完整的流程，用于在指定的 QM/MM 体系上运行 NCI 分析，核心步骤包括：
1. 自动选择空闲 GPU 进行推理计算。
2. 加载训练好的深度学习模型权重，并准备输入数据。
3. 通过模型预测探针点的电子密度和梯度，并计算 RDG 以过滤出 NCI 相关的点。
4. 对过滤后的点构建 Micro-stencil，利用有限差分方法计算局部的二阶导数矩阵（Hessian），并提取特征值以计算最终的 sign(lambda_2)*rho 映射值。
5. 导出真实分子骨架和 NCI 点云为 PDB 文件，并生成一个 VMD tcl 脚本，自动加载并渲染这两部分数据，方便用户可视化分析。
    该流程实现了从模型预测到可视化的全链路自动化，极大地简化了用户的操作步骤，同时提供了丰富的日志输出以便于调试和验证。
"""
import argparse
import os
import torch
import yaml
import numpy as np
import h5py
import glob
from src.data.dataset import DensityData, DensityGraphDataset
from src.data.collate import collate_list_of_dicts
from src.data.graph_construction import GraphConstructor
from src.train_qmmm import build_model  # 复用你 train_qmmm.py 中的模型构建工厂

# 常量：用于计算 RDG
PI = np.pi
C_RDG = 2.0 * (3.0 * PI**2)**(1/3)

# 简单的原子序数到元素符号的映射（导出真实分子 PDB 时使用）
Z_TO_SYMBOL = {1: 'H', 6: 'C', 7: 'N', 8: 'O', 9: 'F', 15: 'P', 16: 'S', 17: 'Cl', 35: 'Br', 53: 'I'}

def parse_args():
    parser = argparse.ArgumentParser(description="Run NCI Analysis on a specific QM/MM system using DL model.")
    parser.add_argument('--system_name', type=str, required=True, help="Target system name (e.g., '1abc_complex')")
    parser.add_argument('--model_path', type=str, default='/home/hk/project/QM_encoder/results/deepdft_painn_baseline/checkpoint.pt', help="Path to the trained model weights (.pt)")
    parser.add_argument('--data_dir', type=str, default='/home/hk/project/surface_hdf5', help="Directory containing system data")
    parser.add_argument('--rdg_threshold', type=float, default=0.5, help="Threshold to filter background (default: 0.5)")
    parser.add_argument('--h', type=float, default=1e-3, help="Finite difference step size for Micro-stencil")
    parser.add_argument('--out_dir', type=str, default='./nci_outputs', help="Output directory for PDBs and VMD scripts")
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument("--config", type=str, default="/home/hk/project/QM_encoder/configs/train_deepdft_painn_config.yaml", help="模型对应的 YAML 配置文件路径")
    return parser.parse_args()

def get_best_device():
    """
    遍历所有可用的 GPU，返回当前空闲显存最大的一张卡。
    如果没有 GPU，则返回 cpu。
    """
    if not torch.cuda.is_available():
        print("[*] 未检测到 GPU，使用 CPU 进行推理。")
        return 'cpu'

    best_gpu_id = 0
    max_free_memory = 0

    num_gpus = torch.cuda.device_count()
    for i in range(num_gpus):
        # mem_get_info 返回 (free_memory, total_memory) 单位为 Byte
        free_mem, total_mem = torch.cuda.mem_get_info(i)
        
        if free_mem > max_free_memory:
            max_free_memory = free_mem
            best_gpu_id = i

    max_free_mb = max_free_memory / (1024 ** 2)
    max_free_gb = max_free_memory / (1024 ** 3)
    
    print(f"[*] 自动调度：找到空闲显存最大的 GPU -> cuda:{best_gpu_id}")
    print(f"[*] 该卡当前可用显存: {max_free_gb:.2f} GB ({max_free_mb:.2f} MB)")
    
    return f"cuda:{best_gpu_id}"

def export_real_molecule_pdb(filepath, coords, atom_types):
    """导出真实的分子骨架为 PDB 文件"""
    with open(filepath, 'w') as f:
        for i, (coord, z) in enumerate(zip(coords, atom_types)):
            symbol = Z_TO_SYMBOL.get(int(z), 'X')
            f.write(f"ATOM  {i+1:>5} {symbol:<4} MOL A   1    {coord[0]:8.3f}{coord[1]:8.3f}{coord[2]:8.3f}  1.00  0.00          {symbol:>2}\n")
    print(f"[Info] Real molecule saved to {filepath}")

def export_nci_point_cloud_pdb(filepath, coords, colors):
    """导出 NCI 点云为 '伪装' PDB 文件，颜色值藏在 B-factor 列"""
    with open(filepath, 'w') as f:
        for i, (coord, color) in enumerate(zip(coords, colors)):
            f.write(f"ATOM  {i+1:>5}  X   NCI A   1    {coord[0]:8.3f}{coord[1]:8.3f}{coord[2]:8.3f}  1.00{color:8.4f}           X\n")
    print(f"[Info] NCI point cloud saved to {filepath} (Total points: {len(coords)})")

def generate_vmd_script(script_path, real_mol_pdb, nci_pts_pdb):
    """生成自动执行双轨渲染的 VMD tcl 脚本"""
    tcl_content = f"""# VMD 自动渲染脚本
display projection Orthographic
axes location Off
color Display Background white

# 1. 渲染真实分子
mol new {{{real_mol_pdb}}}
mol delrep 0 top
mol representation CPK 0.8 0.3 12 12
mol color Element
mol material Opaque
mol addrep top

# 2. 渲染预测出的 NCI 点云
mol new {{{nci_pts_pdb}}}
mol delrep 0 top
mol representation VDW 0.08 12
mol color Beta
mol material Opaque
mol addrep top

# 3. 颜色映射设定 (经典 BGR)
mol scaleminmax top 0 -0.05 0.05
color scale method BGR

puts "Render complete! You can manually rotate or adjust thresholds."
"""
    with open(script_path, 'w') as f:
        f.write(tcl_content)
    print(f"[Info] VMD render script saved to {script_path}")

def get_micro_stencil_points(center_points, h):
    """生成用于有限差分的 6 个局部探测点: Px+, Px-, Py+, Py-, Pz+, Pz-"""
    N = center_points.shape[0]
    shifts = torch.tensor([
        [h, 0, 0], [-h, 0, 0],
        [0, h, 0], [0, -h, 0],
        [0, 0, h], [0, 0, -h]
    ], device=center_points.device, dtype=center_points.dtype) # Shape: [6, 3]
    stencil_points = center_points.unsqueeze(1) + shifts.unsqueeze(0)
    return stencil_points

def load_system_from_hdf5(data_dir, system_name):
    """遍历 data_dir 寻找指定体系的 HDF5 数据并提取为字典，对齐 GraphConstructor 接口"""
    h5_files = glob.glob(os.path.join(data_dir, "*.h5")) 
    for fpath in h5_files:
        with h5py.File(fpath, 'r', libver='latest') as hf:
            if system_name in hf:
                print(f"[*] 成功在 {os.path.basename(fpath)} 中命中体系: {system_name}")
                group = hf[system_name]
                
                # 返回原始 numpy 数组构成的字典，供 GraphConstructor 使用
                data_dict = {
                    "qm_positions": group['qm_positions'][:],
                    "qm_numbers": group['qm_numbers'][:],
                    "mm_positions": group['mm_positions'][:],
                    "mm_charges": group['mm_charges'][:],
                    "probe_xyz": group['probe_xyz'][:],
                    # 补齐 GraphConstructor 需要的目标占位符
                    "probe_target": group['probe_target'][:] if 'probe_target' in group else np.zeros(len(group['probe_xyz']), dtype=np.float32),
                }
                return data_dict
                
    raise ValueError(f"[!] 遍历了 {len(h5_files)} 个分片，未找到体系: {system_name}")

def compute_density_and_gradient(model, gc, data_dict, device, chunk_size=30000):
    """
    辅助函数：将体系数据转换为图，并通过模型预测密度和坐标的一阶导数（梯度）。
    支持分块(chunking)计算，防止探针点过多导致 GPU 显存溢出。
    """
    probe_xyz_all = data_dict["probe_xyz"]
    total_probes = len(probe_xyz_all)
    
    all_rho = []
    all_grad = []
    
    # 按照 chunk_size 分块处理探针点
    for start_idx in range(0, total_probes, chunk_size):
        end_idx = min(start_idx + chunk_size, total_probes)
        
        # 截取当前分块的探针点
        chunk_dict = data_dict.copy()
        chunk_dict["probe_xyz"] = probe_xyz_all[start_idx:end_idx]
        chunk_dict["probe_target"] = np.zeros(end_idx - start_idx, dtype=np.float32)
        
        # 1. 构图
        graph_dict = gc(chunk_dict)
        # 2. collate 组装成 batch (当前 B=1)
        batched_dict = collate_list_of_dicts([graph_dict])
        
        # 将 Tensor 转移到指定设备
        for k, v in batched_dict.items():
            if isinstance(v, torch.Tensor):
                batched_dict[k] = v.to(device)
                
        # 核心：允许对探针坐标求梯度
        batched_dict["probe_xyz"].requires_grad_(True)
        
        with torch.enable_grad():
            # 前向传播：模型输出为对数密度 log(rho)
            log_rho = model(batched_dict)  # [1, P_chunk]
            rho = torch.exp(log_rho).squeeze(0)  # [P_chunk]
            
            # 反向传播求梯度 d(rho) / d(probe_xyz)
            grad = torch.autograd.grad(
                outputs=rho,
                inputs=batched_dict["probe_xyz"],
                grad_outputs=torch.ones_like(rho),
                create_graph=False,
                retain_graph=False
            )[0].squeeze(0)  # [P_chunk, 3]
            
        all_rho.append(rho.detach())
        all_grad.append(grad.detach())
        
    return torch.cat(all_rho, dim=0), torch.cat(all_grad, dim=0)

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    # ====0：自动挂载到最空闲的 GPU =========
    if args.device == 'auto':
        args.device = get_best_device()
    else:
        print(f"[*] 用户手动指定设备: {args.device}")
    # ===============================================

    # ---------------------------------------------------------
    # 1. 加载模型与指定体系数据，对齐接口建图
    # ---------------------------------------------------------
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    print(f"[*] Processing system: {args.system_name}")
    
    # 实例化模型
    model = build_model(cfg, cutoff=cfg["graph"]["cutoff"]).to(args.device)
    
    # 【修改这里】更鲁棒的检查点加载逻辑
    checkpoint = torch.load(args.model_path, map_location=args.device)
    
    # 1. 提取真实的权重字典
    raw_state_dict = checkpoint["model"]
    # 2. 清理 DDP 训练留下的 'module.' 前缀（如果有的话）
    from collections import OrderedDict
    clean_state_dict = OrderedDict()
    for k, v in raw_state_dict.items():
        name = k.replace("module.", "") if k.startswith("module.") else k
        clean_state_dict[name] = v
        
    # 3. 加载清理后的权重
    model.load_state_dict(clean_state_dict)
    model.eval()

    # 初始化 GraphConstructor，基于 cutoff 动态连边
    gc = GraphConstructor(cutoff=cfg["graph"]["cutoff"])
    
    # 加载数据（返回 numpy 字典供 GC 使用）
    data_dict = load_system_from_hdf5(args.data_dir, args.system_name)
    
    # 提取原子信息用于最后导出 PDB（只用于可视化写入，不参与模型前向推理）
    atom_coords = torch.tensor(data_dict["qm_positions"], device=args.device)
    atom_types = torch.tensor(data_dict["qm_numbers"], device=args.device)

    # ---------------------------------------------------------
    # 2. 获取原始采样点的 电子密度(rho) 和 梯度(grad)
    # ---------------------------------------------------------
    print("[*] 正在通过模型预测初始探针点的密度与一阶梯度...")
    rho_center, grad_center = compute_density_and_gradient(
        model=model, gc=gc, data_dict=data_dict, device=args.device
    )
    probe_points = torch.tensor(data_dict["probe_xyz"], device=args.device)
    
    # 计算 RDG = |grad| / (2 * (3pi^2)^(1/3) * rho^(4/3))
    grad_norm = torch.norm(grad_center, dim=1)
    rdg = grad_norm / (C_RDG * torch.pow(rho_center + 1e-8, 4/3))
    
    # 立即过滤！大大减少后续计算海森矩阵的算力消耗
    mask = rdg < args.rdg_threshold
    valid_points = probe_points[mask]
    valid_rho = rho_center[mask]
    print(f"[*] Total points: {len(probe_points)} | Retained NCI points (RDG < {args.rdg_threshold}): {len(valid_points)}")
    
    if len(valid_points) == 0:
        print("[!] No points found within the RDG threshold. Exiting.")
        return

    # ---------------------------------------------------------
    # 3. 对过滤后的点，构建 Micro-stencil 并推断局部梯度以求 Hessian
    # ---------------------------------------------------------
    print("[*] 正在计算过滤后探针的 Micro-stencil 的偏导数矩阵(Hessian)...")
    stencil_points = get_micro_stencil_points(valid_points, args.h)
    flat_stencil = stencil_points.view(-1, 3) # [6 * N_valid, 3]
    
    # 为了防止新生成的六倍数量点云爆显存，重构一个针对 Stencil 探针的字典传入计算函数
    stencil_data_dict = data_dict.copy()
    stencil_data_dict["probe_xyz"] = flat_stencil.cpu().numpy()
    
    # 调用复用的前向传播封装函数，只取梯度结果（丢弃密度结果）
    _, flat_grads = compute_density_and_gradient(
        model=model, gc=gc, data_dict=stencil_data_dict, device=args.device, chunk_size=30000
    )
    
    # 变回 [N_valid, 6, 3] 形状
    stencil_grads = flat_grads.view(len(valid_points), 6, 3)
    
    # 计算偏导数 H_ij = d(g_i) / d(x_j)
    # 索引分布: 0(x+), 1(x-), 2(y+), 3(y-), 4(z+), 5(z-)
    g_x_plus, g_x_minus = stencil_grads[:, 0, :], stencil_grads[:, 1, :]
    g_y_plus, g_y_minus = stencil_grads[:, 2, :], stencil_grads[:, 3, :]
    g_z_plus, g_z_minus = stencil_grads[:, 4, :], stencil_grads[:, 5, :]
    
    H_x = (g_x_plus - g_x_minus) / (2 * args.h) # [N_valid, 3] 包含 Hxx, Hxy, Hxz
    H_y = (g_y_plus - g_y_minus) / (2 * args.h) # [N_valid, 3] 包含 Hyx, Hyy, Hyz
    H_z = (g_z_plus - g_z_minus) / (2 * args.h) # [N_valid, 3] 包含 Hzx, Hzy, Hzz
    
    # 拼接成 Hessian 矩阵 [N_valid, 3, 3]
    H = torch.stack([H_x, H_y, H_z], dim=1)
    
    # 强制对称化（消除有限差分可能带来的微小数值不对称）
    H = 0.5 * (H + H.transpose(1, 2))
    
    # 求解特征值并提取 lambda_2 (索引为 1)
    eigvals = torch.linalg.eigvalsh(H) # 形状 [N_valid, 3]，自动升序排列
    lambda_2 = eigvals[:, 1]
    
    # 最终映射值：sign(lambda_2) * rho
    color_mapped_vals = torch.sign(lambda_2) * valid_rho

    # ---------------------------------------------------------
    # 4. 导出结果并生成渲染脚本
    # ---------------------------------------------------------
    mol_pdb_path = os.path.join(args.out_dir, f"{args.system_name}_real.pdb")
    nci_pdb_path = os.path.join(args.out_dir, f"{args.system_name}_nci.pdb")
    vmd_script_path = os.path.join(args.out_dir, f"render_{args.system_name}.vmd")
    
    # 将 Tensor 转回 CPU Numpy 进行文件写入
    export_real_molecule_pdb(mol_pdb_path, atom_coords.cpu().numpy(), atom_types.cpu().numpy())
    export_nci_point_cloud_pdb(nci_pdb_path, valid_points.cpu().numpy(), color_mapped_vals.cpu().numpy())
    
    # 因为在 tcl 脚本中最好使用相对或绝对路径，这里处理一下文件路径传入
    generate_vmd_script(vmd_script_path, f"{args.system_name}_real.pdb", f"{args.system_name}_nci.pdb")
    
    print(f"\n[Success] All done! To visualize, simply run:")
    print(f"cd {args.out_dir} && vmd -e render_{args.system_name}.vmd")

if __name__ == "__main__":
    main()