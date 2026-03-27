"""
SBDD 物理级连续采样 + 电子密度感知 + 虚拟节点(NCI)提取 统一流水线 (接口调用版)
"""
import numpy as np
import time
import torch
from sklearn.cluster import DBSCAN

# ==========================================
# 核心解耦：作为外部接口直接导入您的采样器
# ==========================================
from vdW_sampler import adaptive_sbdd_sampling  

# 导入您的 PaiNN 模型 
from src.models.painn import PaiNNIterativeEncoder
from parse_struct_file import parse_qm_pdb_source
# ==========================================
# 阶段 2: 深度学习图构建与模型推理
# ==========================================
def build_pytorch_graph(parsed_dict, probe_coords_np, cutoff=4.0, device='cuda'):
    """将 numpy 数据转换为 PaiNN 模型所需的 batch 格式图数据"""
    lig_coords = torch.tensor(parsed_dict['ligand_coords'], dtype=torch.float32, device=device)
    lig_Z = torch.tensor(parsed_dict['ligand_Z'], dtype=torch.long, device=device)
    prot_coords = torch.tensor(parsed_dict['pocket_coords'], dtype=torch.float32, device=device)
    # MM 电荷，若无则默认为 0
    prot_charges = torch.zeros(len(prot_coords), dtype=torch.float32, device=device) 
    
    # 探针坐标 (必须开启 requires_grad)
    probe_xyz = torch.tensor(probe_coords_np, dtype=torch.float32, device=device).requires_grad_(True)
    
    # 计算 atom_edges (QM-QM 边)
    dist_atom = torch.cdist(lig_coords, lig_coords)
    atom_edges = torch.nonzero((dist_atom < cutoff) & (dist_atom > 1e-5))
    
    # 计算 probe_edges (QM-Probe 边)
    dist_probe = torch.cdist(lig_coords, probe_xyz)
    probe_edges = torch.nonzero(dist_probe < cutoff) 

    input_dict = {
        "atom_xyz": lig_coords.unsqueeze(0),
        "nodes": lig_Z.unsqueeze(0),
        "num_nodes": torch.tensor([len(lig_coords)], device=device),
        "atom_edges": atom_edges.unsqueeze(0),
        "atom_edges_displacement": torch.zeros((1, len(atom_edges), 3), device=device),
        "num_atom_edges": torch.tensor([len(atom_edges)], device=device),
        
        "probe_xyz": probe_xyz.unsqueeze(0),
        "probe_edges": probe_edges.unsqueeze(0),
        "probe_edges_displacement": torch.zeros((1, len(probe_edges), 3), device=device),
        "num_probes": torch.tensor([len(probe_coords_np)], device=device),
        "num_probe_edges": torch.tensor([len(probe_edges)], device=device),
        
        "cell": torch.eye(3, device=device).unsqueeze(0),
        "mm_positions": prot_coords.unsqueeze(0),
        "mm_charges": prot_charges.unsqueeze(0),
        "num_mm_atoms": torch.tensor([len(prot_coords)], device=device),
    }
    return input_dict, probe_xyz

def extract_nci_virtual_nodes(model, input_dict, probe_xyz_tensor):
    """前向传播、求梯度并进行 RDG 过滤提取虚拟节点"""
    # 1. 前向预测
    log_rho = model(input_dict)  
    rho = torch.exp(log_rho)     
    
    # 2. 空间梯度计算 (autograd)
    grad_rho = torch.autograd.grad(
        outputs=rho, inputs=probe_xyz_tensor, 
        grad_outputs=torch.ones_like(rho), 
        create_graph=False, retain_graph=False
    )[0] 

    grad_norm = torch.norm(grad_rho, p=2, dim=-1)

    # 3. RDG 计算
    C_rdg = 0.1616
    rho_safe = torch.clamp(rho, min=1e-8)
    rdg = C_rdg * grad_norm / (rho_safe**(4/3))

    # 4. 物理掩码过滤
    rho_min, rho_max, s_thresh = 0.005, 0.05, 0.5
    mask = (rho > rho_min) & (rho < rho_max) & (rdg < s_thresh)
    valid_indices = torch.nonzero(mask[0]).squeeze(-1)
    
    if len(valid_indices) == 0:
        return rho[0].detach().cpu().numpy(), np.array([]), np.array([])
        
    valid_points = probe_xyz_tensor[0, valid_indices].detach().cpu().numpy()
    valid_rho = rho[0, valid_indices].detach().cpu().numpy()

    # 5. 空间聚类寻找接触热点质心
    clustering = DBSCAN(eps=1.0, min_samples=3).fit(valid_points)
    labels = clustering.labels_
    
    virtual_nodes, virtual_rhos = [], []
    for label in set(labels):
        if label == -1: continue
        cluster_mask = (labels == label)
        max_idx = np.argmax(valid_rho[cluster_mask])
        virtual_nodes.append(valid_points[cluster_mask][max_idx])
        virtual_rhos.append(valid_rho[cluster_mask][max_idx])

    return rho[0].detach().cpu().numpy(), np.array(virtual_nodes), np.array(virtual_rhos)

# ==========================================
# 阶段 3: 极致渲染 (带标量场着色)
# ==========================================
def visualize_density_and_nodes(protein_coords, ligand_coords, sampled_coords, sampled_rhos, virtual_nodes):
    import plotly.graph_objects as go
    fig = go.Figure()

    if len(protein_coords) > 0:
        fig.add_trace(go.Scatter3d(x=protein_coords[:,0], y=protein_coords[:,1], z=protein_coords[:,2], mode='markers', marker=dict(size=2, color='green'), name='Protein (MM)'))
    if len(ligand_coords) > 0:
        fig.add_trace(go.Scatter3d(x=ligand_coords[:,0], y=ligand_coords[:,1], z=ligand_coords[:,2], mode='markers', marker=dict(size=3, color='purple'), name='Ligand (QM)'))

    if len(sampled_coords) > 0:
        display_mask = sampled_rhos > 1e-4
        disp_c, disp_r = sampled_coords[display_mask], sampled_rhos[display_mask]
        
        if len(disp_c) > 10000:
            idx = np.random.choice(len(disp_c), 10000, replace=False)
            disp_c, disp_r = disp_c[idx], disp_r[idx]
            
        fig.add_trace(go.Scatter3d(
            x=disp_c[:,0], y=disp_c[:,1], z=disp_c[:,2],
            mode='markers',
            marker=dict(
                size=2, 
                color=np.log10(disp_r + 1e-8), 
                colorscale='Viridis', 
                opacity=0.3,
                colorbar=dict(title="Log(Density)")
            ),
            name='Electron Density Field'
        ))

    if len(virtual_nodes) > 0:
        fig.add_trace(go.Scatter3d(
            x=virtual_nodes[:,0], y=virtual_nodes[:,1], z=virtual_nodes[:,2],
            mode='markers',
            marker=dict(size=8, color='red', symbol='diamond', line=dict(color='yellow', width=2)),
            name='Virtual Nodes (NCI Hotspots)'
        ))

    fig.update_layout(title='SBDD Continuous Density Field & Virtual Nodes Extraction', scene=dict(aspectmode='data'), margin=dict(l=0, r=0, b=0, t=40))
    fig.write_html("density_virtual_nodes.html")
    print(f"✅ 3D 可视化已保存至: density_virtual_nodes.html")

# ==========================================
# 主运行入口
# ==========================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    target_archive_path = "/home/hk/project/output/5vfj_77_131_results"
    parsed_dict = parse_qm_pdb_source(target_archive_path)
    # 直接使用外部文件中支持的配置字典格式
    sampling_config = {
        'min_offset': -0.1,'max_offset': 1.8,'vdw_scale': 1.0,               
        # 界面聚焦 
        'pocket_distance_threshold': 5.0, 'interface_halo_distance': 3.5,   
        # 初始超量撒点 (为了对抗降采样的损耗，必须给足弹药)
        'ligand_points_per_atom': 300,'protein_points_per_atom': 300, 'apo_points_per_atom': 100,
        # 动态防撞 
        'clash_ratio': 0.85,           
        # 【新增】体素空间去偏
        'voxel_size': 0.3,              # 建议值: 0.2 ~ 0.5 Angstrom。0.3A 能完美平衡精度与显存开销
        'output_unit': 'Angstrom'
    }

    # 1. 物理表面采样 (调用外部接口)
    print("1. 调用外部接口开始物理级接触面采样...")
    final_point_cloud = adaptive_sbdd_sampling(parsed_dict, sampling_config) #
    
    # 2. 加载模型 
    print("2. 加载 PaiNN 量子感知编码器...")
    model = PaiNNIterativeEncoder(num_interactions=3, num_decoder_layers=3, hidden_size=128, cutoff=4.0).to(device)
    model.eval()

    # 3. 构建图数据并推理
    start_time = time.time()
    print("3. 前向推理与空间梯度计算 (RDG)...")
    print(parsed_dict.keys())
    input_dict, probe_xyz_tensor = build_pytorch_graph(parsed_dict, final_point_cloud, cutoff=4.0, device=device)
    
    # 4. 提取信息
    full_rhos, v_nodes, v_rhos = extract_nci_virtual_nodes(model, input_dict, probe_xyz_tensor)
    print(f"-> 前向传播耗时 + RDG计算耗时: {time.time() - start_time:.3f} 秒")

    print("-" * 40)
    print(f"💎 成功生成连续密度场: {len(final_point_cloud)} 个点")
    print(f"🎯 成功提取虚拟节点 (相互作用热点): {len(v_nodes)} 个")
    
    # 5. 可视化渲染
    visualize_density_and_nodes(
        parsed_dict['pocket_coords'], parsed_dict['ligand_coords'], 
        final_point_cloud, full_rhos, v_nodes
    )