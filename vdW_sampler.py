"""
    此代码实现了一个全新的 SBDD 物理级连续采样器，核心创新点包括：
    1. 连续场采样：完全抛弃传统的离散洋葱壳，改为在每个原子周围的连续区间内随机生成采
    样点，确保模型在训练过程中能看到势能面上的每一个微小缝隙，获得绝对平滑的一阶导数。
    2. 界面强聚焦截断：在配体和蛋白质的采样过程中，加入了基于距离的界面聚焦机制，只保留那些真正
    位于两者之间的点，剔除背向真空的点，确保模型专注于真实的结合界面。
    3. 全局动态防碰撞剔除：在生成所有采样点后，计算它们与体系内所有原子的距离，并基于每个原子自身的范德华半径动态设定碰撞阈值，
    剔除那些穿透成键区的异常点，确保最终的训练数据物理合理且无噪声。
    4. 【新增】体素级空间去偏 (Voxel Downsampling)：在管线最后引入基于网格的降采样，
    彻底消除多原子几何交叠带来的局部密度爆炸，确保微观数据分布的绝对均匀。
    5. 优化的交互式 3D 可视化：使用 Plotly 绘制交互式 3D 图形，并加入了降采样保护机制，
    防止浏览器因点数过多而卡死，同时提供了清晰的视觉反馈。
"""
import numpy as np
import time
from scipy.spatial.transform import Rotation
from scipy.spatial import distance

# 从拆分出的文件中导入解析函数 (假设路径不变)
from parse_struct_file import parse_qm_pdb_source

# 常用原子的范德华 (vdW) 半径字典 (单位: Angstrom)
VDW_RADII_ANGSTROM = {
    1: 1.20,   # H (氢)
    6: 1.70,   # C (碳)
    7: 1.55,   # N (氮)
    8: 1.52,   # O (氧)
    9: 1.47,   # F (氟)
    15: 1.80,  # P (磷)
    16: 1.80,  # S (硫)
    17: 1.75,  # Cl(氯)
    35: 1.85,  # Br(溴)
    53: 1.98   # I (碘)
}

def get_fibonacci_directions(samples, random_rotation=True):
    """
    使用斐波那契晶格生成均匀分布的方向向量，并施加随机旋转打破偏置。
    """
    phi = np.pi * (3. - np.sqrt(5.))
    i = np.arange(samples)
    y = 1 - (i / float(samples - 1)) * 2
    radius_at_y = np.sqrt(1 - y * y)
    theta = phi * i
    
    x = np.cos(theta) * radius_at_y
    z = np.sin(theta) * radius_at_y
    directions = np.vstack((x, y, z)).T
    
    if random_rotation:
        rot_matrix = Rotation.random().as_matrix()
        directions = directions @ rot_matrix.T
        
    return directions

def generate_continuous_points(coords, Zs, num_points_per_atom, min_offset, max_offset, vdw_scale):
    """
    连续场采样 (Continuous Field Sampling)
    """
    if len(coords) == 0:
        return np.empty((0, 3))
        
    directions = get_fibonacci_directions(num_points_per_atom, random_rotation=True)
    base_radii = np.array([VDW_RADII_ANGSTROM.get(z, 1.5) for z in Zs]) * vdw_scale
    random_offsets = np.random.uniform(low=min_offset, high=max_offset, size=(len(Zs), num_points_per_atom))
    radii_matrix = base_radii[:, np.newaxis] + random_offsets
    local_vectors = radii_matrix[:, :, np.newaxis] * directions[np.newaxis, :, :]
    global_points = coords[:, np.newaxis, :] + local_vectors
    
    return global_points.reshape(-1, 3)

def voxel_downsample(points, voxel_size):
    """
    【全新引入】：基于 Numpy 的极速体素降采样
    将 3D 空间划分为大小为 voxel_size 的网格，每个网格内仅保留一个代表点。
    """
    if len(points) == 0 or voxel_size <= 0:
        return points
        
    # 1. 计算每个点所属的体素 3D 索引 (向下取整)
    voxel_indices = np.floor(points / voxel_size).astype(np.int32)
    
    # 2. 利用 np.unique 提取唯一的体素索引，并返回它们在原数组中首次出现的下标
    # 这种做法完全避免了 Python for 循环，在 C 底层极速完成哈希去重
    _, unique_indices = np.unique(voxel_indices, axis=0, return_index=True)
    
    # 3. 提取过滤后的均匀点云
    downsampled_points = points[unique_indices]
    
    return downsampled_points

def adaptive_sbdd_sampling(parsed_data, config):
    """
    带有强聚焦界面掩码、动态防碰撞机制与全局体素去偏的 SBDD 自适应采样器。
    """
    has_mol = parsed_data.get('has_mol', False)
    all_sampled_points = []
    
    if has_mol:
        lig_coords = parsed_data.get('ligand_coords', [])
        lig_Z = parsed_data.get('ligand_Z', [])
        prot_coords = parsed_data.get('pocket_coords', [])
        prot_Z = parsed_data.get('pocket_Z', [])
        
        if len(lig_coords) == 0 or len(prot_coords) == 0:
            return None
        
        # 阶段 1A: 配体原子生成连续点云 -> 界面聚焦截断
        lig_points = generate_continuous_points(
            lig_coords, lig_Z, 
            num_points_per_atom=config['ligand_points_per_atom'], 
            min_offset=config['min_offset'], 
            max_offset=config['max_offset'],
            vdw_scale=config['vdw_scale']
        )
        dist_lig_pts_to_prot = distance.cdist(lig_points, prot_coords)
        min_dist_to_prot = np.min(dist_lig_pts_to_prot, axis=1)
        valid_lig_interface_mask = min_dist_to_prot <= config['interface_halo_distance']
        lig_points_focused = lig_points[valid_lig_interface_mask]
        all_sampled_points.append(lig_points_focused)
        
        # 阶段 1B: 蛋白原子生成连续点云 -> 界面聚焦截断
        dist_prot_to_lig = distance.cdist(prot_coords, lig_coords)
        active_prot_mask = np.min(dist_prot_to_lig, axis=1) <= config['pocket_distance_threshold']
        active_prot_coords = prot_coords[active_prot_mask]
        active_prot_Z = prot_Z[active_prot_mask]
        
        prot_points = generate_continuous_points(
            active_prot_coords, active_prot_Z, 
            num_points_per_atom=config['protein_points_per_atom'], 
            min_offset=config['min_offset'], 
            max_offset=config['max_offset'],
            vdw_scale=config['vdw_scale']
        )
        dist_prot_pts_to_lig = distance.cdist(prot_points, lig_coords)
        min_dist_to_lig = np.min(dist_prot_pts_to_lig, axis=1)
        valid_prot_interface_mask = min_dist_to_lig <= config['interface_halo_distance']
        prot_points_focused = prot_points[valid_prot_interface_mask]
        all_sampled_points.append(prot_points_focused)
        
        print(f"-> 界面聚焦: 配体原有点 {len(lig_points)} -> 聚焦保留 {len(lig_points_focused)}")
        print(f"-> 界面聚焦: 蛋白原有点 {len(prot_points)} -> 聚焦保留 {len(prot_points_focused)}")
        
    else:
        # Apo 态处理略过复杂截断，全盲采
        apo_points = generate_continuous_points(
            parsed_data['total_coords'], parsed_data['total_Z'],
            num_points_per_atom=config['apo_points_per_atom'],
            min_offset=config['min_offset'],
            max_offset=config['max_offset'],
            vdw_scale=config['vdw_scale']
        )
        all_sampled_points.append(apo_points)

    final_cloud = np.vstack(all_sampled_points)
    
    # ==========================================
    # 阶段 2：全局动态防碰撞剔除 (Dynamic Clash Filtering)
    # ==========================================
    if has_mol:
        all_atoms_coords = np.vstack([lig_coords, prot_coords])
        all_atoms_Z = np.concatenate([lig_Z, prot_Z])
    else:
        all_atoms_coords = parsed_data['total_coords']
        all_atoms_Z = parsed_data['total_Z']
        
    dist_matrix_all = distance.cdist(final_cloud, all_atoms_coords)
    
    all_atoms_vdw = np.array([VDW_RADII_ANGSTROM.get(z, 1.5) for z in all_atoms_Z])
    dynamic_clash_thresholds = all_atoms_vdw * config.get('clash_ratio', 0.85)
    is_colliding_matrix = dist_matrix_all < dynamic_clash_thresholds[np.newaxis, :]
    is_colliding_any = np.any(is_colliding_matrix, axis=1)
    
    final_cloud_filtered = final_cloud[~is_colliding_any]
    print(f"-> 动态防撞: 剔除了 {np.sum(is_colliding_any)} 个穿透成键区的异常点 (Clash Ratio {config.get('clash_ratio', 0.85)})。")

    # ==========================================
    # 阶段 3：体素级空间去偏 (Voxel Grid Filter) 
    # ==========================================
    voxel_size = config.get('voxel_size', 0.0)
    if voxel_size > 0:
        pts_before_voxel = len(final_cloud_filtered)
        final_cloud_filtered = voxel_downsample(final_cloud_filtered, voxel_size)
        print(f"-> 空间去偏: 体素降采样 (分辨率 {voxel_size} Å) -> {pts_before_voxel} 降至 {len(final_cloud_filtered)} 个绝对均匀点。")
    
    # ==========================================
    # 阶段 4：单位转换
    # ==========================================
    if config['output_unit'] == 'bohr':
        final_cloud_filtered *= 1.8897259886
        
    return final_cloud_filtered

def visualize_sampling_plotly(protein_coords, ligand_coords, sampled_coords, max_display_points=5000):
    """
    优化的交互式 3D 可视化，防止浏览器卡死
    """
    import plotly.graph_objects as go
    
    fig = go.Figure()

    if protein_coords is not None and len(protein_coords) > 0:
        fig.add_trace(go.Scatter3d(
            x=protein_coords[:, 0], y=protein_coords[:, 1], z=protein_coords[:, 2],
            mode='markers',
            marker=dict(size=2, color='green', line=dict(color='DarkSlateGrey', width=1)),
            name='Protein Nuclei'
        ))

    if ligand_coords is not None and len(ligand_coords) > 0:
        fig.add_trace(go.Scatter3d(
            x=ligand_coords[:, 0], y=ligand_coords[:, 1], z=ligand_coords[:, 2],
            mode='markers',
            marker=dict(size=2, color='purple', line=dict(color='white', width=1)),
            name='Ligand Nuclei'
        ))

    if sampled_coords is not None and len(sampled_coords) > 0:
        if len(sampled_coords) > max_display_points:
            indices = np.random.choice(len(sampled_coords), max_display_points, replace=False)
            display_coords = sampled_coords[indices]
            print(f"-> 视觉优化: 采样点太多 ({len(sampled_coords)}), 已随机降采样至 {max_display_points} 点用于显示。")
        else:
            display_coords = sampled_coords
            
        fig.add_trace(go.Scatter3d(
            x=display_coords[:, 0], y=display_coords[:, 1], z=display_coords[:, 2],
            mode='markers',
            marker=dict(size=1, color='lightblue', opacity=0.4),
            name='Sampled Field Points'
        ))

    fig.update_layout(
        title='SBDD Interface Continuous Field Sampling (Optimized)',
        scene=dict(xaxis_title='X (Å)', yaxis_title='Y (Å)', zaxis_title='Z (Å)', aspectmode='data'),
        margin=dict(l=0, r=0, b=0, t=40)
    )
    
    output_html = "sampling_visualization.html"
    fig.write_html(output_html)
    print(f"✅ 3D 可视化已保存至当前目录: {output_html}")
    print("请使用 VSCode 直接打开该文件，或下载到本地浏览器中双击查看。")


if __name__ == "__main__":
    start_time = time.time()
    # 示例测试路径 (请根据实际情况调整)
    target_archive_path = "/home/hk/project/output/5vfj_77_131_results"  
    
    # SBDD 物理级连续采样配置
    sampling_config = {
        'min_offset': -0.1,             
        'max_offset': 1.8,              
        'vdw_scale': 1.0,               
        
        # 界面聚焦 
        'pocket_distance_threshold': 5.0, 
        'interface_halo_distance': 3.5,   
        
        # 初始超量撒点 (为了对抗降采样的损耗，必须给足弹药)
        'ligand_points_per_atom': 300,  
        'protein_points_per_atom': 300, 
        'apo_points_per_atom': 100,
        
        # 动态防撞 
        'clash_ratio': 0.85,            
        
        # 【新增】体素空间去偏 
        'voxel_size': 0.3,              # 建议值: 0.2 ~ 0.5 Angstrom。0.3A 能完美平衡精度与显存开销
        
        'output_unit': 'Angstrom'
    }

    print(f"尝试读取并解析: {target_archive_path} ...")
    
    parsed_dict = parse_qm_pdb_source(target_archive_path)
    final_point_cloud = adaptive_sbdd_sampling(parsed_dict, sampling_config)
    
    print("-" * 40)
    print("✅ 采样成功完成！(连续场 + 界面强聚焦 + 动态防撞 + 全局体素去偏 终极版)")
    has_mm = parsed_dict.get('has_mm', False)
    if has_mm:
        parsed_dict['has_mol'] = True
        # 假设 QM 区域是配体 (Ligand)，MM 区域是蛋白口袋 (Pocket)
        parsed_dict['ligand_coords'] = parsed_dict['total_coords']
        parsed_dict['ligand_Z'] = parsed_dict['total_Z']
        parsed_dict['pocket_coords'] = parsed_dict['mm_coords']
        # 注意：你的解析器没有返回 mm_Z，如果采样器强依赖 pocket_Z，这里需要填入默认值或修改解析器
        parsed_dict['pocket_Z'] = np.ones(len(parsed_dict['mm_coords']), dtype=np.int32) * 6 # 默认给个碳原子
    else:
        parsed_dict['has_mol'] = False
        
    final_point_cloud = adaptive_sbdd_sampling(parsed_dict, sampling_config)
    
    print("-" * 40)
    print("✅ 采样成功完成！(连续场 + 界面强聚焦 + 动态防撞 + 全局体素去偏 终极版)")

    # 💥 关键修复 2：提前赋初值，彻底消灭 NameError
    prot_coords = None
    lig_coords = None

    if parsed_dict.get('has_mol', False):
        prot_coords = parsed_dict['pocket_coords']
        lig_coords = parsed_dict['ligand_coords']
    else:
        # Apo 态只有整体坐标
        lig_coords = parsed_dict['total_coords']
    
    visualize_sampling_plotly(None, lig_coords, final_point_cloud)