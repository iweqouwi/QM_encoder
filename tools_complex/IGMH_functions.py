"""
IGMH_functions.py
=================
IGMH (Independent Gradient Model based on Hirshfeld partition) 可视化
所需的核心物理算子与工具函数集合。

包含:
  1. STO 自由原子密度/梯度计算 (promolecular field)
  2. IGMH delta_g_inter 计算 (Hirshfeld 分片)
  3. sign(lambda2)*rho 计算 (Hessian 特征值)
  4. 三维网格构建、预筛选、cube 文件输出
  5. 几何采样算子
"""

import numpy as np
import h5py

# ============================================================
# 物理常量
# ============================================================
BOHR_TO_ANGS = 0.529177210903
ANGS_TO_BOHR = 1.0 / BOHR_TO_ANGS

# Bondi van der Waals 半径 (Bohr)
# ref: A. Bondi, J. Phys. Chem. 68, 441 (1964)
_VDW_RADII_ANGS = {
    1: 1.20,   2: 1.40,   3: 1.82,   4: 1.53,   5: 1.92,
    6: 1.70,   7: 1.55,   8: 1.52,   9: 1.47,  10: 1.54,
    11: 2.27,  12: 1.73,  13: 1.84,  14: 2.10,  15: 1.80,
    16: 1.80,  17: 1.75,  18: 1.88,  19: 2.75,  20: 2.31,
    26: 2.04,  29: 1.40,  30: 1.39,  33: 1.85,  34: 1.90,
    35: 1.85,  36: 2.02,  53: 1.98,
}
VDW_RADII_BOHR = {z: r * ANGS_TO_BOHR for z, r in _VDW_RADII_ANGS.items()}
_DEFAULT_VDW_BOHR = 2.0 * ANGS_TO_BOHR


def get_vdw_radius_bohr(Z):
    """获取元素 Z 的 van der Waals 半径 (Bohr)"""
    return VDW_RADII_BOHR.get(Z, _DEFAULT_VDW_BOHR)

# ============================================================
# 1. 核心物理算子 (完全重写，保持接口一致)
# ============================================================
def load_sto_table(sto_path):
    """加载 STO 基组参数表"""
    sto_table = {}
    with h5py.File(sto_path, 'r', libver='latest') as f:
        for z_str in f.keys():
            clean_z_str = z_str.replace('element_', '') if z_str.startswith('element_') else z_str
            try: 
                z = int(clean_z_str)
            except ValueError: 
                continue
            grp = f[z_str]
            sto_table[z] = {
                'coefficients': grp['coefficients'][:],
                'exponents': grp['exponents'][:],
                'cutoff_bohr': grp.attrs['cutoff_bohr']
            }
    return sto_table

def eval_free_atom_density_gradient(atom_pos_bohr, atom_Z, grid_points_bohr, sto_table):
    """计算单个自由原子在空间网格上的密度与梯度"""
    N = grid_points_bohr.shape[0]
    rho_free = np.zeros(N, dtype=np.float64)
    grad_free = np.zeros((N, 3), dtype=np.float64)

    if atom_Z not in sto_table: return rho_free, grad_free

    sto = sto_table[atom_Z]
    coeffs = sto['coefficients']   
    exps = sto['exponents']        
    cutoff_sq = sto['cutoff_bohr'] ** 2

    dr = grid_points_bohr - atom_pos_bohr[None, :] 
    r2 = np.sum(dr ** 2, axis=1)
    mask = r2 < cutoff_sq
    if not np.any(mask): return rho_free, grad_free

    dr_m = dr[mask]
    r_m = np.sqrt(r2[mask])
    exp_terms = np.exp(-exps[:, None] * r_m[None, :])
    weighted_terms = coeffs[:, None] * exp_terms
    rho_m = np.sum(weighted_terms, axis=0)

    safe_r = np.where(r_m > 1e-30, r_m, 1.0)
    r_nonzero = r_m > 1e-30
    grad_radial = np.sum(coeffs[:, None] * exps[:, None] * exp_terms / safe_r[None, :], axis=0)
    grad_radial = np.where(r_nonzero, grad_radial, 0.0)
    grad_m = -grad_radial[:, None] * dr_m

    rho_free[mask] = rho_m
    grad_free[mask] = grad_m
    return rho_free, grad_free

def compute_pro_density(atom_coords_bohr, atom_Z_list, grid_points_bohr, sto_table):
    """(The Great Filter 专用) 极速计算 promolecular 密度"""
    N = grid_points_bohr.shape[0]
    rho_pro = np.zeros(N, dtype=np.float64)
    for a in range(len(atom_Z_list)):
        rho_a, _ = eval_free_atom_density_gradient(atom_coords_bohr[a], int(atom_Z_list[a]), grid_points_bohr, sto_table)
        rho_pro += rho_a
    return rho_pro

def compute_igmh_dg_inter(rho_real, grad_real, atom_coords_bohr, atom_Z_list, ligand_indices, pocket_indices, grid_points_bohr, sto_table):
    """计算 IGMH δg_inter 物理指标"""
    N = grid_points_bohr.shape[0]
    M = len(atom_Z_list)
    rho_pro = np.zeros(N, dtype=np.float64)
    grad_pro = np.zeros((N, 3), dtype=np.float64)

    for a in range(M):
        rho_a, grad_a = eval_free_atom_density_gradient(atom_coords_bohr[a], int(atom_Z_list[a]), grid_points_bohr, sto_table)
        rho_pro += rho_a
        grad_pro += grad_a

    fragments = [ligand_indices, pocket_indices]
    grad_inter = np.zeros((N, 3), dtype=np.float64)
    igm_norm_inter = np.zeros(N, dtype=np.float64)
    
    safe_rho_pro = np.where(rho_pro > 1e-30, rho_pro, 1.0)
    pro_is_zero = rho_pro <= 1e-30
    rho_ratio = np.where(pro_is_zero, 0.0, rho_real / safe_rho_pro)

    for frag_idx, frag_atoms in enumerate(fragments):
        grad_frag = np.zeros((N, 3), dtype=np.float64)
        for a_local_idx in frag_atoms:
            atom_pos = atom_coords_bohr[a_local_idx]
            atom_z = int(atom_Z_list[a_local_idx])
            rho_free_a, grad_free_a = eval_free_atom_density_gradient(atom_pos, atom_z, grid_points_bohr, sto_table)
            w_a = np.where(pro_is_zero, 0.0, rho_free_a / safe_rho_pro)
            t1 = w_a[:, None] * grad_real
            t2 = rho_ratio[:, None] * grad_free_a
            rho_free_a_ratio = np.where(pro_is_zero, 0.0, rho_real * rho_free_a / (safe_rho_pro ** 2))
            t3_pos = rho_free_a_ratio[:, None] * grad_pro
            grad_frag += t1 - t2 + t3_pos
            
        grad_frag_norm = np.sqrt(np.sum(grad_frag ** 2, axis=1))
        grad_inter += grad_frag
        igm_norm_inter += grad_frag_norm

    grad_inter_norm = np.sqrt(np.sum(grad_inter ** 2, axis=1))
    dg_inter = np.maximum(igm_norm_inter - grad_inter_norm, 0.0)
    return dg_inter


def compute_sign_lambda2_rho(rho, hxx, hxy, hxz, hyy, hyz, hzz):
    """通过海森矩阵特征值分解计算 sign(λ2)*ρ"""
    N = len(rho)
    hess_matrices = np.zeros((N, 3, 3), dtype=np.float64)
    hess_matrices[:, 0, 0] = hxx
    hess_matrices[:, 0, 1] = hxy
    hess_matrices[:, 0, 2] = hxz
    hess_matrices[:, 1, 0] = hxy
    hess_matrices[:, 1, 1] = hyy
    hess_matrices[:, 1, 2] = hyz
    hess_matrices[:, 2, 0] = hxz
    hess_matrices[:, 2, 1] = hyz
    hess_matrices[:, 2, 2] = hzz

    eigvals = np.linalg.eigvalsh(hess_matrices)
    lambda2 = eigvals[:, 1]
    sl2r = np.where(lambda2 == 0.0, rho, rho * np.sign(lambda2))
    return sl2r


# ============================================================
# 2. 几何采样算子
# ============================================================
def generate_gaussian_samples(anchors_angs, k=20, sigma=0.10):
    """策略二：各向同性高斯球体抖动法"""
    if len(anchors_angs) == 0:
        return np.array([])
    new_coords = []
    for pos in anchors_angs:
        noise = np.random.normal(0, sigma, (k, 3))
        for pt in (pos + noise):
            new_coords.append(pt)
    return np.array(new_coords)


# ============================================================
# 3. 三维网格构建 (对应 Fortran visweak.f90 setgrid)
# ============================================================
def setup_grid(atom_coords_bohr, grid_spacing=0.15, aug3d=2.0):
    """
    在 QM 原子的包围盒基础上向各方向扩展 aug3d, 构建正交均匀三维网格。

    Parameters
    ----------
    atom_coords_bohr : ndarray (N, 3) -- 原子坐标 (Bohr)
    grid_spacing     : float -- 网格间距 (Bohr)
    aug3d            : float -- 包围盒扩展距离 (Bohr)

    Returns
    -------
    grid_info : dict  含 origin, gridv1/2/3, nx/ny/nz, n_total, grid_spacing
    """
    coord_min = atom_coords_bohr.min(axis=0)
    coord_max = atom_coords_bohr.max(axis=0)
    origin = coord_min - aug3d
    box_max = coord_max + aug3d
    box_size = box_max - origin
    nx = int(np.ceil(box_size[0] / grid_spacing)) + 1
    ny = int(np.ceil(box_size[1] / grid_spacing)) + 1
    nz = int(np.ceil(box_size[2] / grid_spacing)) + 1

    gridv1 = np.array([grid_spacing, 0.0, 0.0])
    gridv2 = np.array([0.0, grid_spacing, 0.0])
    gridv3 = np.array([0.0, 0.0, grid_spacing])
    n_total = nx * ny * nz

    print(f"[Grid] origin = ({origin[0]:.4f}, {origin[1]:.4f}, {origin[2]:.4f}) Bohr")
    print(f"[Grid] size = {nx} x {ny} x {nz} = {n_total} points")
    print(f"[Grid] spacing = {grid_spacing:.4f} Bohr ({grid_spacing * BOHR_TO_ANGS:.4f} A)")

    return {
        'origin': origin,
        'gridv1': gridv1, 'gridv2': gridv2, 'gridv3': gridv3,
        'nx': nx, 'ny': ny, 'nz': nz,
        'n_total': n_total,
        'grid_spacing': grid_spacing,
    }


def generate_grid_points(grid_info):
    """
    展开 grid_info 为所有网格点的笛卡尔坐标。
    遍历顺序: x(慢) - y(中) - z(快), 与 cube 文件格式一致。

    Returns: ndarray (N_total, 3) Bohr
    """
    origin = grid_info['origin']
    nx, ny, nz = grid_info['nx'], grid_info['ny'], grid_info['nz']
    dx = grid_info['grid_spacing']

    ix = np.arange(nx)
    iy = np.arange(ny)
    iz = np.arange(nz)
    gx, gy, gz = np.meshgrid(ix, iy, iz, indexing='ij')

    points_bohr = np.column_stack([
        (origin[0] + gx * dx).ravel(),
        (origin[1] + gy * dx).ravel(),
        (origin[2] + gz * dx).ravel(),
    ])
    return points_bohr


# ============================================================
# 4. dogrid 网格预筛选 (对应 Fortran visweak.f90 498-527 行)
# ============================================================
def prescreen_grid(grid_points_bohr, atom_coords_bohr, atom_Z_list,
                   ligand_indices, pocket_indices, igm_vdwscl=1.5,
                   grid_info=None):
    """
    仅保留同时位于两个片段 vdW 接触区交集内的格点。

    Parameters
    ----------
    grid_points_bohr : ndarray (N_total, 3)
    atom_coords_bohr : ndarray (M, 3)
    atom_Z_list      : ndarray (M,)
    ligand_indices   : list[int]
    pocket_indices   : list[int]
    igm_vdwscl       : float (默认 1.5)
    grid_info        : dict (来自 setup_grid)

    Returns
    -------
    active_mask : ndarray (N_total,) bool
    """
    N = grid_points_bohr.shape[0]
    nx, ny, nz = grid_info['nx'], grid_info['ny'], grid_info['nz']
    origin = grid_info['origin']
    dx = grid_info['grid_spacing']

    fragments = [ligand_indices, pocket_indices]
    frag_names = ["Ligand", "Pocket"]
    near_3d = []

    for frag_atoms, frag_name in zip(fragments, frag_names):
        near = np.zeros((nx, ny, nz), dtype=bool)
        for a_idx in frag_atoms:
            cutoff = igm_vdwscl * get_vdw_radius_bohr(int(atom_Z_list[a_idx]))
            cutoff_sq = cutoff * cutoff
            atom_pos = atom_coords_bohr[a_idx]

            ix_lo = max(0,      int(np.floor((atom_pos[0] - cutoff - origin[0]) / dx)))
            ix_hi = min(nx - 1, int(np.ceil( (atom_pos[0] + cutoff - origin[0]) / dx)))
            iy_lo = max(0,      int(np.floor((atom_pos[1] - cutoff - origin[1]) / dx)))
            iy_hi = min(ny - 1, int(np.ceil( (atom_pos[1] + cutoff - origin[1]) / dx)))
            iz_lo = max(0,      int(np.floor((atom_pos[2] - cutoff - origin[2]) / dx)))
            iz_hi = min(nz - 1, int(np.ceil( (atom_pos[2] + cutoff - origin[2]) / dx)))

            if ix_lo > ix_hi or iy_lo > iy_hi or iz_lo > iz_hi:
                continue

            sub_ix = np.arange(ix_lo, ix_hi + 1)
            sub_iy = np.arange(iy_lo, iy_hi + 1)
            sub_iz = np.arange(iz_lo, iz_hi + 1)
            gx, gy, gz = np.meshgrid(sub_ix, sub_iy, sub_iz, indexing='ij')

            drx = origin[0] + gx * dx - atom_pos[0]
            dry = origin[1] + gy * dx - atom_pos[1]
            drz = origin[2] + gz * dx - atom_pos[2]
            r2 = drx * drx + dry * dry + drz * drz
            within = r2 < cutoff_sq
            near[ix_lo:ix_hi+1, iy_lo:iy_hi+1, iz_lo:iz_hi+1] |= within

        near_3d.append(near)
        print(f"  {frag_name} ({len(frag_atoms)} atoms) marked")

    active_3d = near_3d[0] & near_3d[1]
    active_mask = active_3d.ravel()
    n_active = active_mask.sum()
    print(f"[Prescreen] vdwscl={igm_vdwscl:.2f}, active={n_active}/{N} ({n_active/N*100:.1f}%)")
    return active_mask


# ============================================================
# 5. Gaussian Cube 文件输出
# ============================================================
def write_cube_file(filepath, comment1, comment2, atom_coords_bohr, atom_Z,
                    grid_info, data_3d):
    """
    将三维标量场写入 Gaussian cube 格式。

    Parameters
    ----------
    filepath   : str
    comment1/2 : str
    atom_coords_bohr : ndarray (M, 3)
    atom_Z     : ndarray (M,)
    grid_info  : dict (来自 setup_grid)
    data_3d    : ndarray (nx*ny*nz,) 展平标量场
    """
    nx, ny, nz = grid_info['nx'], grid_info['ny'], grid_info['nz']
    origin = grid_info['origin']
    gv1, gv2, gv3 = grid_info['gridv1'], grid_info['gridv2'], grid_info['gridv3']
    n_atoms = len(atom_Z)

    with open(filepath, 'w') as f:
        f.write(f" {comment1}\n")
        f.write(f" {comment2}\n")
        f.write(f"{n_atoms:5d}{origin[0]:12.6f}{origin[1]:12.6f}{origin[2]:12.6f}\n")
        f.write(f"{nx:5d}{gv1[0]:12.6f}{gv1[1]:12.6f}{gv1[2]:12.6f}\n")
        f.write(f"{ny:5d}{gv2[0]:12.6f}{gv2[1]:12.6f}{gv2[2]:12.6f}\n")
        f.write(f"{nz:5d}{gv3[0]:12.6f}{gv3[1]:12.6f}{gv3[2]:12.6f}\n")

        for i in range(n_atoms):
            Z = int(atom_Z[i])
            x, y, z = atom_coords_bohr[i]
            f.write(f"{Z:5d}{0.0:12.6f}{x:12.6f}{y:12.6f}{z:12.6f}\n")

        for ix in range(nx):
            for iy in range(ny):
                start = (ix * ny + iy) * nz
                line_data = data_3d[start: start + nz]
                for iz_start in range(0, nz, 6):
                    chunk = line_data[iz_start: iz_start + 6]
                    line_str = "".join(f"{v:13.5E}" for v in chunk)
                    f.write(line_str + "\n")

    print(f"[Cube] written: {filepath}")


from scipy.spatial import KDTree

def extract_nci_anchors_meanshift(
    grid_points_bohr, dg_inter, sl2r, active_mask, 
    bandwidth_angs=1.5, min_dist_angs=0.8,  # 新增: 最小排斥距离
    dg_threshold=0.005, hbond_thresh=-0.02, steric_thresh=0.01
):
    """
    基于 KD-Tree 的快速加权均值漂移聚类 (带距离排斥约束)，提取 NCI 虚拟锚点。
    Parameters
    ----------
    grid_points_bohr : ndarray (N_total, 3) - 全局网格坐标(Bohr)
    dg_inter         : ndarray (N_total,) - IGMH 作用力强度
    sl2r             : ndarray (N_total,) - sign(lambda2)*rho 作用力类型
    active_mask      : ndarray (N_total,) - 预筛选掩码 (dogrid)
    bandwidth_angs   : float - 聚类带宽/分辨率 (Angstrom)
    min_dist_angs:  严格保证输出的任意两个锚点之间，距离必须大于此值 (建议 0.8 - 1.2)
    dg_threshold     : float - 忽略 dg_inter 低于此值的噪声点
    hbond_thresh     : float - sl2r 小于此值为强吸引(氢键, 蓝)
    steric_thresh    : float - sl2r 大于此值为强排斥(位阻, 红), 中间为范德华(绿)
    
    Returns
    -------
    anchors_angs   : ndarray (K, 3) - 聚类得到的锚点坐标 (Angstrom)
    anchor_colors  : list[str] - 每个锚点对应的 Plotly 颜色

    """
    BOHR_TO_ANGS = 0.529177210903
    
    valid_mask = active_mask & (dg_inter > dg_threshold)
    pts_angs = grid_points_bohr[valid_mask] * BOHR_TO_ANGS
    weights = dg_inter[valid_mask]
    rho_vals = sl2r[valid_mask]

    if len(pts_angs) == 0:
        print("[MeanShift] 警告: 没有满足条件的 NCI 活跃点。")
        return np.array([]), []

    # 按权重(相互作用强度)从大到小排序，优先确立最强烈的热点
    sort_idx = np.argsort(weights)[::-1]
    pts_sorted = pts_angs[sort_idx]
    
    tree = KDTree(pts_angs)
    visited = np.zeros(len(pts_angs), dtype=bool)
    
    anchors = []
    anchor_colors = []
    
    for i in range(len(pts_sorted)):
        original_idx = sort_idx[i]
        if visited[original_idx]:
            continue

        current_center = pts_angs[original_idx]

        # 1. 均值漂移寻找局部最高点
        for _ in range(15):
            idx = tree.query_ball_point(current_center, r=bandwidth_angs)
            if len(idx) == 0: break
            
            local_pts = pts_angs[idx]
            local_w = weights[idx]
            new_center = np.average(local_pts, axis=0, weights=local_w)
            
            shift = np.linalg.norm(new_center - current_center)
            current_center = new_center
            if shift < 1e-3: 
                break

        # ==========================================
        # 2. 核心修复：最小距离排斥检查 (NMS)
        # ==========================================
        is_too_close = False
        if len(anchors) > 0:
            # 计算当前找到的新锚点，与所有已存在锚点的距离
            dist_to_existing = np.linalg.norm(np.array(anchors) - current_center, axis=1)
            if np.min(dist_to_existing) < min_dist_angs:
                is_too_close = True # 距离太近了，抛弃这个较弱的锚点
        
        # 将该区域标记为已访问 (无论是否抛弃，这片区域都已经搜索过了)
        idx_visited = tree.query_ball_point(current_center, r=bandwidth_angs)
        visited[idx_visited] = True

        if is_too_close:
            continue # 触发排斥，跳过记录

        # 3. 记录有效锚点
        anchors.append(current_center)
        
        # 确定物理受力类型
        _, nearest_idx = tree.query(current_center)
        val = rho_vals[nearest_idx]
        if val < hbond_thresh:
            anchor_colors.append("blue")
        elif val > steric_thresh:
            anchor_colors.append("red")
        else:
            anchor_colors.append("green")

    print(f"[MeanShift] 聚类完成: 提取出 {len(anchors)} 个空间独立的虚拟锚点 (间距 >= {min_dist_angs}A)。")
    return np.array(anchors), anchor_colors