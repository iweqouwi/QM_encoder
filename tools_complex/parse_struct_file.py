# # parse_struct_file.py
# import os
# import re
# import tarfile
# import numpy as np

# # 简单的元素符号到原子序数的映射
# ELEMENT_TO_Z = {
#     'H': 1, 'C': 6, 'N': 7, 'O': 8, 'F': 9, 
#     'P': 15, 'S': 16, 'CL': 17, 'BR': 35, 'I': 53
# }

# def _read_from_folder(folder_path, file_suffix, exclude_suffix=None):
#     """从本地文件夹寻找并读取指定后缀的文件内容"""
#     for filename in os.listdir(folder_path):
#         filepath = os.path.join(folder_path, filename)
#         if os.path.isfile(filepath) and filename.endswith(file_suffix):
#             if exclude_suffix and filename.endswith(exclude_suffix):
#                 continue
#             with open(filepath, 'r', encoding='utf-8') as f:
#                 return f.read()
#     return None

# def _read_from_tar(tar_path, file_suffix, exclude_suffix=None):
#     """从 tar.gz 压缩包中寻找并读取指定后缀的文件内容"""
#     with tarfile.open(tar_path, 'r:gz') as tar:
#         for member in tar.getmembers():
#             if member.isfile() and member.name.endswith(file_suffix):
#                 if exclude_suffix and member.name.endswith(exclude_suffix):
#                     continue
#                 return tar.extractfile(member).read().decode('utf-8')
#     return None

# def _parse_inp(inp_text):
#     """解析 ORCA .inp 文件文本，提取 QMAtoms 索引、净电荷和自旋多重度"""
#     qm_indices = []
#     charge, spin = 0, 1
#     if not inp_text:
#         return qm_indices, charge, spin
        
#     match_qm = re.search(r'QMAtoms\s*\{([^}]+)\}', inp_text)
#     if match_qm: 
#         qm_indices = [int(x) for x in match_qm.group(1).split()]

#     lines = inp_text.strip().split('\n')
#     for line in lines:
#         line = line.strip()
#         if line.startswith('*') and 'xyz' in line.lower():
#             parts = line.split()
#             if len(parts) >= 4:
#                 try:
#                     charge = int(parts[2])
#                     spin = int(parts[3])
#                     break
#                 except ValueError:
#                     continue
#     return qm_indices, charge, spin

# def _parse_prms_for_charges(prms_text):
#     """解析 .prms 文件以提取体系中所有原子的偏电荷"""
#     charges = {}
#     if not prms_text: return charges
#     in_atoms_section = False
#     for line in prms_text.split('\n'):
#         line = line.strip()
#         if not line: continue
#         if line.startswith('$atoms'):
#             in_atoms_section = True
#             continue
#         elif line.startswith('$') and in_atoms_section:
#             break
#         if in_atoms_section:
#             parts = line.split()
#             if len(parts) >= 3 and parts[0].isdigit() and not parts[1].isdigit():
#                 try:
#                     atom_idx = int(parts[0]) - 1
#                     charges[atom_idx] = float(parts[2])
#                 except ValueError:
#                     continue
#     return charges

# def _parse_prms_for_bonds(prms_text, qm_set):
#     """
#     【新增】解析 .prms 文件的 $bonds 部分提取 QM 区域内的化学键拓扑。
#     将 1-based 序号自动换算为 0-based，并筛出属于 QM 区域的键。
#     """
#     qm_bonds_abs = []
#     if not prms_text: return qm_bonds_abs
    
#     in_bonds_section = False
#     for line in prms_text.split('\n'):
#         line = line.strip()
#         if not line: continue
#         if line.startswith('$bonds'):
#             in_bonds_section = True
#             continue
#         elif line.startswith('$') and in_bonds_section:
#             break
            
#         if in_bonds_section:
#             parts = line.split()
#             # 确保至少有两列（原子序号）
#             if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
#                 # .prms 文件原子序号从 1 开始，进行 -1 换算，对齐 .inp 的 0-based
#                 idx1 = int(parts[0]) - 1
#                 idx2 = int(parts[1]) - 1
                
#                 # 只有当化学键两端的原子都在 QM 区域中，才提取该共价键
#                 if idx1 in qm_set and idx2 in qm_set:
#                     qm_bonds_abs.append((idx1, idx2))
                    
#     return qm_bonds_abs

# def _parse_xyz_coords(xyz_text):
#     """【新增】解析全体系 .xyz 文件，优先用于提供绝对无偏的空间坐标"""
#     coords, Z_list = [], []
#     if not xyz_text: return None
    
#     lines = xyz_text.strip().split('\n')
#     if len(lines) < 2: return None
    
#     for line in lines[2:]:
#         parts = line.strip().split()
#         if len(parts) >= 4:
#             element = parts[0].upper()
#             element = ''.join([c for c in element if c.isalpha()])
#             Z = ELEMENT_TO_Z.get(element, 6)
#             try:
#                 coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
#                 Z_list.append(Z)
#             except ValueError:
#                 continue
                
#     return {
#         'full_coords': np.array(coords, dtype=np.float32),
#         'full_Z': np.array(Z_list, dtype=np.int32)
#     }

# def _parse_pdb_coords(pdb_text):
#     """解析 PDB 文本，提取全体系的所有原子坐标和原子序数（用作降级备选方案）"""
#     total_coords, total_Z = [], []
#     if not pdb_text: return None

#     lines = pdb_text.strip().split('\n')
#     for line in lines:
#         if line.startswith('ATOM') or line.startswith('HETATM'):
#             element = line[76:78].strip().upper()
#             if not element:
#                 element = line[12:14].strip().upper()
#                 element = ''.join([c for c in element if c.isalpha()])
            
#             Z = ELEMENT_TO_Z.get(element, 6)
#             try:
#                 coord = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
#                 total_coords.append(coord)
#                 total_Z.append(Z)
#             except ValueError:
#                 continue

#     return {
#         'full_coords': np.array(total_coords, dtype=np.float32) if total_coords else np.empty((0, 3), dtype=np.float32),
#         'full_Z': np.array(total_Z, dtype=np.int32)
#     }

# def _parse_qm_pdb_direct(qm_pdb_text):
#     """解析 _QM.pdb 文件，一气呵成提取总 QM 区域、Ligand 和 Pocket"""
#     qm_coords, qm_Z = [], []
#     lig_coords, lig_Z = [], []
#     poc_coords, poc_Z = [], []
    
#     if not qm_pdb_text: return None
        
#     for line in qm_pdb_text.strip().split('\n'):
#         if line.startswith('ATOM') or line.startswith('HETATM'):
#             res_name = line[17:20].strip().upper()
#             element = line[76:78].strip().upper()
#             if not element:
#                 element = line[12:14].strip().upper()
#                 element = ''.join([c for c in element if c.isalpha()])
            
#             Z = ELEMENT_TO_Z.get(element, 6)
#             try:
#                 coord = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
#                 qm_coords.append(coord)
#                 qm_Z.append(Z)
                
#                 if res_name == 'MOL':
#                     lig_coords.append(coord)
#                     lig_Z.append(Z)
#                 else:
#                     poc_coords.append(coord)
#                     poc_Z.append(Z)
#             except ValueError:
#                 continue
                
#     return {
#         'qm_coords': np.array(qm_coords, dtype=np.float32) if qm_coords else np.empty((0, 3), dtype=np.float32),
#         'qm_Z': np.array(qm_Z, dtype=np.int32),
#         'lig_coords': np.array(lig_coords, dtype=np.float32) if lig_coords else np.empty((0, 3), dtype=np.float32),
#         'lig_Z': np.array(lig_Z, dtype=np.int32),
#         'poc_coords': np.array(poc_coords, dtype=np.float32) if poc_coords else np.empty((0, 3), dtype=np.float32),
#         'poc_Z': np.array(poc_Z, dtype=np.int32)
#     }

# def parse_qm_pdb_source(source_path, pdb_suffix='.pdb', inp_suffix='.inp', prms_suffix='ORCAFF.prms', qm_pdb_suffix='_QM.pdb', xyz_suffix='.xyz'):
#     """对外暴露的主接口"""
#     qm_pdb_text = None
#     xyz_text = None
    
#     # 1. 读取所需文件
#     if os.path.isdir(source_path):
#         full_pdb_text = _read_from_folder(source_path, pdb_suffix, exclude_suffix=qm_pdb_suffix)
#         inp_text = _read_from_folder(source_path, inp_suffix)
#         prms_text = _read_from_folder(source_path, prms_suffix)
#         qm_pdb_text = _read_from_folder(source_path, qm_pdb_suffix)
#         xyz_text = _read_from_folder(source_path, xyz_suffix)
#     elif source_path.endswith('.tar.gz') or source_path.endswith('.tgz'):
#         full_pdb_text = _read_from_tar(source_path, pdb_suffix, exclude_suffix=qm_pdb_suffix)
#         inp_text = _read_from_tar(source_path, inp_suffix)
#         prms_text = _read_from_tar(source_path, prms_suffix)
#         qm_pdb_text = _read_from_tar(source_path, qm_pdb_suffix)
#         xyz_text = _read_from_tar(source_path, xyz_suffix)
#     else:
#         raise ValueError(f"不支持的路径类型: {source_path}")
    
#     if qm_pdb_text is None:
#         raise FileNotFoundError(f"在 {source_path} 中未找到专属的 {qm_pdb_suffix} 文件！")
        
#     # 2. 从 _QM.pdb 获取 QM 区域（用于区分 Ligand 和 Pocket）
#     qm_data = _parse_qm_pdb_direct(qm_pdb_text)
#     qm_coords = qm_data['qm_coords']
#     qm_Z = qm_data['qm_Z']
#     ligand_coords = qm_data['lig_coords']
#     ligand_Z = qm_data['lig_Z']
#     pocket_coords = qm_data['poc_coords']
#     pocket_Z = qm_data['poc_Z']

#     # 3. 从 .inp 提取全局信息与绝对 QM 索引（核心枢纽）
#     qm_indices, charge, spin = _parse_inp(inp_text)
#     qm_set = set(qm_indices)
    
#     # 4. 获取全体系无损坐标 (首选 .xyz，如果缺失则退化用 .pdb)
#     full_coords = None
#     if xyz_text:
#         xyz_data = _parse_xyz_coords(xyz_text)
#         if xyz_data: full_coords = xyz_data['full_coords']
        
#     if full_coords is None and full_pdb_text:
#         pdb_data = _parse_pdb_coords(full_pdb_text)
#         if pdb_data: full_coords = pdb_data['full_coords']
        
#     total_atoms = len(full_coords) if full_coords is not None else 0

#     # 5. 【新增逻辑】从 ORCAFF.prms 精确提取 QM 内部化学键拓扑及空间方位
#     qm_bonds_abs = _parse_prms_for_bonds(prms_text, qm_set)
    
#     qm_bond_coords = []
#     qm_bond_indices = []
    
#     # 构建绝对全局索引到局部 QM 索引（0,1,2...）的映射，用以下游建图
#     qm_idx_to_local = {abs_idx: local_idx for local_idx, abs_idx in enumerate(qm_indices)}

#     if full_coords is not None and len(full_coords) > 0:
#         for abs_u, abs_v in qm_bonds_abs:
#             # 根据真实索引直接摘取空间坐标，彻底杜绝错位
#             coord_u = full_coords[abs_u]
#             coord_v = full_coords[abs_v]
#             qm_bond_coords.append([coord_u, coord_v])
            
#             # 同时记录局部相对拓扑索引对
#             if abs_u in qm_idx_to_local and abs_v in qm_idx_to_local:
#                 qm_bond_indices.append([qm_idx_to_local[abs_u], qm_idx_to_local[abs_v]])
                
#     qm_bond_coords = np.array(qm_bond_coords, dtype=np.float32) if qm_bond_coords else np.empty((0, 2, 3), dtype=np.float32)
#     qm_bond_indices = np.array(qm_bond_indices, dtype=np.int32) if qm_bond_indices else np.empty((0, 2), dtype=np.int32)

#     # 6. 剥离 MM 区域信息
#     mm_coords, mm_charges = [], []
#     if full_pdb_text:
#         all_charges_dict = _parse_prms_for_charges(prms_text)
        
#         if not qm_indices and total_atoms > 0:
#             qm_set = set(range(total_atoms))
            
#         for i in range(total_atoms):
#             if i not in qm_set:
#                 mm_coords.append(full_coords[i])
#                 mm_charges.append(all_charges_dict.get(i, 0.0))
                
#     mm_coords = np.array(mm_coords, dtype=np.float32) if mm_coords else np.empty((0, 3), dtype=np.float32)
#     mm_charges = np.array(mm_charges, dtype=np.float32)

#     # 7. 打包返回所有结果
#     result_dict = {
#         'qm_coords': qm_coords, # QM 区域原子坐标
#         'qm_Z': qm_Z,  # QM 区域原子序数
#         'charge': charge, # QM 区域净电荷
#         'spin': spin, # QM 区域自旋多重度
#         'has_mm': len(mm_coords) > 0, # 是否存在 MM 环境
#         'has_mol': len(ligand_coords) > 0, # 是否存在 Ligand 
#         'ligand_coords': ligand_coords,  # Ligand 原子坐标
#         'ligand_Z': ligand_Z, # Ligand 原子序数
#         'mm_coords': mm_coords,   # MM 区域原子坐标
#         'mm_charges': mm_charges, # MM 区域原子偏电荷
#         'pocket_coords': pocket_coords, # Pocket 原子坐标
#         'pocket_Z': pocket_Z, # Pocket 原子序数
        
#         # 【新增返回键】
#         'qm_bond_indices': qm_bond_indices,  # shape (E, 2), 基于 qm_indices 列表顺序的相对拓扑索引
#         'qm_bond_coords': qm_bond_coords     # shape (E, 2, 3), 全空间真实坐标，分别对应每根键的 [起点坐标, 终点坐标]
#     }
    
#     return result_dict


# def parse_complex_for_igmh(source_path, **kwargs):
#     """
#     解析复合物文件夹并生成 IGMH 可视化所需的完整数据。

#     在 parse_qm_pdb_source() 的基础上增加:
#       - fragment_mask:  np.array [N_qm] int8, 0=配体 1=口袋
#       - ligand_indices: list[int], 配体原子在 qm_coords 中的局部索引
#       - pocket_indices: list[int], 口袋原子在 qm_coords 中的局部索引

#     Parameters
#     ----------
#     source_path : str  复合物文件夹路径或 .tar.gz 压缩包路径
#     **kwargs    : 传递给 parse_qm_pdb_source 的额外参数

#     Returns
#     -------
#     result : dict  包含 parse_qm_pdb_source 全部字段 + fragment_mask/ligand_indices/pocket_indices
#     """
#     result = parse_qm_pdb_source(source_path, **kwargs)

#     qm_coords = result['qm_coords']       # [N_qm, 3]
#     ligand_coords = result['ligand_coords']  # [N_lig, 3]

#     N_qm = len(qm_coords)
#     fragment_mask = np.ones(N_qm, dtype=np.int8)  # 默认全部为 pocket (1)
#     ligand_indices = []
#     pocket_indices = []

#     if len(ligand_coords) > 0:
#         # 通过坐标匹配确定每个 QM 原子属于 ligand 还是 pocket
#         # 构建 ligand 坐标集合用于快速查找
#         for i in range(N_qm):
#             # 与所有 ligand 坐标比较, 距离 < 1e-3 A 视为同一原子
#             diffs = np.abs(ligand_coords - qm_coords[i][None, :])
#             match = np.all(diffs < 1e-3, axis=1)
#             if np.any(match):
#                 fragment_mask[i] = 0  # ligand
#                 ligand_indices.append(i)
#             else:
#                 pocket_indices.append(i)
#     else:
#         pocket_indices = list(range(N_qm))

#     result['fragment_mask'] = fragment_mask
#     result['ligand_indices'] = ligand_indices
#     result['pocket_indices'] = pocket_indices

#     return result


# # ==========================================
# # 单体测试主函数
# # ==========================================
# if __name__ == "__main__":
#     import sys

#     # 可在此处硬编码测试路径，或通过命令行传入
#     test_dir = sys.argv[1] if len(sys.argv) > 1 else "./5vfj_77_131_complex"
    
#     if not os.path.exists(test_dir):
#         print(f"❌ 测试目录不存在: {test_dir}\n请修改代码中的 test_dir 或通过命令行参数传入正确的路径。")
#         sys.exit(1)

#     print(f"🚀 开始测试解析复合物体系: {test_dir}")
    
#     try:
#         # 1. 解析结构
#         result = parse_qm_pdb_source(test_dir)
        
#         total_qm_len = len(result.get('qm_coords', np.empty((0, 3))))
#         lig_coords = result.get('ligand_coords', np.empty((0, 3)))
#         pocket_coords = result.get('pocket_coords', np.empty((0, 3)))
#         mm_coords = result.get('mm_coords', np.empty((0, 3)))
        
#         # 提取新增的键拓扑信息
#         qm_bonds = result.get('qm_bond_indices', np.empty((0, 2)))
#         qm_bond_coords = result.get('qm_bond_coords', np.empty((0, 2, 3)))
        
#         print("-" * 50)
#         print(f"✅ 解析成功！")
#         print(f"🧪 总 QM 区域原子数: {total_qm_len} = Ligand({len(lig_coords)}) + Pocket({len(pocket_coords)})")
#         print(f"🌊 环境 (MM) 区域: {len(mm_coords)} 个原子")
#         print(f"🔗 【新增】成功提取 QM 区域共价键拓扑数: {len(qm_bonds)} 条")
        
#         if len(qm_bonds) > 0:
#             print(f"💡 抽查第一条化学键的局部 QM 拓扑索引: {qm_bonds[0]}")
#             print(f"💡 抽查第一条化学键的空间真实坐标: \n{qm_bond_coords[0]}")
            
#     except Exception as e:
#         import traceback
#         print(f"❌ 测试过程中发生异常: {e}")
#         traceback.print_exc()
"""
parse_struct_file.py — 结构特征智能解析枢纽 (适配自动管线版)
=============================================================
无缝读取上游生成的系统文件 (inp, prms, _QM.pdb, xyz)，
为下游深度学习模型提供 QM 绝对坐标、键拓扑、MM 屏蔽电荷等结构特征。
"""

import os
import re
import tarfile
import numpy as np

# 简单的元素符号到原子序数的映射
ELEMENT_TO_Z = {
    'H': 1, 'C': 6, 'N': 7, 'O': 8, 'F': 9, 
    'P': 15, 'S': 16, 'CL': 17, 'BR': 35, 'I': 53
}

def _read_exact_file(folder_path, filename):
    """【新增】精确读取指定文件，消除后缀扫描的歧义"""
    filepath = os.path.join(folder_path, filename)
    if os.path.isfile(filepath):
        with open(filepath, 'r', encoding='utf-8') as f:
            return f.read()
    return None

def _read_from_folder(folder_path, file_suffix, exclude_suffix=None):
    """从本地文件夹寻找并读取指定后缀的文件内容 (兼容模式)"""
    for filename in os.listdir(folder_path):
        filepath = os.path.join(folder_path, filename)
        if os.path.isfile(filepath) and filename.endswith(file_suffix):
            if exclude_suffix and filename.endswith(exclude_suffix):
                continue
            with open(filepath, 'r', encoding='utf-8') as f:
                return f.read()
    return None

def _read_from_tar(tar_path, file_suffix, exclude_suffix=None):
    """从 tar.gz 压缩包中寻找并读取指定后缀的文件内容"""
    with tarfile.open(tar_path, 'r:gz') as tar:
        for member in tar.getmembers():
            if member.isfile() and member.name.endswith(file_suffix):
                if exclude_suffix and member.name.endswith(exclude_suffix):
                    continue
                return tar.extractfile(member).read().decode('utf-8')
    return None

def _parse_inp(inp_text):
    """解析 ORCA .inp 文件文本，提取 QMAtoms 索引、净电荷和自旋多重度"""
    qm_indices = []
    charge, spin = 0, 1
    if not inp_text:
        return qm_indices, charge, spin
        
    match_qm = re.search(r'QMAtoms\s*\{([^}]+)\}', inp_text)
    if match_qm: 
        qm_indices = [int(x) for x in match_qm.group(1).split()]

    lines = inp_text.strip().split('\n')
    for line in lines:
        line = line.strip()
        if line.startswith('*') and 'xyz' in line.lower():
            parts = line.split()
            if len(parts) >= 4:
                try:
                    charge = int(parts[2])
                    spin = int(parts[3])
                    break
                except ValueError:
                    continue
    return qm_indices, charge, spin

def _parse_prms_for_charges(prms_text):
    """解析 .prms 文件以提取体系中所有原子的偏电荷"""
    charges = {}
    if not prms_text: return charges
    in_atoms_section = False
    for line in prms_text.split('\n'):
        line = line.strip()
        if not line: continue
        if line.startswith('$atoms'):
            in_atoms_section = True
            continue
        elif line.startswith('$') and in_atoms_section:
            break
        if in_atoms_section:
            parts = line.split()
            if len(parts) >= 3 and parts[0].isdigit() and not parts[1].isdigit():
                try:
                    atom_idx = int(parts[0]) - 1
                    charges[atom_idx] = float(parts[2])
                except ValueError:
                    continue
    return charges

def _parse_prms_for_bonds(prms_text, qm_set):
    """
    解析 .prms 文件的 $bonds 部分提取 QM 区域内的化学键拓扑。
    将 1-based 序号自动换算为 0-based，并筛出属于 QM 区域的键。
    """
    qm_bonds_abs = []
    if not prms_text: return qm_bonds_abs
    
    in_bonds_section = False
    for line in prms_text.split('\n'):
        line = line.strip()
        if not line: continue
        if line.startswith('$bonds'):
            in_bonds_section = True
            continue
        elif line.startswith('$') and in_bonds_section:
            break
            
        if in_bonds_section:
            parts = line.split()
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                idx1 = int(parts[0]) - 1
                idx2 = int(parts[1]) - 1
                
                if idx1 in qm_set and idx2 in qm_set:
                    qm_bonds_abs.append((idx1, idx2))
                    
    return qm_bonds_abs

def _parse_xyz_coords(xyz_text):
    """解析全体系 .xyz 文件，优先用于提供绝对无偏的空间坐标"""
    coords, Z_list = [], []
    if not xyz_text: return None
    
    lines = xyz_text.strip().split('\n')
    if len(lines) < 2: return None
    
    for line in lines[2:]:
        parts = line.strip().split()
        if len(parts) >= 4:
            element = parts[0].upper()
            element = ''.join([c for c in element if c.isalpha()])
            Z = ELEMENT_TO_Z.get(element, 6)
            try:
                coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
                Z_list.append(Z)
            except ValueError:
                continue
                
    return {
        'full_coords': np.array(coords, dtype=np.float32),
        'full_Z': np.array(Z_list, dtype=np.int32)
    }

def _parse_pdb_coords(pdb_text):
    """解析 PDB 文本，提取全体系的所有原子坐标和原子序数（降级备选方案）"""
    total_coords, total_Z = [], []
    if not pdb_text: return None

    lines = pdb_text.strip().split('\n')
    for line in lines:
        if line.startswith('ATOM') or line.startswith('HETATM'):
            element = line[76:78].strip().upper()
            if not element:
                element = line[12:14].strip().upper()
                element = ''.join([c for c in element if c.isalpha()])
            
            Z = ELEMENT_TO_Z.get(element, 6)
            try:
                coord = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
                total_coords.append(coord)
                total_Z.append(Z)
            except ValueError:
                continue

    return {
        'full_coords': np.array(total_coords, dtype=np.float32) if total_coords else np.empty((0, 3), dtype=np.float32),
        'full_Z': np.array(total_Z, dtype=np.int32)
    }

def _parse_qm_pdb_direct(qm_pdb_text):
    """解析 _QM.pdb 文件，一气呵成提取总 QM 区域、Ligand 和 Pocket"""
    qm_coords, qm_Z = [], []
    lig_coords, lig_Z = [], []
    poc_coords, poc_Z = [], []
    
    if not qm_pdb_text: return None
        
    for line in qm_pdb_text.strip().split('\n'):
        if line.startswith('ATOM') or line.startswith('HETATM'):
            res_name = line[17:20].strip().upper()
            element = line[76:78].strip().upper()
            if not element:
                element = line[12:14].strip().upper()
                element = ''.join([c for c in element if c.isalpha()])
            
            Z = ELEMENT_TO_Z.get(element, 6)
            try:
                coord = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
                qm_coords.append(coord)
                qm_Z.append(Z)
                
                if res_name == 'MOL':
                    lig_coords.append(coord)
                    lig_Z.append(Z)
                else:
                    poc_coords.append(coord)
                    poc_Z.append(Z)
            except ValueError:
                continue
                
    return {
        'qm_coords': np.array(qm_coords, dtype=np.float32) if qm_coords else np.empty((0, 3), dtype=np.float32),
        'qm_Z': np.array(qm_Z, dtype=np.int32),
        'lig_coords': np.array(lig_coords, dtype=np.float32) if lig_coords else np.empty((0, 3), dtype=np.float32),
        'lig_Z': np.array(lig_Z, dtype=np.int32),
        'poc_coords': np.array(poc_coords, dtype=np.float32) if poc_coords else np.empty((0, 3), dtype=np.float32),
        'poc_Z': np.array(poc_Z, dtype=np.int32)
    }

def parse_qm_pdb_source(source_path, prefix="system", pdb_suffix='.pdb', inp_suffix='.inp', prms_suffix='ORCAFF.prms', qm_pdb_suffix='_QM.pdb', xyz_suffix='.xyz'):
    """对外暴露的主接口 (增强了基于 prefix 的精确制导)"""
    qm_pdb_text = None
    xyz_text = None
    
    # 1. 读取所需文件
    if os.path.isdir(source_path):
        if prefix:
            # 精确匹配管线输出，绝不抓错文件
            full_pdb_text = _read_exact_file(source_path, f"{prefix}_dry.pdb")
            inp_text = _read_exact_file(source_path, f"{prefix}.inp")
            prms_text = _read_exact_file(source_path, f"{prefix}.ORCAFF.prms")
            qm_pdb_text = _read_exact_file(source_path, f"{prefix}_QM.pdb")
            xyz_text = _read_exact_file(source_path, f"{prefix}.xyz")
        else:
            # 兼容旧逻辑
            full_pdb_text = _read_from_folder(source_path, pdb_suffix, exclude_suffix=qm_pdb_suffix)
            inp_text = _read_from_folder(source_path, inp_suffix)
            prms_text = _read_from_folder(source_path, prms_suffix)
            qm_pdb_text = _read_from_folder(source_path, qm_pdb_suffix)
            xyz_text = _read_from_folder(source_path, xyz_suffix)
            
    elif source_path.endswith('.tar.gz') or source_path.endswith('.tgz'):
        full_pdb_text = _read_from_tar(source_path, pdb_suffix, exclude_suffix=qm_pdb_suffix)
        inp_text = _read_from_tar(source_path, inp_suffix)
        prms_text = _read_from_tar(source_path, prms_suffix)
        qm_pdb_text = _read_from_tar(source_path, qm_pdb_suffix)
        xyz_text = _read_from_tar(source_path, xyz_suffix)
    else:
        raise ValueError(f"不支持的路径类型: {source_path}")
    
    if qm_pdb_text is None:
        raise FileNotFoundError(f"在 {source_path} 中未找到 QM 区坐标文件！请检查管线前置步骤是否成功。")
        
    # 2. 从 _QM.pdb 获取 QM 区域（用于区分 Ligand 和 Pocket）
    qm_data = _parse_qm_pdb_direct(qm_pdb_text)
    qm_coords = qm_data['qm_coords']
    qm_Z = qm_data['qm_Z']
    ligand_coords = qm_data['lig_coords']
    ligand_Z = qm_data['lig_Z']
    pocket_coords = qm_data['poc_coords']
    pocket_Z = qm_data['poc_Z']

    # 3. 从 .inp 提取全局信息与绝对 QM 索引（核心枢纽）
    qm_indices, charge, spin = _parse_inp(inp_text)
    qm_set = set(qm_indices)
    
    # 4. 获取全体系无损坐标 (首选 .xyz，缺失则退化用 .pdb)
    full_coords = None
    if xyz_text:
        xyz_data = _parse_xyz_coords(xyz_text)
        if xyz_data: full_coords = xyz_data['full_coords']
        
    if full_coords is None and full_pdb_text:
        pdb_data = _parse_pdb_coords(full_pdb_text)
        if pdb_data: full_coords = pdb_data['full_coords']
        
    total_atoms = len(full_coords) if full_coords is not None else 0

    # 5. 从 ORCAFF.prms 精确提取 QM 内部化学键拓扑及空间方位
    qm_bonds_abs = _parse_prms_for_bonds(prms_text, qm_set)
    
    qm_bond_coords = []
    qm_bond_indices = []
    
    qm_idx_to_local = {abs_idx: local_idx for local_idx, abs_idx in enumerate(qm_indices)}

    if full_coords is not None and len(full_coords) > 0:
        for abs_u, abs_v in qm_bonds_abs:
            coord_u = full_coords[abs_u]
            coord_v = full_coords[abs_v]
            qm_bond_coords.append([coord_u, coord_v])
            
            if abs_u in qm_idx_to_local and abs_v in qm_idx_to_local:
                qm_bond_indices.append([qm_idx_to_local[abs_u], qm_idx_to_local[abs_v]])
                
    qm_bond_coords = np.array(qm_bond_coords, dtype=np.float32) if qm_bond_coords else np.empty((0, 2, 3), dtype=np.float32)
    qm_bond_indices = np.array(qm_bond_indices, dtype=np.int32) if qm_bond_indices else np.empty((0, 2), dtype=np.int32)

    # 6. 剥离 MM 区域信息
    mm_coords, mm_charges = [], []
    if full_pdb_text:
        all_charges_dict = _parse_prms_for_charges(prms_text)
        
        if not qm_indices and total_atoms > 0:
            qm_set = set(range(total_atoms))
            
        for i in range(total_atoms):
            if i not in qm_set:
                mm_coords.append(full_coords[i])
                mm_charges.append(all_charges_dict.get(i, 0.0))
                
    mm_coords = np.array(mm_coords, dtype=np.float32) if mm_coords else np.empty((0, 3), dtype=np.float32)
    mm_charges = np.array(mm_charges, dtype=np.float32)

    # 7. 打包返回所有结果
    result_dict = {
        'qm_coords': qm_coords,
        'qm_Z': qm_Z, 
        'charge': charge,
        'spin': spin,
        'has_mm': len(mm_coords) > 0, 
        'has_mol': len(ligand_coords) > 0, 
        'ligand_coords': ligand_coords, 
        'ligand_Z': ligand_Z, 
        'mm_coords': mm_coords,  
        'mm_charges': mm_charges, 
        'pocket_coords': pocket_coords, 
        'pocket_Z': pocket_Z, 
        'qm_bond_indices': qm_bond_indices, 
        'qm_bond_coords': qm_bond_coords     
    }
    
    return result_dict

def parse_complex_for_igmh(source_path, prefix="system", **kwargs):
    """
    解析复合物文件夹并生成 IGMH 可视化所需的完整数据。
    """
    result = parse_qm_pdb_source(source_path, prefix=prefix, **kwargs)

    qm_coords = result['qm_coords']       
    ligand_coords = result['ligand_coords']  

    N_qm = len(qm_coords)
    fragment_mask = np.ones(N_qm, dtype=np.int8)  
    ligand_indices = []
    pocket_indices = []

    if len(ligand_coords) > 0:
        for i in range(N_qm):
            diffs = np.abs(ligand_coords - qm_coords[i][None, :])
            match = np.all(diffs < 1e-3, axis=1)
            if np.any(match):
                fragment_mask[i] = 0  
                ligand_indices.append(i)
            else:
                pocket_indices.append(i)
    else:
        pocket_indices = list(range(N_qm))

    result['fragment_mask'] = fragment_mask
    result['ligand_indices'] = ligand_indices
    result['pocket_indices'] = pocket_indices

    return result

# ==========================================
# 单体测试主函数
# ==========================================
if __name__ == "__main__":
    import sys

    test_dir = sys.argv[1] if len(sys.argv) > 1 else "./output_complex"
    prefix_test = sys.argv[2] if len(sys.argv) > 2 else "system"
    
    if not os.path.exists(test_dir):
        print(f"❌ 测试目录不存在: {test_dir}")
        sys.exit(1)

    print(f"🚀 开始测试解析复合物体系: {test_dir} (Prefix: {prefix_test})")
    
    try:
        # 使用统一前缀解析
        result = parse_complex_for_igmh(test_dir, prefix=prefix_test)
        
        total_qm_len = len(result.get('qm_coords', np.empty((0, 3))))
        lig_coords = result.get('ligand_coords', np.empty((0, 3)))
        pocket_coords = result.get('pocket_coords', np.empty((0, 3)))
        mm_coords = result.get('mm_coords', np.empty((0, 3)))
        qm_bonds = result.get('qm_bond_indices', np.empty((0, 2)))
        
        print("-" * 50)
        print(f"✅ 解析成功！")
        print(f"🧪 总 QM 区域原子数: {total_qm_len} = Ligand({len(lig_coords)}) + Pocket({len(pocket_coords)})")
        print(f"🌊 环境 (MM) 区域: {len(mm_coords)} 个原子")
        print(f"🔗 成功提取 QM 区域共价键拓扑数: {len(qm_bonds)} 条")
            
    except Exception as e:
        import traceback
        print(f"❌ 测试过程中发生异常: {e}")
        traceback.print_exc()