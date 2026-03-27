# parse_struct_file.py
import os
import re
import tarfile
import numpy as np

# 简单的元素符号到原子序数的映射
ELEMENT_TO_Z = {
    'H': 1, 'C': 6, 'N': 7, 'O': 8, 'F': 9, 
    'P': 15, 'S': 16, 'CL': 17, 'BR': 35, 'I': 53
}

def _read_from_folder(folder_path, file_suffix, exclude_suffix=None):
    """从本地文件夹寻找并读取指定后缀的文件内容"""
    for filename in os.listdir(folder_path):
        filepath = os.path.join(folder_path, filename)
        if os.path.isfile(filepath) and filename.endswith(file_suffix):
            # 强力拦截：如果是 QM.pdb 我们就跳过，确保读到完整的体系 PDB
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
    charge, spin = 0, 1 # 设置默认值
    if not inp_text:
        return qm_indices, charge, spin
        
    # 提取 QMAtoms 索引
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
            # prms 文件中原子索引通常是 1-based，转成 0-based 以对齐 PDB 数组
            if len(parts) >= 3 and parts[0].isdigit() and not parts[1].isdigit():
                try:
                    atom_idx = int(parts[0]) - 1
                    charges[atom_idx] = float(parts[2])
                except ValueError:
                    continue
    return charges

def _parse_pdb_coords(pdb_text):
    """解析 PDB 文本，提取全体系的所有原子坐标和原子序数"""
    total_coords, total_Z = [], []
    
    if not pdb_text:
        return None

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
        'full_coords': np.array(total_coords, dtype=np.float32),
        'full_Z': np.array(total_Z, dtype=np.int32)
    }

def parse_qm_pdb_source(source_path, pdb_suffix='.pdb', inp_suffix='.inp', prms_suffix='ORCAFF.prms'):
    """对外暴露的主接口"""
    # 1. 读取完整的体系 PDB (必须避开 QM.pdb) 以及相关参数文件
    if os.path.isdir(source_path):
        full_pdb_text = _read_from_folder(source_path, pdb_suffix, exclude_suffix='QM.pdb')
        inp_text = _read_from_folder(source_path, inp_suffix)
        prms_text = _read_from_folder(source_path, prms_suffix)
    elif source_path.endswith('.tar.gz') or source_path.endswith('.tgz'):
        full_pdb_text = _read_from_tar(source_path, pdb_suffix, exclude_suffix='QM.pdb')
        inp_text = _read_from_tar(source_path, inp_suffix)
        prms_text = _read_from_tar(source_path, prms_suffix)
    else:
        raise ValueError(f"不支持的路径类型: {source_path}")
    
    if full_pdb_text is None:
        raise FileNotFoundError(f"在 {source_path} 中未找到完整的体系 {pdb_suffix} 文件！")
        
    # 2. 获取全体系的坐标池 (N 个原子)
    full_dict = _parse_pdb_coords(full_pdb_text)
    full_coords = full_dict['full_coords']
    full_Z = full_dict['full_Z']
    total_atoms = len(full_coords)
    
    # 3. 获取 QM 原子的绝对索引池
    qm_indices, charge, spin = _parse_inp(inp_text)
    if not qm_indices and total_atoms > 0:
        qm_indices = list(range(total_atoms))
    qm_set = set(qm_indices) # 转为 set 加速检索
    
    # 4. 获取全体原子的偏电荷
    all_charges_dict = _parse_prms_for_charges(prms_text)
    
    # 5. 二分法则：正式拆分 QM 和 MM 区域
    qm_coords, qm_Z = [], []
    mm_coords, mm_Z, mm_charges = [], [], []  # 【修复】增加 mm_Z
    
    for i in range(total_atoms):
        if i in qm_set:
            qm_coords.append(full_coords[i])
            qm_Z.append(full_Z[i])
        else:
            mm_coords.append(full_coords[i])
            mm_Z.append(full_Z[i])            # 【修复】保存 MM 原子的原子序数
            # 如果在 prms 里找不到该 MM 原子的电荷，则默认给 0.0
            mm_charges.append(all_charges_dict.get(i, 0.0))
            
    # 转为 numpy 数组
    qm_coords = np.array(qm_coords, dtype=np.float32)
    qm_Z = np.array(qm_Z, dtype=np.int32)
    mm_coords = np.array(mm_coords, dtype=np.float32)
    mm_Z = np.array(mm_Z, dtype=np.int32)
    mm_charges = np.array(mm_charges, dtype=np.float32)
    
    has_mm = len(mm_coords) > 0

    # 6. 打包返回字典 (完美兼容双端接口)
    result_dict = {
        # --- 兼容旧版属性 ---
        'total_coords': qm_coords,
        'total_Z': qm_Z,
        'charge': charge,
        'spin': spin,
        'has_mm': has_mm,
        
        # --- 新版 SBDD 接口 ---
        'has_mol': has_mm,                # 如果有 MM 区域，说明是复合物
        'ligand_coords': qm_coords,       # QM 区视为配体
        'ligand_Z': qm_Z,
    }
    
    if has_mm:
        # 兼容旧版
        result_dict['mm_coords'] = mm_coords
        result_dict['mm_charges'] = mm_charges
        # 兼容新版
        result_dict['pocket_coords'] = mm_coords
        result_dict['pocket_Z'] = mm_Z
    else:
        # 单体态给予空数组，防止后续解包报错
        result_dict['pocket_coords'] = np.empty((0, 3), dtype=np.float32)
        result_dict['pocket_Z'] = np.empty((0,), dtype=np.int32)
        result_dict['mm_charges'] = np.empty((0,), dtype=np.float32)
        
    return result_dict

# ==========================================
# 单体测试主函数
# ==========================================
if __name__ == "__main__":
    from scipy.spatial.distance import cdist
    import sys

    test_dir = sys.argv[1] if len(sys.argv) > 1 else "/home/hk/project/output/5vfj_77_131_results"
    
    if not os.path.exists(test_dir):
        print(f"❌ 测试目录不存在: {test_dir}\n请修改代码中的 test_dir 或通过命令行参数传入正确的路径。")
        sys.exit(1)

    print(f"🚀 开始测试解析复合物体系: {test_dir}")
    
    try:
        # 1. 解析结构
        result = parse_qm_pdb_source(test_dir)
        
        # 直接使用新接口键名进行测试
        lig_coords = result.get('ligand_coords', np.array([]))
        lig_Z = result.get('ligand_Z', np.array([]))
        prot_coords = result.get('pocket_coords', np.array([]))
        
        print("-" * 50)
        print(f"✅ 解析成功！")
        print(f"🧪 QM/配体 区域: 共 {len(lig_coords)} 个原子")
        if len(lig_coords) > 0:
            print(f"   示例坐标 (前2个): \n{lig_coords[:2]}")
            
        print(f"🧊 MM/口袋 区域: 共 {len(prot_coords)} 个原子")
        if len(prot_coords) > 0:
            print(f"   示例坐标 (前2个): \n{prot_coords[:2]}")
        
        # 2. 距离检查与碰撞验证
        if len(lig_coords) > 0 and len(prot_coords) > 0:
            print("-" * 50)
            print(f"📏 正在计算配体与口袋区域的最短接触距离...")
            
            distances = cdist(lig_coords, prot_coords)
            min_dist = np.min(distances)
            
            lig_idx, prot_idx = np.unravel_index(np.argmin(distances, axis=None), distances.shape)
            
            print(f"🔎 最小距离: {min_dist:.3f} Å")
            print(f"   发生在配体原子 [局部索引:{lig_idx}, Z={lig_Z[lig_idx]}] 与口袋原子 [局部索引:{prot_idx}] 之间")
            
            threshold = 0.8 
            if min_dist < threshold:
                print(f"🚨 [警告] 发现不合理的物理碰撞！最短距离小于阈值 {threshold} Å。")
            else:
                print(f"🎉 [正常] 切分良好，未发现重合或异常空间碰撞！")
        else:
            print("⚠️ 体系中缺少配体或口袋区域原子，无法进行距离检查。")
            
    except Exception as e:
        import traceback
        print(f"❌ 测试过程中发生异常: {e}")
        traceback.print_exc()