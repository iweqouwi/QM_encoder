"""
write_orca.py — ORCA QM/MM 输入文件与力场参数生成模块
======================================================
1. 调用 orca_mm 将 AMBER prmtop 转换为 ORCA 可读的力场参数 (.prms)
2. 强制规范参数文件的命名，避免版本差异导致的 FileNotFoundError
3. 生成标准的 ORCA .inp 输入文件，将上一步的净电荷和 XYZ 坐标完美融合
"""

from typing import List
import os
import re
import subprocess
import glob

def write_orca_inp(qm_indices: List[int], total_charge: int, 
                   prmtop_path: str, xyz_path: str, workdir: str, 
                   prefix: str = "system", method: str = "B3LYP def2-SVP", 
                   mem: str = "4000MB", nthreads: str = "8", 
                   multiplicity: str = "1", orca_options: dict = None):
    """
    生成 ORCA 6.1.1 QM/MM 输入文件 (! QMMM)。
    """
    if orca_options is None:
        orca_options = {}

    # 1. 路径处理
    workdir_abs = os.path.abspath(workdir)
    inp_path = os.path.join(workdir_abs, f"{prefix}.inp")
    target_orcaff_file = os.path.join(workdir_abs, f"{prefix}.ORCAFF.prms")
    prmtop_abs = os.path.abspath(prmtop_path)
    xyz_filename = os.path.basename(xyz_path) # ORCA 会在当前目录找这个坐标文件
    
    # 2. 调用 orca_mm 将 Amber prmtop 转换为 ORCAFF 参数文件
    print(f"\n--- [ORCA] 正在转换力场参数 ---")
    print(f"[*] 来源: {os.path.basename(prmtop_abs)}")
    print(f"[*] 目标: {os.path.basename(target_orcaff_file)}")
    
    # 获取转换前 workdir 中的 prms 文件列表，作为基准
    prms_before = set(glob.glob(os.path.join(workdir_abs, "*.prms")))

    try:
        # 使用 cwd 控制执行目录，即使不切换 python 工作路径也能把产物丢在 workdir
        subprocess.run(
            ["orca_mm", "-convff", "-AMBER", prmtop_abs], 
            cwd=workdir_abs, 
            check=True, 
            stdout=subprocess.PIPE, 
            stderr=subprocess.PIPE
        )
    except subprocess.CalledProcessError as e:
        print(f"[-] orca_mm 力场转换失败: {e}")
        print(f"[-] 错误输出:\n{e.stderr.decode('utf-8') if e.stderr else '无'}")
        raise e

    # 3. 智能寻找并重命名 orca_mm 生成的 prms 文件
    prms_after = set(glob.glob(os.path.join(workdir_abs, "*.prms")))
    new_prms_files = list(prms_after - prms_before)

    if not new_prms_files and not os.path.exists(target_orcaff_file):
        raise FileNotFoundError(f"[-] 错误: orca_mm 执行完成，但在 {workdir_abs} 中未找到任何新生成的 .prms 文件。")
    
    if new_prms_files:
        generated_file = new_prms_files[0]
        # 如果生成的文件名不是我们预期的标准名，强制重命名
        if os.path.abspath(generated_file) != os.path.abspath(target_orcaff_file):
            if os.path.exists(target_orcaff_file):
                os.remove(target_orcaff_file) # Windows 兼容：先删后存
            os.rename(generated_file, target_orcaff_file)
            print(f"[*] 已智能重命名力场参数文件为规范名称: {os.path.basename(target_orcaff_file)}")
    else:
        print(f"[*] 目标参数文件已存在: {os.path.basename(target_orcaff_file)}")

    # 4. 处理内存格式
    try:
        mem_match = re.search(r'\d+', mem)
        mem_num = int(mem_match.group()) if mem_match else 4000
        mem_mb = mem_num * 1024 if 'GB' in str(mem).upper() else mem_num
    except:
        mem_mb = 4000 

    # 5. 生成 QM 原子列表字符串 (由于上一步 cut_qmmm 已转为 0-based，这里直接写入)
    qm_atoms_str = " ".join(map(str, qm_indices))

    # 6. 写入 ORCA 输入文件
    print(f"--- [ORCA] 正在生成输入文件 {os.path.basename(inp_path)} ---")
    with open(inp_path, 'w') as inp:
        # Header
        inp.write(f"! {method} QMMM MiniPrint NoTRAH\n\n")
        
        inp.write(f"%pal nprocs {nthreads} end\n")
        inp.write(f"%maxcore {mem_mb}\n\n")

        # %qmmm Block
        inp.write("%qmmm\n")
        inp.write(f"  QMAtoms {{ {qm_atoms_str} }} end\n") 
        # 直接使用我们强制规范化后的文件名，绝不出错
        inp.write(f'  ORCAFFFilename "{os.path.basename(target_orcaff_file)}"\n') 
        inp.write("end\n\n")

        # 用户自定义选项
        if orca_options:
            for block, content in orca_options.items():
                if isinstance(content, dict):
                    inp.write(f"%{block}\n")
                    for k, v in content.items():
                        inp.write(f"  {k} {v}\n")
                    inp.write("end\n")
                else:
                    inp.write(f"%{block} {content}\n")

        # Coordinate Block (引用之前生成的 XYZ，传入计算好的净电荷)
        inp.write(f"\n* xyzfile {total_charge} {multiplicity} {xyz_filename}\n")

    print(f"[ORCA] 输入文件准备就绪！")
    print(f"  - Coordinate file: {xyz_filename}")
    print(f"  - Calculated Total Charge: {total_charge}")
    print(f"  - Multiplicity: {multiplicity}")
    print(f"  - QM Atoms count: {len(qm_indices)}")
    print(f"  - Forcefield: {os.path.basename(target_orcaff_file)}")