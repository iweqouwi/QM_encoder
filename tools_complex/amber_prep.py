# import os
# import subprocess
# import argparse
# import sys
# import re
# import shutil
# from pdbfixer import PDBFixer
# from openmm.app import PDBFile

# def run_command(cmd, description):
#     """
#     通用函数：执行 Shell 命令并带有简单的错误检查。
#     """
#     print(f"--- [正在执行] {description} ---")
#     print(f"CMD: {cmd}")
#     try:
#         # 使用 shell=True 允许直接传递字符串命令
#         result = subprocess.run(cmd, shell=True, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
#         print(f"--- [成功] {description} ---\n")
#     except subprocess.CalledProcessError as e:
#         print(f"!!! [错误] {description} 失败 !!!")
#         print(f"错误信息:\n{e.stderr}")
#         sys.exit(1)

# def prep_ligand(ligand_file):
#     """
#     1. OpenBabel 加氢
#     2. 算电荷
#     3. Antechamber 生成参数
#     4. Parmchk2 检查参数
#     """
#     base_name, ext = os.path.splitext(ligand_file)
#     input_format = ext.lstrip('.') # 自动获取后缀
    
#     ligand_h = f"{base_name}_H.mol2"
#     ligand_gaff = f"{base_name}.gaff2.mol2"
#     ligand_frcmod = f"{base_name}.frcmod"

#     # 1. OpenBabel 加氢 (pH 7.4)
#     cmd_obabel = f"obabel -i {input_format} {ligand_file} -o mol2 -O {ligand_h} -h -p 7.4"
#     run_command(cmd_obabel, "OpenBabel 配体加氢")

#     # 2. calculate_net_charge 计算电荷
#     net_charge = calculate_net_charge(ligand_h)

#     # 3. Antechamber 生成参数 (气相电荷，GAFF2)
#     cmd_antechamber = (
#         f"antechamber -i {ligand_h} -fi mol2 -o {ligand_gaff} -fo mol2 "
#         f"-c gas -s 2 -at gaff2 -nc {net_charge} -rn MOL"
#     )
#     run_command(cmd_antechamber, "Antechamber 生成电荷与参数")

#     # 4. Parmchk2 生成 frcmod
#     cmd_parmchk = f"parmchk2 -i {ligand_gaff} -f mol2 -o {ligand_frcmod}"
#     run_command(cmd_parmchk, "Parmchk2 生成补充参数")

#     return ligand_gaff, ligand_frcmod

# def calculate_net_charge(mol2_file):
#     """自动计算电荷"""
#     print(f"--- [计算] 正在自动计算 {mol2_file} 的净电荷... ---")
#     cmd = f"obabel -i mol2 {mol2_file} -o smi"
#     try:
#         result = subprocess.check_output(cmd, shell=True, text=True)
#     except subprocess.CalledProcessError as e:
#         print(f"无法转换 SMILES: {e.stderr}")
#         sys.exit(1)

#     if not result.strip():
#         print("!!! [错误] 无法获取 SMILES 字符串，请检查输入的配体文件是否合法或为空。 !!!")
#         sys.exit(1)

#     smiles = result.strip().split()[0]
#     net_charge = 0
#     pattern = re.compile(r"\[(.*?)\]")
#     matches = pattern.findall(smiles)

#     for content in matches:
#         if "+" in content:
#             digits = re.findall(r"\+(\d+)", content)
#             net_charge += int(digits[0]) if digits else content.count("+")
#         if "-" in content:
#             digits = re.findall(r"\-(\d+)", content)
#             net_charge -= int(digits[0]) if digits else content.count("-")

#     print(f"    >>> 自动检测到的净电荷: {net_charge}")
#     return net_charge

# def fix_protein_with_pdbfixer(input_pdb, output_pdb):
#     """PDBFixer 修复缺失原子"""
#     print(f"--- [PDBFixer] 修复蛋白质结构: {input_pdb} ---")
#     try:
#         fixer = PDBFixer(filename=input_pdb)
#         fixer.findMissingResidues()
#         fixer.findMissingAtoms()
#         fixer.addMissingAtoms() # 只补全重原子

#         with open(output_pdb, 'w') as f:
#             PDBFile.writeFile(fixer.topology, fixer.positions, f, keepIds=True)
#     except Exception as e:
#         print(f"!!! [PDBFixer] 失败: {e}")
#         sys.exit(1)

# def prep_protein(protein_pdb):
#     """
#     对应文档第二阶段：蛋白质处理
#     """
#     base_name = os.path.splitext(protein_pdb)[0]
#     protein_fixed = f"{base_name}_fixed.pdb"
#     protein_clean = f"{base_name}_clean.pdb"
#     protein_processed = f"{base_name}_processed.pdb"
    
#     # 1. PDBFixer
#     fix_protein_with_pdbfixer(protein_pdb, protein_fixed)
    
#     # 2. Pdb4amber 清洗
#     cmd_pdb4amber = f"pdb4amber -i {protein_fixed} -o {protein_clean} -y -d"
#     run_command(cmd_pdb4amber, "Pdb4amber 清洗蛋白质结构")
    
#     # 3. PDB2PQR 质子化
#     cmd_pdb2pqr = (
#         f"pdb2pqr {protein_clean} {protein_processed} "
#         f"--ffout AMBER --with-ph=7.4 --noopt"
#     )
#     run_command(cmd_pdb2pqr, "PDB2PQR 蛋白质质子化处理")

#     return protein_processed

# def run_tleap_assembly(protein_pdb, ligand_mol2, ligand_frcmod, output_prefix="complex"):
#     """
#     系统组装: 生成 build.in 并运行 tleap (生成无水无离子的干复合物)
#     """
#     tleap_input = "build.in"
    
#     tleap_content = f"""
# source leaprc.protein.ff14SB
# source leaprc.gaff2

# loadamberparams {ligand_frcmod}
# LIG = loadmol2 {ligand_mol2}
# REC = loadpdb {protein_pdb}

# complex = combine {{REC LIG}}
# check complex

# saveamberparm complex {output_prefix}.prmtop {output_prefix}.inpcrd
# savepdb complex {output_prefix}.pdb
# quit
# """
    
#     with open(tleap_input, "w") as f:
#         f.write(tleap_content)
    
#     print(f"--- [已生成] {tleap_input} ---")

#     cmd_tleap = f"tleap -f {tleap_input}"
#     run_command(cmd_tleap, "运行 tLeap 进行系统组装")

# def main():
#     parser = argparse.ArgumentParser(description="自动化 AMBER MD 准备流程 (PDBbind -> MD Ready)")
#     parser.add_argument("-p", "--protein", required=True, help="输入的原始蛋白质 PDB 文件")
#     parser.add_argument("-l", "--ligand", required=True, help="输入的原始配体文件 (sdf/mol2)")
#     # 新增参数：指定输出的独立文件夹
#     parser.add_argument("-d", "--workdir", default="../amber_complex_out", help="指定生成文件的独立工作目录")
#     args = parser.parse_args()

#     # 1. 创建并管理隔离的目录
#     work_dir = os.path.abspath(args.workdir)
#     os.makedirs(work_dir, exist_ok=True)

#     # 获取绝对路径，防止后续 chdir 找不到文件
#     prot_abs = os.path.abspath(args.protein)
#     lig_abs = os.path.abspath(args.ligand)

#     prot_local = os.path.basename(prot_abs)
#     lig_local = os.path.basename(lig_abs)

#     # 将文件拷贝到指定目录
#     shutil.copy(prot_abs, os.path.join(work_dir, prot_local))
#     shutil.copy(lig_abs, os.path.join(work_dir, lig_local))

#     # 切换当前工作目录到 work_dir，后续所有的垃圾文件都会掉在这个文件夹里
#     os.chdir(work_dir)
#     print(f"--- [环境] 已进入独立工作目录: {work_dir} ---")

#     # 2. 执行流程 (此时传参只需使用本地文件名)
#     final_ligand, final_frcmod = prep_ligand(lig_local)
#     final_protein = prep_protein(prot_local)
    
#     output_prefix = f"{prot_local}_complex"
#     run_tleap_assembly(final_protein, final_ligand, final_frcmod, output_prefix=output_prefix)

#     # 3. 终极清理：只保留你需要的复合物文件
#     print("\n--- [清理] 正在删除所有临时文件和日志 ---")
#     # 定义白名单（如果你后续需要配体的 gaff2 和 frcmod 参数文件，也可以加进这个集合里）
#     keep_files = {
#         f"{output_prefix}.prmtop",
#         f"{output_prefix}.inpcrd",
#         f"{output_prefix}_dry.pdb"
#     }

#     # 遍历当前工作目录，无情抹杀不在白名单里的文件和多余的文件夹
#     for item in os.listdir("."):
#         if os.path.isfile(item) and item not in keep_files:
#             os.remove(item)
#         elif os.path.isdir(item):
#             shutil.rmtree(item)

#     print(f"\n=== 任务大功告成！ ===")
#     print(f"您的干复合物文件已静静地躺在: {work_dir}")
#     print(f"保留的文件: {', '.join(keep_files)}")

# if __name__ == "__main__":
#     main()
"""
amber_prep.py — 自动化 AMBER MD 准备流程
==========================================
用于 PDBbind 数据的预处理：蛋白质补全、配体加氢算电荷、tLeap组装。
已重构为函数式接口，彻底消除 os.chdir() 带来的路径隐患。
"""

import os
import subprocess
import sys
import re
from pdbfixer import PDBFixer
from openmm.app import PDBFile

def run_command(cmd, description, workdir=None):
    """
    通用函数：执行 Shell 命令并带有简单的错误检查。
    引入 cwd 控制，保证即使不 os.chdir，临时碎文件也落入 workdir。
    """
    print(f"--- [正在执行] {description} ---")
    print(f"CMD: {cmd}")
    try:
        result = subprocess.run(
            cmd, 
            shell=True, 
            check=True, 
            stdout=subprocess.PIPE, 
            stderr=subprocess.PIPE, 
            text=True,
            cwd=workdir  # 关键修改：控制子进程的执行目录
        )
        print(f"--- [成功] {description} ---\n")
    except subprocess.CalledProcessError as e:
        print(f"!!! [错误] {description} 失败 !!!")
        print(f"错误信息:\n{e.stderr}")
        sys.exit(1)

def calculate_net_charge(mol2_file, workdir):
    """自动计算配体净电荷"""
    print(f"--- [计算] 正在自动计算 {os.path.basename(mol2_file)} 的净电荷... ---")
    cmd = f"obabel -i mol2 \"{mol2_file}\" -o smi"
    try:
        result = subprocess.check_output(cmd, shell=True, text=True, cwd=workdir)
    except subprocess.CalledProcessError as e:
        print(f"无法转换 SMILES: {e.stderr}")
        sys.exit(1)

    if not result.strip():
        print("!!! [错误] 无法获取 SMILES 字符串，请检查输入的配体文件是否合法或为空。 !!!")
        sys.exit(1)

    smiles = result.strip().split()[0]
    net_charge = 0
    pattern = re.compile(r"\[(.*?)\]")
    matches = pattern.findall(smiles)

    for content in matches:
        if "+" in content:
            digits = re.findall(r"\+(\d+)", content)
            net_charge += int(digits[0]) if digits else content.count("+")
        if "-" in content:
            digits = re.findall(r"\-(\d+)", content)
            net_charge -= int(digits[0]) if digits else content.count("-")

    print(f"    >>> 自动检测到的配体净电荷: {net_charge}")
    return net_charge

def prep_ligand(ligand_path, workdir, prefix="system"):
    """
    1. OpenBabel 加氢
    2. 算电荷
    3. Antechamber 生成参数
    4. Parmchk2 检查参数
    """
    ext = os.path.splitext(ligand_path)[1].lower()
    input_format = ext.lstrip('.') # 自动获取后缀 (mol2, sdf 等)
    
    # 定义带有前缀的绝对路径
    ligand_h = os.path.join(workdir, f"{prefix}_lig_H.mol2")
    ligand_gaff = os.path.join(workdir, f"{prefix}_lig.gaff2.mol2")
    ligand_frcmod = os.path.join(workdir, f"{prefix}_lig.frcmod")

    # 1. OpenBabel 加氢 (pH 7.4)
    cmd_obabel = f"obabel -i {input_format} \"{ligand_path}\" -o mol2 -O \"{ligand_h}\" -h -p 7.4"
    run_command(cmd_obabel, "OpenBabel 配体加氢", workdir)

    # 2. calculate_net_charge 计算电荷
    net_charge = calculate_net_charge(ligand_h, workdir)

    # 3. Antechamber 生成参数 (气相电荷，GAFF2)
    cmd_antechamber = (
        f"antechamber -i \"{ligand_h}\" -fi mol2 -o \"{ligand_gaff}\" -fo mol2 "
        f"-c gas -s 2 -at gaff2 -nc {net_charge} -rn MOL"
    )
    run_command(cmd_antechamber, "Antechamber 生成电荷与参数", workdir)

    # 4. Parmchk2 生成 frcmod
    cmd_parmchk = f"parmchk2 -i \"{ligand_gaff}\" -f mol2 -o \"{ligand_frcmod}\""
    run_command(cmd_parmchk, "Parmchk2 生成补充参数", workdir)

    return ligand_gaff, ligand_frcmod

def fix_protein_with_pdbfixer(input_pdb, output_pdb):
    """PDBFixer 修复缺失原子"""
    print(f"--- [PDBFixer] 修复蛋白质结构: {os.path.basename(input_pdb)} ---")
    try:
        fixer = PDBFixer(filename=input_pdb)
        fixer.findMissingResidues()
        fixer.findMissingAtoms()
        fixer.addMissingAtoms() # 只补全重原子

        with open(output_pdb, 'w') as f:
            PDBFile.writeFile(fixer.topology, fixer.positions, f, keepIds=True)
    except Exception as e:
        print(f"!!! [PDBFixer] 失败: {e}")
        sys.exit(1)

def prep_protein(protein_path, workdir, prefix="system"):
    """
    对应文档第二阶段：蛋白质处理 (PDBFixer -> Pdb4amber -> PDB2PQR)
    """
    protein_fixed = os.path.join(workdir, f"{prefix}_prot_fixed.pdb")
    protein_clean = os.path.join(workdir, f"{prefix}_prot_clean.pdb")
    protein_processed = os.path.join(workdir, f"{prefix}_prot_processed.pdb")
    
    # 1. PDBFixer
    fix_protein_with_pdbfixer(protein_path, protein_fixed)
    
    # 2. Pdb4amber 清洗
    cmd_pdb4amber = f"pdb4amber -i \"{protein_fixed}\" -o \"{protein_clean}\" -y -d"
    run_command(cmd_pdb4amber, "Pdb4amber 清洗蛋白质结构", workdir)
    
    # 3. PDB2PQR 质子化 (pH 7.4)
    cmd_pdb2pqr = (
        f"pdb2pqr \"{protein_clean}\" \"{protein_processed}\" "
        f"--ffout AMBER --with-ph=7.4 --noopt"
    )
    run_command(cmd_pdb2pqr, "PDB2PQR 蛋白质质子化处理", workdir)

    return protein_processed

def run_tleap_assembly(protein_processed, ligand_gaff, ligand_frcmod, workdir, prefix="system"):
    """
    系统组装: 生成 build.in 并运行 tleap (生成无水无离子的干复合物)
    """
    tleap_input = os.path.join(workdir, f"{prefix}_build.in")
    prmtop_out = os.path.join(workdir, f"{prefix}.prmtop")
    inpcrd_out = os.path.join(workdir, f"{prefix}.inpcrd")
    dry_pdb_out = os.path.join(workdir, f"{prefix}_dry.pdb")
    
    # 使用原始绝对路径写入 leap 脚本
    tleap_content = f"""
source leaprc.protein.ff14SB
source leaprc.gaff2

loadamberparams {ligand_frcmod}
LIG = loadmol2 {ligand_gaff}
REC = loadpdb {protein_processed}

complex = combine {{REC LIG}}
check complex

saveamberparm complex {prmtop_out} {inpcrd_out}
savepdb complex {dry_pdb_out}
quit
"""
    
    with open(tleap_input, "w") as f:
        f.write(tleap_content)
    
    print(f"--- [已生成] {tleap_input} ---")

    cmd_tleap = f"tleap -f \"{tleap_input}\""
    run_command(cmd_tleap, "运行 tLeap 进行系统组装", workdir)
    
    return prmtop_out, dry_pdb_out

def run_amber_prep(protein_path, ligand_path, workdir, prefix="system"):
    """
    为主控脚本 (run_pipeline) 暴露的核心对接接口。
    """
    # 获取输入文件的绝对路径，保障绝对安全
    prot_abs = os.path.abspath(protein_path)
    lig_abs = os.path.abspath(ligand_path)
    workdir_abs = os.path.abspath(workdir)

    # 1. 执行配体流程
    final_ligand, final_frcmod = prep_ligand(lig_abs, workdir_abs, prefix)
    
    # 2. 执行蛋白流程
    final_protein = prep_protein(prot_abs, workdir_abs, prefix)
    
    # 3. 组装复合物
    final_prmtop, final_dry_pdb = run_tleap_assembly(
        final_protein, final_ligand, final_frcmod, workdir_abs, prefix
    )

    # 4. 终极清理 (清理 antechamber、pdb2pqr 等产生的碎片，但保留了排错用的必要体系文件)
    print("\n--- [清理] 正在清理 AMBER 临时碎片文件 ---")
    keep_extensions = {".prmtop", ".inpcrd", "_dry.pdb", "_lig.gaff2.mol2", "_lig.frcmod", "_prot_processed.pdb"}
    
    for item in os.listdir(workdir_abs):
        item_path = os.path.join(workdir_abs, item)
        if os.path.isfile(item_path):
            # 如果不是我们想要保留的核心文件，直接删除
            if not any(item.endswith(ext) for ext in keep_extensions):
                os.remove(item_path)
        elif os.path.isdir(item_path):
            import shutil
            shutil.rmtree(item_path)

    print(f"\n=== AMBER 体系准备大功告成！ ===")
    print(f"核心拓扑已生成: {final_prmtop}")
    print(f"干复合物已生成: {final_dry_pdb}")
    
    return final_prmtop, final_dry_pdb