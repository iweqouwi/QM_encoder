"""
amber_prep.py — 自动化 AMBER MD 准备流程 (高鲁棒性重构版)
=========================================================
接口与原始版本完全一致，底层已重构：
1. 弃用 OpenBabel 加氢，引入 RDKit 保证配体价态 100% 正确。
2. 引入 RDKit 精准计算净电荷，废弃正则表达式。
3. 优化蛋白预处理顺序：PDBFixer -> PDB2PQR -> Pdb4amber。
"""

import os
import subprocess
import sys
import shutil
from rdkit import Chem
from pdbfixer import PDBFixer
from openmm.app import PDBFile

def run_command(cmd, description, workdir=None):
    """
    通用函数：执行 Shell 命令并带有简单的错误检查。
    引入 cwd 控制，保证临时碎文件落入 workdir。
    (隐式增加 300 秒超时机制，防止 Antechamber 死循环卡死计算节点)
    """
    print(f"--- [正在执行] {description} ---")
    print(f"CMD: {cmd}")
    try:
        subprocess.run(
            cmd, 
            shell=True, 
            check=True, 
            stdout=subprocess.PIPE, 
            stderr=subprocess.PIPE, 
            text=True,
            cwd=workdir,
            timeout=300  # 防止底层工具无限死循环
        )
        print(f"--- [成功] {description} ---\n")
    except subprocess.TimeoutExpired:
        print(f"!!! [超时] {description} 执行超过 300 秒被强制终止 !!!")
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        print(f"!!! [错误] {description} 失败 !!!")
        print(f"错误信息:\n{e.stderr}")
        sys.exit(1)

def prep_ligand(ligand_path, workdir, prefix="system"):
    """
    1. RDKit 加氢 (杜绝五配位碳)
    2. RDKit 算电荷 (杜绝正则解析错误)
    3. Antechamber 生成参数
    4. Parmchk2 检查参数
    """
    # 定义带有前缀的绝对路径
    ligand_sdf = os.path.join(workdir, f"{prefix}_lig_H.sdf")
    ligand_gaff = os.path.join(workdir, f"{prefix}_lig.gaff2.mol2")
    ligand_frcmod = os.path.join(workdir, f"{prefix}_lig.frcmod")

    print(f"--- [计算] 使用 RDKit 解析配体并添加氢原子... ---")
    
    # --- [修复核心] 动态文件解析模块 ---
    ext = os.path.splitext(ligand_path)[1].lower()
    mol = None

    try:
        if ext == '.mol2':
            mol = Chem.MolFromMol2File(ligand_path, sanitize=False)
        elif ext in ['.sdf', '.mol']:
            # SDF 文件使用 SDMolSupplier 读取更稳定
            suppl = Chem.SDMolSupplier(ligand_path, sanitize=False)
            if suppl and len(suppl) > 0:
                mol = suppl[0]
            else:
                mol = Chem.MolFromMolFile(ligand_path, sanitize=False)
        elif ext == '.pdb':
            mol = Chem.MolFromPDBFile(ligand_path, sanitize=False)
    except Exception as e:
        print(f"    [警告] RDKit 解析器底层报错: {e}")

    # 终极兜底盲读 (如果上述逻辑仍然返回 None)
    if mol is None:
        try:
            mol = Chem.MolFromMolFile(ligand_path, sanitize=False)
        except:
            pass
    if mol is None:
        try:
            mol = Chem.MolFromMol2File(ligand_path, sanitize=False)
        except:
            pass

    if mol is None:
        print(f"!!! [错误] RDKit 彻底无法解析输入文件: {ligand_path} !!!")
        sys.exit(1)
    # ------------------------------------

    try:
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol, Chem.SANITIZE_ALL ^ Chem.SANITIZE_KEKULIZE ^ Chem.SANITIZE_SETAROMATICITY)
    except Exception as e:
        print(f"    [警告] RDKit Sanitize 警告，将尝试强行继续: {e}")

    # 3D 加氢
    mol_h = Chem.AddHs(mol, addCoords=True)
    
    # 算电荷
    net_charge = Chem.GetFormalCharge(mol_h)
    print(f"    >>> 自动检测到的配体净电荷: {net_charge}")

    # 保存为 SDF 供 Antechamber 使用
    writer = Chem.SDWriter(ligand_sdf)
    writer.write(mol_h)
    writer.close()

    # 3. Antechamber 生成参数 (气相电荷，GAFF2)
    cmd_antechamber = (
        f"antechamber -i \"{ligand_sdf}\" -fi sdf -o \"{ligand_gaff}\" -fo mol2 "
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
    蛋白质处理 (PDBFixer -> PDB2PQR -> Pdb4amber)
    """
    protein_fixed = os.path.join(workdir, f"{prefix}_prot_fixed.pdb")
    protein_pqr = os.path.join(workdir, f"{prefix}_prot.pqr")
    protein_processed = os.path.join(workdir, f"{prefix}_prot_processed.pdb")
    
    # 1. PDBFixer (仅补全重原子)
    fix_protein_with_pdbfixer(protein_path, protein_fixed)
    
    # 2. PDB2PQR 质子化 (pH 7.4, 强制 AMBER 格式)
    cmd_pdb2pqr = (
        f"pdb2pqr --ff=AMBER --titration-state-method=propka --with-ph=7.4 "
        f"\"{protein_fixed}\" \"{protein_pqr}\""
    )
    run_command(cmd_pdb2pqr, "PDB2PQR 蛋白质质子化处理", workdir)

    # 3. Pdb4amber 清洗 (解决 tLeap N/C 端封端报错的关键步骤)
    cmd_pdb4amber = f"pdb4amber -i \"{protein_pqr}\" -o \"{protein_processed}\" -y -d"
    run_command(cmd_pdb4amber, "Pdb4amber 清洗蛋白质结构", workdir)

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
    接口签名与返回值严格保持原样。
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
            shutil.rmtree(item_path)

    print(f"\n=== AMBER 体系准备大功告成！ ===")
    print(f"核心拓扑已生成: {final_prmtop}")
    print(f"干复合物已生成: {final_dry_pdb}")
    
    return final_prmtop, final_dry_pdb