"""
QM/MM 量子环境编码器 — 预训练入口脚本（无 Hydra，传统实例化）

设计目标：
  - 直接解析 YAML 配置，不依赖 Hydra/OmegaConf 魔法注入
  - 单机多卡 DDP（torch.multiprocessing.spawn）
  - 支持多套模型后端，通过 YAML model.backend 字段切换：
      "painn_single"    → PaiNNSingleEncoder（单步 ContinuousFilter 读出）
      "painn_iterative" → PaiNNIterativeEncoder（多层迭代精化解码器）
      "e3nn"            → QMEnvironmentEncoder（高精度 E3 等变架构）
      "deepdft_painn"   → DeepDFTPainnModel（DeepDFT 基线，无 MM 感知）
"""

import os
import sys
import math
import argparse
import yaml
import subprocess  # <--- 新增：用于调用 nvidia-smi
from functools import partial

# 确保项目根目录在 Python 路径中，以便 src.* 包导入正常工作
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import torch.multiprocessing as mp
from torch.distributed import init_process_group, destroy_process_group

# ── 项目内部模块导入 ─────────────────────────────────────────────────────────
from src.data.graph_construction import GraphConstructor
from src.data.dataset import DensityDatamodule
from src.models.painn import PaiNNSingleEncoder, PaiNNIterativeEncoder
from src.models.e3 import QMEnvironmentEncoder
from src.models.deepdft_painn import DeepDFTPainnModel
from src.models.loss import IGMHMultiTaskLoss
from src.trainer import Trainer
from src.models.scheduler import PowerDecayScheduler


# =============================================================================
# 辅助函数：自动检测空闲 GPU (优先选择空余显存最大的)
# =============================================================================
def get_free_gpus(num_required: int, max_memory_usage: int = 2048) -> list:
    """
    使用 nvidia-smi 查询空闲 GPU，并按照空余显存从大到小优先选择。
    
    Args:
        num_required: 需要的 GPU 数量
        max_memory_usage: 判定为"空闲"的显存占用上限（单位：MB）
        
    Returns:
        包含物理 GPU 索引的字符串列表
    """
    try:
        # 增加 memory.free 的查询
        smi_output = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,memory.used,memory.free', '--format=csv,nounits,noheader'],
            encoding='utf-8'
        )
        
        available_gpus = []
        for line in smi_output.strip().split('\n'):
            if not line.strip():
                continue
                
            # 解析：索引, 已用显存, 空闲显存
            idx, mem_used, mem_free = [x.strip() for x in line.split(',')]
            
            # 筛选符合"空闲"标准的 GPU
            if int(mem_used) < max_memory_usage:
                available_gpus.append({
                    'index': idx,
                    'free_mem': int(mem_free)
                })
        
        # 核心修改：根据空闲显存 (free_mem) 进行降序排序 (从大到小)
        available_gpus.sort(key=lambda x: x['free_mem'], reverse=True)
        
        if len(available_gpus) < num_required:
            found_indices = [g['index'] for g in available_gpus]
            raise RuntimeError(
                f"需要 {num_required} 张空闲 GPU，但只找到 {len(available_gpus)} 张符合条件 (<{max_memory_usage}MB) "
                f"的 GPU。空闲列表: {found_indices}"
            )
        
        # 截取前 num_required 个显存最大的 GPU 的索引
        selected_gpus = [g['index'] for g in available_gpus[:num_required]]
        
        return selected_gpus
        
    except Exception as e:
        raise RuntimeError(f"检测空闲 GPU 失败，请检查 nvidia-smi 是否可用: {e}")


# =============================================================================
# 模型工厂：根据 backend 字段实例化对应模型
# =============================================================================

def build_model(cfg: dict, cutoff: float) -> torch.nn.Module:
    """
    根据 cfg["model"]["backend"] 实例化对应模型。
    """
    m = cfg["model"]
    backend = m.get("backend", "painn_single").lower()

    if backend == "painn_single":
        p = m["painn_single"]
        dist_emb = p.get("distance_embedding_size") or None
        d_rbf    = p.get("D_rbf") or None

        model = PaiNNSingleEncoder(
            num_interactions        = p["num_interactions"],
            hidden_size             = p["hidden_size"],
            cutoff                  = cutoff,
            distance_embedding_size = dist_emb,
            D_rbf                   = d_rbf,
            num_heads               = p.get("num_heads", 4),
            mm_eps                  = p.get("mm_eps", 1e-8),
        )

    elif backend == "painn_iterative":
        p = m.get("painn_iterative", {})
        dist_emb = p.get("distance_embedding_size") or None

        model = PaiNNIterativeEncoder(
            num_interactions        = p.get("num_interactions", 3),
            num_decoder_layers      = p.get("num_decoder_layers") or None,
            hidden_size             = p.get("hidden_size", 128),
            cutoff                  = cutoff,
            distance_embedding_size = dist_emb,
            num_heads               = p.get("num_heads", 4),
            mm_eps                  = p.get("mm_eps", 1e-8),
            output_bias_init        = p.get("output_bias_init", -6.10),
        )

    elif backend == "e3nn":
        e = m["e3nn"]
        model = QMEnvironmentEncoder(
            num_interactions = e["num_interactions"],
            mul              = e["mul"],
            lmax             = e["lmax"],
            cutoff           = cutoff,
            D_s              = e["D_s"],
            D_v              = e["D_v"],
            D_rbf            = e["D_rbf"],
        )
        _init_output_bias(model, -6.10)

    elif backend == "deepdft_painn":
        p = m.get("deepdft_painn", {})
        dist_emb = p.get("distance_embedding_size") or None
        model = DeepDFTPainnModel(
            num_interactions        = p.get("num_interactions", 3),
            hidden_size             = p.get("hidden_size", 128),
            cutoff                  = cutoff,
            distance_embedding_size = dist_emb,
            output_bias_init        = p.get("output_bias_init", -6.10),
            mm_eps                  = p.get("mm_eps", 1e-8),
        )

    else:
        raise ValueError(f"未知的模型后端 backend='{backend}'")

    return model


def _init_output_bias(model: torch.nn.Module, bias_value: float) -> None:
    for module in model.modules():
        if (
            isinstance(module, torch.nn.Linear)
            and module.out_features == 1
            and module.bias is not None
        ):
            torch.nn.init.constant_(module.bias, bias_value)


# =============================================================================
# 单进程训练函数（每张 GPU 独立运行一份）
# =============================================================================

def train_worker(rank: int, cfg: dict, env: dict):
    # rank 此时为逻辑序号（0 到 nprocs-1），受 CUDA_VISIBLE_DEVICES 限制，它将自动映射到对应物理卡
    global_rank = env["group_rank"] * cfg["nprocs"] + rank

    torch.manual_seed(cfg["seed"] + global_rank)
    np.random.seed(cfg["seed"] + global_rank)

    init_process_group(
        backend="nccl",
        init_method="env://",
        rank=global_rank,
        world_size=env["world_size"],
    )
    torch.cuda.set_device(rank)   # 强制当前进程仅使用被分配的那张显卡（逻辑卡）

    print(f"[Rank {global_rank}/{env['world_size']}] 初始化完成，使用逻辑 GPU cuda:{rank}")

    graph_constructor_factory = partial(
        GraphConstructor,
        cutoff=cfg["graph"]["cutoff"],
    )

    d = cfg["data"]
    datamodule = DensityDatamodule(
        data_root          = d["data_root"],
        graph_constructor  = graph_constructor_factory,
        train_probes       = d["train_probes"],
        val_probes         = d["val_probes"],
        test_probes        = d.get("test_probes", d["val_probes"]),
        batch_size         = d["batch_size"],
        train_workers      = d["train_workers"],
        val_workers        = d["val_workers"],
        pin_memory         = d.get("pin_memory", False),
        val_frac           = d["val_frac"],
        split_file         = d.get("split_file", None),
    )

    model = build_model(cfg, cutoff=cfg["graph"]["cutoff"])

    if global_rank == 0:
        backend = cfg["model"].get("backend", "painn_single").lower()
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"模型后端：{backend.upper()}  |  参数量：{n_params:,} ({n_params / 1e6:.2f}M)")

    l = cfg["loss"]

    # ── 损失函数：IGMHMultiTaskLoss ──────────────────────────────────────────
    # 四分项多任务损失 + 同方差不确定性自适应加权 + 课程学习调度。
    # 从 YAML loss 节读取全部超参数；缺省值对应纯密度训练的安全退化。
    criterion = IGMHMultiTaskLoss(
        eps            = l.get("eps",            1e-8),
        huber_delta    = l.get("huber_delta",    1.0),
        k_tanh         = l.get("k_tanh",         30.0),
        alpha_dir      = l.get("alpha_dir",      0.1),
        rho_min        = l.get("rho_min",        0.000675),
        rho_max        = l.get("rho_max",        1.012),
        dg_threshold   = l.get("dg_threshold",   0.0638),
        dg_safe_margin = l.get("dg_safe_margin", 0.0638),
        phase1_end     = l.get("phase1_end",     5000),
        phase2_end     = l.get("phase2_end",     15000),
        sto_h5_path    = l.get("sto_h5_path",    None),
        # 👇 【调试】读取固定权重配置
        w_rho          = l.get("w_rho"),
        w_color        = l.get("w_color"),
        w_grad         = l.get("w_grad"),
        w_igmh         = l.get("w_igmh"),
    )

    # 梯度联合监督开关：启用后 Trainer 通过 autograd 计算 ∇log(ρ̂)，
    # 供 L_∇ρ 和 L_IGMH 使用。显存占用增加约 30~50%。
    compute_probe_grad = l.get("compute_probe_grad", False)

    if global_rank == 0:
        print(f"损失函数：{criterion}")
        if compute_probe_grad:
            print("  ↳ 已启用探针坐标梯度监督，训练显存占用将增加约 30~50%")
        if criterion.promolecular is not None:
            print(f"  ↳ IGMH ProMolecularField 已加载 STO 参数")

    o = cfg["optimizer"]
    all_params = list(model.parameters()) + list(criterion.parameters())
    optimizer = torch.optim.AdamW(
        all_params,
        lr           = o["lr"],
        weight_decay = o.get("weight_decay", 0.0),
        betas        = tuple(o.get("betas", [0.9, 0.999])),
        eps          = o.get("eps", 1e-8),
    )
    scheduler_config = cfg.get("scheduler", {}) 
    scheduler = PowerDecayScheduler(optimizer, 
        alpha=scheduler_config.get("alpha"), 
        beta=scheduler_config.get("beta")
    )

    # ── 激活检查点 / OOM 防护阈值 ──────────────────────────────────────────────
    # 从 YAML memory 节读取；若缺省则沿用 Trainer 默认值（120 QM / 600 MM）。
    mem_cfg = cfg.get("memory", {})
    ckpt_atom_thresh = mem_cfg.get("checkpoint_atom_threshold")
    ckpt_mm_thresh   = mem_cfg.get("checkpoint_mm_threshold")

    trainer = Trainer(
        model                      = model,
        optimizer                  = optimizer,
        scheduler                  = scheduler,
        criterion                  = criterion,
        log_dir                    = cfg["log_dir"],
        gpu_id                     = rank,
        global_rank                = global_rank,
        load_checkpoint_path       = cfg.get("checkpoint_path", None),
        log_steps                  = cfg.get("log_steps", 50),
        compute_probe_grad         = compute_probe_grad,        # 梯度联合监督开关
        checkpoint_atom_threshold  = ckpt_atom_thresh,          # QM 原子数触发激活检查点的阈值
        checkpoint_mm_threshold    = ckpt_mm_thresh,            # MM 原子数触发激活检查点的阈值
    )

    train_dl = datamodule.train_dataloader()
    val_dl   = datamodule.val_dataloader()

    if global_rank == 0:
        print(f"训练集大小：{len(datamodule.train_set)} 样本")
        print(f"验证集大小：{len(datamodule.val_set)} 样本")
        print(f"目标训练步数：{cfg['steps']:,}")
        print("开始训练...")

    trainer.fit(
        train_dl = train_dl,
        valid_dl = val_dl,
        steps    = cfg["steps"],
    )

    destroy_process_group()


# =============================================================================
# 主进程入口
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="QMEnvironmentEncoder 预训练（无 Hydra）")
    parser.add_argument("--config", "-c", type=str, default="configs/train_painn_config.yaml", help="YAML 配置文件路径")
    parser.add_argument("--checkpoint", type=str, default=None, help="断点续训：覆盖 YAML 中的 checkpoint_path 字段")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.checkpoint is not None:
        cfg["checkpoint_path"] = args.checkpoint

    # ── 自动分配空闲 GPU ──────────────────────────────────────────────────────
    num_required_gpus = cfg.get("nprocs", 1)
    print(f"[*] 正在自动检测并分配 {num_required_gpus} 张空闲 GPU...")
    free_gpus = get_free_gpus(num_required_gpus, max_memory_usage=cfg["gpu_memory_threshold_mb"])
    
    # 将找到的物理 GPU 通过环境变量暴露给 PyTorch 进程
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(free_gpus)
    print(f"[*] 已分配物理 GPU 编号: {free_gpus} (在代码中将被逻辑映射为 cuda:0 ~ cuda:{num_required_gpus-1})")

    # ── 构建 DDP 通信环境字典 ─────────────────────────────────────────────────
    env = {
        "master_addr": "localhost",
        "master_port": str(cfg.get("master_port", 29500)),
        "world_size":  cfg.get("nnodes", 1) * cfg["nprocs"],
        "group_rank":  int(os.environ.get("SLURM_NODEID", "0")),
    }

    os.environ["MASTER_ADDR"] = env["master_addr"]
    os.environ["MASTER_PORT"] = env["master_port"]
    os.environ["WORLD_SIZE"]  = str(env["world_size"])

    backend = cfg["model"].get("backend", "painn_single").upper()
    print(f"配置文件：{args.config}")
    print(f"数据路径：{cfg['data']['data_root']}")
    print(f"模型后端：{backend}")

    mp.spawn(
        fn      = train_worker,
        args    = (cfg, env),
        nprocs  = cfg["nprocs"],
        join    = True,
    )

    print("训练完成。")


if __name__ == "__main__":
    main()