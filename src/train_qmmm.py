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
from src.models.loss import LogMSELoss, DensityGradLoss
from src.trainer import Trainer
from src.models.scheduler import PowerDecayScheduler


# =============================================================================
# 辅助函数：自动检测空闲 GPU
# =============================================================================
def get_free_gpus(num_required: int, max_memory_usage: int = 2048) -> list:
    """
    使用 nvidia-smi 查询空闲 GPU。
    
    Args:
        num_required: 需要的 GPU 数量
        max_memory_usage: 判定为"空闲"的显存占用上限（单位：MB）
        
    Returns:
        包含物理 GPU 索引的字符串列表
    """
    try:
        # 获取所有 GPU 的索引和显存使用情况
        smi_output = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,nounits,noheader'],
            encoding='utf-8'
        )
        free_gpus = []
        for line in smi_output.strip().split('\n'):
            idx, mem = line.split(',')
            if int(mem.strip()) < max_memory_usage:
                free_gpus.append(idx.strip())
        
        if len(free_gpus) < num_required:
            raise RuntimeError(
                f"需要 {num_required} 张空闲 GPU，但只找到 {len(free_gpus)} 张符合条件 (<{max_memory_usage}MB) "
                f"的 GPU。空闲列表: {free_gpus}"
            )
        
        return free_gpus[:num_required]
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

    # ── 损失函数选择 ──────────────────────────────────────────────────────────
    # 若配置文件中出现 lambda_rho / lambda_mag / lambda_dir 字段，
    # 则使用新版联合训练损失 DensityGradLoss（支持密度 + 梯度双监督）；
    # 否则退化为旧版 LogMSELoss（向后兼容纯密度训练配置）。
    if "lambda_rho" in l:
        criterion = DensityGradLoss(
            eps         = l.get("eps",         1e-8),
            lambda_rho  = l.get("lambda_rho",  1.0),
            lambda_mag  = l.get("lambda_mag",  0.1),
            lambda_dir  = l.get("lambda_dir",  0.0),
            huber_delta = l.get("huber_delta", 1.0),
        )
        # 当 lambda_mag > 0 时，Trainer 需要通过 autograd 计算探针坐标梯度
        compute_probe_grad = l.get("lambda_mag", 0.0) > 0.0
    else:
        # 旧版配置兼容：使用 LogMSELoss
        criterion = LogMSELoss(
            eps        = l.get("eps",        1e-8),
            mse_weight = l.get("mse_weight", 0.0),
        )
        compute_probe_grad = False

    if global_rank == 0:
        print(f"损失函数：{criterion}")
        if compute_probe_grad:
            print("  ↳ 已启用探针坐标梯度监督（lambda_mag > 0），训练显存占用将增加约 30~50%")

    o = cfg["optimizer"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr           = o["lr"],
        weight_decay = o.get("weight_decay", 0.0),
        betas        = tuple(o.get("betas", [0.9, 0.999])),
        eps          = o.get("eps", 1e-8),
    )
    # 公式：lr_t = lr_0 × gamma^t，gamma = 0.1^(1/beta)
    # 物理意义：每经过 beta 步，学习率衰减到当前值的 10%
    # beta  = cfg["scheduler"]["beta"]
    # gamma = math.exp(math.log(0.1) / beta)
    # scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)
    scheduler = PowerDecayScheduler(optimizer, alpha=0.4, beta=100000)

    # ── 激活检查点 / OOM 防护阈值 ──────────────────────────────────────────────
    # 从 YAML memory 节读取；若缺省则沿用 Trainer 默认值（120 QM / 600 MM）。
    mem_cfg = cfg.get("memory", {})
    ckpt_atom_thresh = mem_cfg.get("checkpoint_atom_threshold", 120)
    ckpt_mm_thresh   = mem_cfg.get("checkpoint_mm_threshold",   600)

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