import os
import sys
import argparse
import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
from functools import partial
from torch.utils.data import DataLoader, Subset
import h5py

# 确保项目内部模块可以被导入
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data.dataset import DensityData, DensityGraphDataset
from src.data.collate import collate_list_of_dicts
from src.data.graph_construction import GraphConstructor
from src.train_qmmm import build_model  # 复用你 train_qmmm.py 中的模型构建工厂

def calculate_metrics(preds, targets):
    """计算统计学指标"""
    preds = np.concatenate([p.flatten() for p in preds])
    targets = np.concatenate([t.flatten() for t in targets])
    
    # 【核心修复】：过滤掉 Padding 区域。
    # 真实的电子密度由于数值精度，通常不会绝对等于 0。
    # 我们将 target < 1e-12 的点视为 Padding 点并剔除。
    valid_mask = targets > 1e-12
    
    valid_preds = preds[valid_mask]
    valid_targets = targets[valid_mask]

    print(f"\n[数据过滤] 剔除 Padding 前总点数: {len(targets)}")
    print(f"[数据过滤] 剔除 Padding 后有效点数: {len(valid_targets)}")
    
    # 打印前 10 个有效点做对比验证
    print("\n有效真实值 Targets[:10]:", valid_targets[:10].tolist())
    print("有效预测值 Preds[:10]:", valid_preds[:10].tolist())
    
    diff = valid_targets - valid_preds
    abs_diff = np.abs(diff)
    
    # 1. MAE
    mae = np.mean(abs_diff)
    
    # 2. RMSE
    rmse = np.sqrt(np.mean(diff ** 2))
    
    # 3. NMAPE
    target_sum = np.sum(np.abs(valid_targets))
    if target_sum == 0:
        nmape = 0.0
    else:
        nmape = np.sum(abs_diff) / target_sum * 100.0
        
    # 4. Pearson R
    pearson_r = np.corrcoef(valid_preds, valid_targets)[0, 1]
    
    return {
        "MAE": mae,
        "RMSE": rmse,
        "NMAPE (%)": nmape,
        "Pearson R": pearson_r
    }, valid_preds, valid_targets

def plot_results(preds, targets, save_path="evaluation_results.png"):
    """绘制可视化图表"""
    plt.figure(figsize=(14, 6))

    # 子图1：散点图 (预测值 vs 真实值)
    plt.subplot(1, 2, 1)
    # 为了防止点太多导致卡顿，最多随机采样10000个点画图
    if len(preds) > 10000:
        idx = np.random.choice(len(preds), 10000, replace=False)
        p_plot, t_plot = preds[idx], targets[idx]
    else:
        p_plot, t_plot = preds, targets

    plt.scatter(t_plot, p_plot, alpha=0.3, s=5, c='blue')
    
    # 画对角线 y=x
    min_val = min(np.min(t_plot), np.min(p_plot))
    max_val = max(np.max(t_plot), np.max(p_plot))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label="Ideal (y=x)")
    
    plt.xlabel("True Electron Density")
    plt.ylabel("Predicted Electron Density")
    plt.title("Predicted vs. True Density (Scatter)")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)

    # 子图2：误差分布直方图
    plt.subplot(1, 2, 2)
    errors = preds - targets
    plt.hist(errors, bins=100, color='coral', edgecolor='black', alpha=0.7)
    plt.axvline(0, color='red', linestyle='dashed', linewidth=2)
    plt.xlabel("Prediction Error (Pred - True)")
    plt.ylabel("Frequency")
    plt.title("Error Distribution")
    plt.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"\n[可视化] 图表已保存至: {save_path}")

def load_system_from_hdf5(data_dir, system_name, device='cpu'):
    """遍历 data_dir 寻找指定体系的 HDF5 数据并提取到指定设备"""
    # 获取所有的 .h5 文件
    h5_files = glob.glob(os.path.join(data_dir, "*.h5")) 
    
    for fpath in h5_files:
        with h5py.File(fpath, 'r', libver='latest') as hf:
            if system_name in hf:
                print(f"[*] 成功在 {os.path.basename(fpath)} 中命中体系: {system_name}")
                group = hf[system_name]
                
                # 读取分子结构数据
                qm_positions = torch.tensor(group['qm_positions'][:], device=device)
                qm_numbers = torch.tensor(group['qm_numbers'][:], device=device)
                
                # 读取点云坐标与真实(GT)物理场
                probe_xyz = torch.tensor(group['probe_xyz'][:], device=device)
                probe_target = torch.tensor(group['probe_target'][:], device=device)
                probe_grad = torch.tensor(group['probe_grad'][:], device=device)
                
                return qm_positions, qm_numbers, probe_xyz, probe_target, probe_grad
                
    raise ValueError(f"[!] 遍历了 {len(h5_files)} 个分片，未找到体系: {system_name}")

def main():
    parser = argparse.ArgumentParser(description="Evaluate QM/MM Density Encoder")
    parser.add_argument("--data_dir", type=str, default="/home/hk/project/qmmm_hdf5", help="包含 HDF5 文件的文件夹路径")
    parser.add_argument("--test_ratio", type=float, default=0.1, help="测试抽样比例 (0.0 到 1.0，默认 0.1 即 10%)")
    parser.add_argument("--config", type=str, default="/home/hk/project/QM_encoder/configs/train_painn_iterative_config.yaml", help="模型对应的 YAML 配置文件路径")
    parser.add_argument("--checkpoint", type=str, default="/home/hk/project/QM_encoder/results/painn_iterative_decoder/checkpoint.pt", help=".pt 权重文件路径")
    parser.add_argument("--batch_size", type=int, default=4, help="测试时的 Batch Size")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用的计算设备: {device}")

    # 1. 解析配置并加载模型结构
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    
    model = build_model(cfg, cutoff=cfg["graph"]["cutoff"])
    
    # 加载权重
    print(f"正在加载权重: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    if "model" in ckpt:
        model.load_state_dict(ckpt["model"])
    elif "state_dict" in ckpt: # 兼容旧版 lightning 格式
        model.load_state_dict({k.replace("network.", ""): v for k, v in ckpt["state_dict"].items()})
    else:
        model.load_state_dict(ckpt)
    
    model.to(device)
    model.eval()

    # 2. 数据集加载与按比例抽样
    # DensityData 自动支持传入目录并扫描当中的 .h5 文件
    full_dataset = DensityData(args.data_dir) 
    total_size = len(full_dataset)
    test_size = max(1, int(total_size * args.test_ratio))
    print(f"找到 {total_size} 个体系，按 {args.test_ratio*100}% 比例抽取 {test_size} 个体系进行测试...")

    # 随机打乱并截取子集
    indices = torch.randperm(total_size).tolist()
    test_indices = indices[:test_size]
    subset = Subset(full_dataset, test_indices)

    # 构建图提取器和数据加载器
    gc = GraphConstructor(cutoff=cfg["graph"]["cutoff"])
    test_graph_dataset = DensityGraphDataset(subset, gc)
    test_loader = DataLoader(
        test_graph_dataset, 
        batch_size=args.batch_size, 
        collate_fn=partial(collate_list_of_dicts, pin_memory=True)
    )

    # 3. 前向传播预测
    all_preds = []
    all_targets = []
    
    print("开始推理计算...")
    with torch.no_grad():
        for i, batch in enumerate(test_loader):
            # 将字典中张量移动到对应设备
            batch_to_device = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            
            # 模型输出的是 log 密度
            log_preds = model(batch_to_device)
            
            # 【关键】与 trainer.py _valid_epoch 保持一致的物理还原操作
            # 限制对数值上限防止 exp 爆炸，并还原为真实密度
            preds = torch.exp(torch.clamp(log_preds, max=0.0))
            
            # 提取真实标签
            targets = batch_to_device["probe_target"]
            
            all_preds.append(preds.cpu().numpy())
            all_targets.append(targets.cpu().numpy())
            
            if (i + 1) % 10 == 0:
                print(f"已处理 {i + 1} / {len(test_loader)} 个 Batches...")

    # 4. 计算指标与可视化
    print("计算统计学指标...")
    metrics, flat_preds, flat_targets = calculate_metrics(all_preds, all_targets)
    
    print("\n" + "="*40)
    print("           测试评估结果报告           ")
    print("="*40)
    for k, v in metrics.items():
        print(f"{k:>15} : {v:.6f}")
    print("="*40)

    plot_results(flat_preds, flat_targets)

if __name__ == "__main__":
    main()