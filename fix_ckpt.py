import torch

# 1. 填入你爆炸前保存的最后那个 checkpoint 的路径
ckpt_path = "/home/hk/project/QM_encoder/results/deepdft_painn_igmh/checkpoint.pt"

# 2. 加载 checkpoint
checkpoint = torch.load(ckpt_path, map_location="cpu")
print("修复前 criterion 的 log_var:", checkpoint["criterion"]["log_var"])

# 3. 手动重置它！把 4 个任务的不确定性全部重置为 0（代表 sigma=1.0）
checkpoint["criterion"]["log_var"] = torch.zeros(4)

# 4. 覆盖保存
fixed_path = ckpt_path.replace(".pt", "_fixed.pt")
torch.save(checkpoint, fixed_path)
print(f"修复完成！已保存为 {fixed_path}")