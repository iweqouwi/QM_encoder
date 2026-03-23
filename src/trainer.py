import os
from pathlib import Path
import logging
import time
import shutil

import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter
import numpy as np

from .models.painn import PaiNNSingleEncoder, PaiNNIterativeEncoder
from .models.deepdft_painn import DeepDFTPainnModel
from .utils import predictions as pred_utils

class Trainer:
    def __init__(
        self,
        model,
        optimizer,
        scheduler,
        criterion,
        log_dir: str,
        gpu_id: int,
        global_rank: int,
        load_checkpoint_path=None,
        log_steps=50,
    ):
        self.local_rank = gpu_id
        self.global_rank = global_rank
        self.model = model.to(self.local_rank)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.criterion = criterion

        self.start_epoch = 0
        self.step = 0
        self.best_nmape = float("inf")

        if load_checkpoint_path is not None:
            assert Path(load_checkpoint_path).exists(), f"file {load_checkpoint_path} does not exist"
            print(f"Loading checkpoint {load_checkpoint_path}")
            self._load_checkpoint(load_checkpoint_path)

        self.log_dir = Path(log_dir)
        
        # add slurm job to log directory (if using slurm)
        if "SLURM_JOB_ID" in os.environ:
            job_id = os.environ["SLURM_JOB_ID"]
            if "SLURM_ARRAY_TASK_ID" in os.environ:
                job_id += '_' + os.environ['SLURM_ARRAY_TASK_ID']
            self.log_dir = self.log_dir / job_id

        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_steps = log_steps
        self.checkpoint_path = self.log_dir / "checkpoint.pt"

        if self.local_rank == 0 and self.global_rank == 0:
            # setup tensorboard and print logging
            self.tensorboard = SummaryWriter(self.log_dir)
            logging.basicConfig(
                level=logging.DEBUG,
                format="%(asctime)s [%(levelname)-5.5s]  %(message)s",
                handlers=[logging.FileHandler(self.log_dir / "log.txt"), logging.StreamHandler()],
            )

        self.model = DDP(self.model, device_ids=[self.local_rank])

    def _load_checkpoint(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=f"cuda:{self.local_rank}")
        if "pytorch-lightning_version" in checkpoint: return self._load_checkpoint_legacy(checkpoint)
        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        # 注意：学习率调度器的状态通常包含当前的 step 计数器，这对于正确恢复训练非常重要，尤其是当使用基于 step 的调度器时（如线性 warmup）。如果不恢复调度器状态，可能会导致学习率突然变化，影响训练稳定性和收敛。
        self.scheduler.load_state_dict(checkpoint["scheduler"])
        self.start_epoch = checkpoint["epoch"]
        self.step = checkpoint["step"]

    def _load_checkpoint_legacy(self, checkpoint):
        # loads old lightning checkpoints
        self.model.load_state_dict({k.replace("network.", ""): v for k, v in checkpoint["state_dict"].items()})
        self.optimizer.load_state_dict(checkpoint["optimizer_states"][0])
        self.scheduler.load_state_dict(checkpoint["lr_schedulers"][0])
        self.start_epoch = checkpoint["epoch"]
        self.step = checkpoint["global_step"]

    def _save_checkpoint(self, epoch):
        checkpoint = {
            "epoch": epoch,
            "step": self.step,
            "model": self.model.module.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "best_nmape": self.best_nmape,
        }
        torch.save(checkpoint, self.checkpoint_path)

    def _train_epoch(self):
        for batch in self.train_dl:
            batch = self._to_device(batch)
            output = self.model(batch)
            if torch.isnan(batch["probe_target"]).any():
                print("警报：探针标签有 NaN！")
            output = self.model(batch)

            # 🚨 终极拦截！一旦发现输出有 NaN，立刻保存这个“毒药” Batch
            # if torch.isnan(output).any():
            #     print(f"\n[致命错误] Step {self.step}: 模型针对当前 Batch 输出了 NaN！")
                
            #     # 1. 保存这个作恶的 batch 数据到本地，方便我们稍后离线加载研究
            #     torch.save(batch, "poisonous_batch.pt")
            #     print("已将导致 NaN 的 batch 数据保存为 poisonous_batch.pt")
                
            #     # 2. 强行中断训练，拿着数据去分析
            #     raise RuntimeError("前向传播输出 NaN，抓获毒药 Batch！")
            # (关键！！) 从字典中单独把真实的标签 batch["probe_target"] 拿出来，和预测值一起算 Loss
            loss = self.criterion(output, batch["probe_target"])
            self.optimizer.zero_grad()

            # 【NaN 防护】检测 loss 是否异常。DDP 场景下必须 all-reduce 同步决策：若任一卡出现 NaN，所有卡一致跳过本 batch，
            # 防止部分卡调用 backward() 而另一卡 continue 导致 NCCL 通信挂起。
            _nan_flag = torch.tensor(
                1.0 if (torch.isnan(loss) or torch.isinf(loss)) else 0.0,
                device=self.local_rank,
            )
            torch.distributed.all_reduce(_nan_flag, op=torch.distributed.ReduceOp.MAX)
            if _nan_flag.item() > 0.0:
                if self.local_rank == 0 and self.global_rank == 0:
                    logging.warning(
                        f"step: {self.step + 1} 检测到 NaN/Inf loss，"
                        f"已跳过本 batch（梯度已清零，参数不更新）"
                    )
                continue

            # 1. 先反向传播，计算出所有参数的梯度
            loss.backward()
            
            # 2. 然后对计算出的梯度进行裁剪，同时用一个变量接收算出来的全局梯度范数
            # 【新增修复：梯度裁剪防御】防止初期等变网络权重爆炸导致 NaN
            total_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
            
            # 3. 最后根据裁剪后的梯度更新模型权重
            self.optimizer.step()
            self.scheduler.step()
            
            self.step += 1

            if self.local_rank == 0 and self.global_rank == 0:
                # logging/checkpointing on rank 0 (otherwise would repeat on each node)
                if self.step % self.log_steps == 0:
                    last_lr = self.optimizer.param_groups[-1]['lr']
                    logging.info(f"step: {self.step} train/loss: {loss.item():.6f} grad_norm: {total_norm.item():.4f} lr: {last_lr:.6f}")
                    
                    # 打印刚才保存下来的 total_norm 到 TensorBoard
                    self.tensorboard.add_scalar("train/grad_norm", total_norm, global_step=self.step)
                    self.tensorboard.add_scalar("train/loss", loss.item(), global_step=self.step)
                    self.tensorboard.add_scalar("lr", last_lr, global_step=self.step)
                    self.tensorboard.flush()


    def _to_device(self, batch):
        # Moves batch (dict of tensors) to proper device
        return {
            k: v.to(self.local_rank) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }

    @torch.no_grad()
    def _valid_epoch(self):
        total_nmape, total_count = 0.0, 0
        # 【多卡修复】绕过 DDP wrapper 直接调用底层模型：
        # 验证时无需梯度同步，用 .module 避免触发 DDP reducer 钩子，
        # 防止 forward-without-backward 在某些 PyTorch 版本下污染下一轮训练状态。
        _infer_model = self.model.module if hasattr(self.model, "module") else self.model

        for batch in self.valid_dl:
            batch = self._to_device(batch)
            log_preds = _infer_model(batch)

            log_preds = torch.clamp(log_preds, max=0.0)
            preds = torch.exp(log_preds) # 将 log(ρ) 转换回物理空间的 ρ 进行评估

            # 【修复】：生成 valid_mask 过滤掉 Padding (小于 1e-12 的填充点)
            target = batch["probe_target"]
            valid_mask = (target.abs() > 1e-12).float()
            
            # 使用 valid_mask 将 Padding 位置的预测误差屏蔽
            diff = (target - preds) * valid_mask
            
            # 分母计算也仅针对有效目标值，并防止除零
            target_sum = torch.abs(target * valid_mask).sum(dim=1)
            target_sum = torch.clamp(target_sum, min=1e-8)
            
            nmape = torch.abs(diff).sum(dim=1) / target_sum * 100.
            
            total_count += nmape.shape[0]
            total_nmape += nmape.sum(0)

        # 【多卡修复】all-reduce 汇总各卡指标，计算全局验证 NMAPE。
        # 注意：所有 GPU 必须同时调用 all_reduce（collective 操作），
        # 即使当前 GPU 的 val 分区为空也需参与（用零张量占位）。
        if torch.distributed.is_initialized():
            if not isinstance(total_nmape, torch.Tensor):
                total_nmape = torch.tensor(float(total_nmape), device=self.local_rank)
            total_nmape = total_nmape.to(self.local_rank)
            total_count_t = torch.tensor(float(total_count), device=self.local_rank)
            torch.distributed.all_reduce(total_nmape, op=torch.distributed.ReduceOp.SUM)
            torch.distributed.all_reduce(total_count_t, op=torch.distributed.ReduceOp.SUM)
            total_count = total_count_t.item()

        nmape = total_nmape / total_count
        if len(nmape.shape):  # add spin metrics
            return {
                "val/IntegralNormalizedMeanAbsoluteError": nmape[0].item(),
                "val_spin/IntegralNormalizedMeanAbsoluteError": nmape[1].item(),
            }
        return {"val/IntegralNormalizedMeanAbsoluteError": nmape.item()}
        

    def fit(self, train_dl, valid_dl, steps):

        self.train_dl = train_dl
        self.valid_dl = valid_dl # <--- 直接赋值，不要用列表推导式, 直接保留对其的引用，并在 _valid_epoch 中正常迭代它

        epoch = self.start_epoch
        while self.step < steps:
            self.train_dl.sampler.set_epoch(epoch)
            self.model.train()
            self._train_epoch()
            self.model.eval()
            metrics = self._valid_epoch()

            if self.local_rank == 0 and self.global_rank == 0:
                # logging/checkpointing on rank 0 (otherwise would repeat on each node)
                logging.info(f"step: {self.step} {' '.join(f'{k}: {v:.4f}' for k, v in metrics.items())}")
                for k, v in metrics.items(): self.tensorboard.add_scalar(k, v, global_step=self.step)
                self.tensorboard.flush()
                
                if metrics["val/IntegralNormalizedMeanAbsoluteError"] <= self.best_nmape:
                    self.best_nmape = metrics["val/IntegralNormalizedMeanAbsoluteError"]
                    self._save_checkpoint(epoch)
            epoch += 1  # <--- 必须在这里加上 epoch 自增，否则会一直在同一个 epoch 里循环，导致 dataloader 的 epoch 没有更新，无法正确打乱数据和进行分布式训练


    def _is_painn_qm_encoder(self) -> bool:
        """
        判断当前模型是否使用分步 (atom_model / probe_model) 接口。
        适用于：PaiNNSingleEncoder、PaiNNIterativeEncoder、DeepDFTPainnModel，
        三者的 atom_model() 均返回 (scalar, vector) 形式的终态特征元组，
        probe_model() 可复用这些缓存特征对不同子批次的探针执行读出。
        """
        m = self.model.module if hasattr(self.model, "module") else self.model
        return isinstance(m, (PaiNNSingleEncoder, PaiNNIterativeEncoder, DeepDFTPainnModel))

    @torch.no_grad()
    def test(self, test_dl, cube_dir=None, max_predict_batch_probes=25000):
        self.model.eval()
        tmp_nmape_dir = self.log_dir / ".tmp_nmape"
        tmp_nmape_dir.mkdir(exist_ok=True)

        if cube_dir is not None:
            cube_dir = Path(cube_dir) / "cubes"
            cube_dir.mkdir(exist_ok=True, parents=True)
            tmp_cube_dir = self.log_dir / ".tmp_cubes"
            tmp_cube_dir.mkdir(exist_ok=True)

        for i, batch in enumerate(test_dl):
            if self.local_rank == 0 and self.global_rank == 0:
                logging.info(f"testing {i} / {len(test_dl)} (rank 0)")

            # write out nmape (or partial nmape)
            predictions = self._test_step(batch, max_predict_batch_probes)
            # TODO: handle spin density here (should only compute with preds[:, :, 0] and targets[:, :, 0]
            diff_sum, targ_sum = pred_utils.compute_nmape_components(predictions["preds"], predictions["targets"])
            out_dict = {
                "diff_sum": diff_sum,
                "target_sum": targ_sum,
                "num_probes": torch.prod(torch.tensor(predictions["preds"].shape)).item(),
                "filename": predictions["filename"],
                "probe_offset": predictions["probe_offset"].item(),
                "grid_shape": predictions["grid_shape"].tolist(),
                "time": predictions["time"]
            }
            torch.save(out_dict, tmp_nmape_dir / f"pred_{predictions['filename']}_offset_{predictions['probe_offset']}.pt")

            if cube_dir is None:
                continue

            # write out cubes (or partial cubes)
            preds = predictions["preds"].cpu().numpy()
            grid_shape = predictions["grid_shape"].cpu()

            if not predictions["partial"]:
                cube = preds.reshape(grid_shape.numpy())
                np.save(cube_dir / f"{predictions['filename']}.npy", cube)
            else:
                out_dict = {
                    "density": preds,
                    "grid_shape": grid_shape,
                    "probe_offset": predictions["probe_offset"].item(),
                    "filename": predictions["filename"],
                }
                torch.save(out_dict, tmp_cube_dir / f"pred_{predictions['filename']}_offset_{predictions['probe_offset']}.pt")
            

        # End of testing, once all nodes have finished
        torch.distributed.barrier()
        if self.local_rank == 0 and self.global_rank == 0:
            preds = [torch.load(f, map_location=self.local_rank) for f in tmp_nmape_dir.iterdir() if "pred" in f.name]
            pred_utils.save_preds(preds, self.log_dir)
            if cube_dir is not None:
                pred_utils.combine_partial_cubes(tmp_cube_dir, cube_dir)

            # cleanup
            shutil.rmtree(tmp_nmape_dir)
            if cube_dir is not None:
                shutil.rmtree(tmp_cube_dir)
                
    def _test_step(self, batch, max_predict_batch_probes):
            start_time = time.time()

            batch = self._to_device(batch)

            if batch["num_probes"] > max_predict_batch_probes:
                all_loss, all_preds, all_targets, atom_repr = [], [], [], None

                for i, sub_batch in enumerate(pred_utils.split_batch(batch, max_predict_batch_probes)):
                    # ── 原子编码只需计算一次，后续子批复用 ──────────────
                    if atom_repr is None:
                        # PaiNNSingleEncoder / PaiNNIterativeEncoder:
                        #   atom_model() 返回 (S_a, V_a) tuple（终态静态特征）
                        # DeepDFTPainnModel:
                        #   atom_model() 返回 (scalar_list, vector_list)
                        # E3nn QMEnvironmentEncoder:
                        #   atom_model() 返回 node_list
                        atom_repr = self.model.module.atom_model(sub_batch)

                    if self._is_painn_qm_encoder():
                        # 新架构：probe_model(input_dict, S_JK, V_JK)
                        S_JK, V_JK = atom_repr
                        outputs = self.model.module.probe_model(sub_batch, S_JK, V_JK)
                    else:
                        # E3nn：probe_model(input_dict, node_list)
                        outputs = self.model.module.probe_model(sub_batch, atom_repr)

                    loss = self.criterion(outputs, sub_batch["probe_target"])
                    physical_outputs = torch.exp(torch.clamp(outputs, max=0.0))
                    all_loss.append(loss)
                    all_preds.append(physical_outputs)
                    all_targets.append(sub_batch["probe_target"])

                preds   = torch.cat(all_preds,   dim=1)
                loss    = torch.mean(torch.tensor(all_loss))
                targets = torch.cat(all_targets, dim=1)

            else:
                log_preds = self.model(batch)
                loss      = self.criterion(log_preds, batch["probe_target"])
                preds     = torch.exp(torch.clamp(log_preds, max=0.0))
                targets   = batch["probe_target"]

            return {
                "loss":          loss,
                "preds":         preds,
                "targets":       targets,
                "filename":      batch["filename"][0],
                "probe_offset":  batch["probe_offset"][0],
                "grid_shape":    batch["grid_shape"][0],
                "partial":       batch["partial"][0],
                "time":          time.time() - start_time + batch["load_time"][0],
            }





