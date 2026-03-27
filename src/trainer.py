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
from .models.loss import DensityGradLoss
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
        compute_probe_grad: bool = False,
    ):
        """
        Args:
            model               : 待训练的模型。
            optimizer           : 优化器。
            scheduler           : 学习率调度器。
            criterion           : 损失函数（DensityGradLoss 或 LogMSELoss）。
            log_dir             : TensorBoard / checkpoint 保存目录。
            gpu_id              : 本进程对应的逻辑 GPU 编号（0 到 nprocs-1）。
            global_rank         : 跨节点全局 rank。
            load_checkpoint_path: 断点续训路径，None 表示从头开始。
            log_steps           : 每隔多少步打印一次 train/loss。
            compute_probe_grad  : 是否在前向传播后通过 autograd 计算探针坐标梯度
                                  并传入联合损失函数（DensityGradLoss 的 L_mag / L_dir 分项）。
                                  启用时需要 criterion 为 DensityGradLoss 且 lambda_mag > 0。
                                  注意：启用会增加约 30~50% 的显存占用（保留前向计算图）。
        """
        self.local_rank  = gpu_id
        self.global_rank = global_rank
        self.model       = model.to(self.local_rank)
        self.optimizer   = optimizer
        self.scheduler   = scheduler
        self.criterion   = criterion

        # 是否需要对探针坐标求导（用于梯度联合监督损失）
        self.compute_probe_grad = compute_probe_grad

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
        # self.scheduler.load_state_dict(checkpoint["scheduler"])
        self.start_epoch = checkpoint["epoch"]
        self.step = checkpoint["step"]
        # ✅ 2. 新增下面两行：手动让新的调度器"快进"到当前的步数，并覆盖优化器里旧的学习率
        self.scheduler.last_epoch = self.step - 1
        self.scheduler.step()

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
        """
        执行一个完整训练 epoch，遍历 train_dl 的所有 batch。

        梯度联合监督（compute_probe_grad=True 时）的流程：
          1. 将 batch["probe_xyz"] 替换为一个 requires_grad=True 的新张量，
             使得前向传播的计算图保留对探针坐标的依赖。
          2. 前向传播得到 output [B, P]（对数密度预测）。
          3. 调用 torch.autograd.grad(output.sum(), probe_xyz, create_graph=True)
             获得 pred_grad [B, P, 3]（对数密度关于探针坐标的梯度，量纲 Å⁻¹）。
             create_graph=True 是必须的，因为损失函数通过 pred_grad 反传到模型参数，
             本质上涉及二阶导数（参数关于 Jacobian 的梯度）。
          4. 构造真实相对梯度并调用 DensityGradLoss.forward 计算联合损失。

        注意：compute_probe_grad=True 会保留完整的前向计算图（不立即释放），
        显存占用约增加 30~50%，请根据 GPU 资源调整 batch_size。
        """
        for batch in self.train_dl:
            batch = self._to_device(batch)

            if torch.isnan(batch["probe_target"]).any():
                # 标签出现 NaN 属于数据问题，记录后跳过（不影响参数）
                if self.local_rank == 0 and self.global_rank == 0:
                    logging.warning(f"step: {self.step + 1} 探针标签含有 NaN，已跳过本 batch")
                continue

            # ── 前向传播 ──────────────────────────────────────────────────────
            if self.compute_probe_grad:
                # 【梯度联合监督】为探针坐标开启梯度追踪。
                # 必须先 detach 再创建新张量（batch 中原始张量可能没有 grad_fn），
                # 然后替换 batch 中的引用，使模型前向传播使用这个可微分的版本。
                probe_xyz = batch["probe_xyz"].detach().requires_grad_(True)  # [B, P, 3]
                batch["probe_xyz"] = probe_xyz

                # 前向传播：保留计算图（create_graph 在 autograd.grad 中指定）
                output = self.model(batch)   # [B, P]

                # 计算 ∂(Σ output) / ∂(probe_xyz)：形状 [B, P, 3]，量纲 Å⁻¹
                # create_graph=True：将梯度计算本身也纳入计算图，
                # 使 loss.backward() 能继续通过 pred_grad 反传到模型参数。
                pred_grad = torch.autograd.grad(
                    outputs=output.sum(),
                    inputs=probe_xyz,
                    create_graph=True,
                )[0]  # [B, P, 3]

                # 调用联合损失，as_dict=True 便于分项记录到 TensorBoard
                loss_dict = self.criterion(
                    pred_log_rho=output,
                    target_rho=batch["probe_target"],
                    pred_grad=pred_grad,
                    target_grad=batch["probe_grad"],   # [B, P, 3]，单位 e/Å⁴（HDF5 新字段）
                    as_dict=True,
                )
                loss = loss_dict["loss"]

            else:
                # ── 纯密度损失（原始流程，无梯度监督）────────────────────────
                output = self.model(batch)   # [B, P]

                # 兼容 DensityGradLoss（不传 pred_grad）和旧版 LogMSELoss
                if isinstance(self.criterion, DensityGradLoss):
                    loss_dict = self.criterion(
                        pred_log_rho=output,
                        target_rho=batch["probe_target"],
                        as_dict=True,
                    )
                    loss = loss_dict["loss"]
                else:
                    # 向后兼容旧版 LogMSELoss（直接传 pred 和 target）
                    loss = self.criterion(output, batch["probe_target"])
                    loss_dict = None

            # ── NaN/Inf 防护 ──────────────────────────────────────────────────
            # DDP 场景下必须 all-reduce 同步：若任一卡出现 NaN/Inf，
            # 所有卡一致跳过本 batch（防止部分卡 backward / 部分卡 continue 导致 NCCL 挂起）。
            self.optimizer.zero_grad()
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

            # ── 反向传播 & 梯度裁剪 & 参数更新 ──────────────────────────────
            loss.backward()

            # 梯度裁剪：防止等变网络初期权重爆炸导致 NaN
            total_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)

            self.optimizer.step()
            self.scheduler.step()

            self.step += 1

# ── Rank-0 日志记录 ───────────────────────────────────────────────
            if self.local_rank == 0 and self.global_rank == 0:
                if self.step % self.log_steps == 0:
                    last_lr = self.optimizer.param_groups[-1]["lr"]
                    
                    # 【修改 1】把基础信息赋值给 log_str，而不是直接 logging.info
                    log_str = (
                        f"step: {self.step} train/loss: {loss.item():.6f} "
                        f"grad_norm: {total_norm.item():.4f} lr: {last_lr:.6f}"
                    )
                    
                    # 动态遍历字典，把各项子损失拼接到 log_str 后面
                    if loss_dict is not None:
                        for k, v in loss_dict.items():
                            if k != "loss": 
                                log_str += f" {k}: {v.item():.6f}"
                                
                    # 【修改 2】在这里一次性打印完整的一行
                    logging.info(log_str)

                    self.tensorboard.add_scalar("train/grad_norm", total_norm,       global_step=self.step)
                    self.tensorboard.add_scalar("train/loss",      loss.item(),      global_step=self.step)
                    self.tensorboard.add_scalar("lr",              last_lr,          global_step=self.step)

                    # 【修改 3】将各分项动态记录到 TensorBoard，防止出现 KeyError 报错
                    if loss_dict is not None:
                        for k, v in loss_dict.items():
                            if k != "loss":
                                self.tensorboard.add_scalar(f"train/{k}", v.item(), global_step=self.step)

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





