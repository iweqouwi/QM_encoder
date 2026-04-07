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
from .models.loss import IGMHMultiTaskLoss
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
        checkpoint_atom_threshold: int = 120,
        checkpoint_mm_threshold:   int = 600,
    ):
        """
        Args:
            model               : 待训练的模型。
            optimizer           : 优化器。
            scheduler           : 学习率调度器。
            criterion           : 损失函数（IGMHMultiTaskLoss）。
            log_dir             : TensorBoard / checkpoint 保存目录。
            gpu_id              : 本进程对应的逻辑 GPU 编号（0 到 nprocs-1）。
            global_rank         : 跨节点全局 rank。
            load_checkpoint_path: 断点续训路径，None 表示从头开始。
            log_steps           : 每隔多少步打印一次 train/loss。
            compute_probe_grad  : 是否在前向传播后通过 autograd 计算探针坐标梯度
                                  并传入联合损失函数（IGMHMultiTaskLoss 的 L_∇ρ / L_IGMH 分项）。
                                  注意：启用会增加约 30~50% 的显存占用（保留前向计算图）。
            checkpoint_atom_threshold : QM 原子数（单个样本）超过该阈值时启用
                                        activation checkpointing。checkpointing 以重计算
                                        换显存，可节省约 (L-1)/L 的编码器中间激活，
                                        代价是约 33% 的额外前向计算开销。
            checkpoint_mm_threshold   : MM 原子数（单个样本）超过该阈值时启用
                                        activation checkpointing。QM 和 MM 阈值满足
                                        任意一个即触发。
        """
        self.local_rank  = gpu_id
        self.global_rank = global_rank
        self.model       = model.to(self.local_rank)
        self.optimizer   = optimizer
        self.scheduler   = scheduler

        # 将损失函数移至 GPU（其 log_var 参数和 ProMolecularField STO buffers 需要在 GPU 上）
        self.criterion = criterion.to(self.local_rank)

        # 是否需要对探针坐标求导（用于梯度联合监督损失）
        self.compute_probe_grad = compute_probe_grad

        # 课程调度阶段边界（用于日志输出，从 criterion 中提取）
        if isinstance(criterion, IGMHMultiTaskLoss):
            self._phase1_end = criterion.phase1_end
            self._phase2_end = criterion.phase2_end
        else:
            self._phase1_end = 0
            self._phase2_end = 0
        self._phase_notified = {2: False, 3: False}  # 阶段转换通知标记

        # 动态 activation checkpointing 阈值
        # 当 batch 中任意样本的 QM 或 MM 原子数超过对应阈值时，
        # 自动在模型编码器层启用梯度检查点以防止 OOM
        self.checkpoint_atom_threshold = checkpoint_atom_threshold
        self.checkpoint_mm_threshold   = checkpoint_mm_threshold

        # OOM 跳过计数（用于 TensorBoard 监控数据质量）
        self._oom_skip_count = 0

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

        # 【修改点】：开启 find_unused_parameters=True，允许部分网络分支在训练前期不参与梯度计算
        self.model = DDP(self.model, device_ids=[self.local_rank], find_unused_parameters=True)

    def _load_checkpoint(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=f"cuda:{self.local_rank}")
        if "pytorch-lightning_version" in checkpoint: return self._load_checkpoint_legacy(checkpoint)
        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        # 恢复损失函数状态（log_var 可学习参数 + ProMolecularField buffers）
        if "criterion" in checkpoint:
            self.criterion.load_state_dict(checkpoint["criterion"])
        self.start_epoch = checkpoint["epoch"]
        self.step = checkpoint["step"]
        # 手动让调度器"快进"到当前步数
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
            "criterion": self.criterion.state_dict(),  # log_var + ProMolecularField buffers
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "best_nmape": self.best_nmape,
        }
        torch.save(checkpoint, self.checkpoint_path)

    def _set_model_checkpoint(self, use_ckpt: bool) -> None:
        """
        通过 DDP wrapper 设置底层 PaiNNAtomEncoder 的 activation checkpointing 开关。

        Trainer 在每个 batch 前根据图规模动态切换此标志，无需重建模型。
        仅 PaiNNSingleEncoder / PaiNNIterativeEncoder 内部有 atom_encoder 属性；
        对其他后端（e3nn / deepdft_painn）此调用安全无副作用。
        """
        underlying = self.model.module if hasattr(self.model, "module") else self.model
        if hasattr(underlying, "atom_encoder"):
            underlying.atom_encoder.use_checkpoint = use_ckpt

    def _get_phase(self) -> int:
        """根据当前训练步数推断课程调度阶段 (1/2/3)。"""
        if self.step < self._phase1_end:
            return 1
        if self.step < self._phase2_end:
            return 2
        return 3

    def _train_epoch(self):
        """
        执行一个完整训练 epoch，遍历 train_dl 的所有 batch。

        OOM 防护策略（双层防御）：

        第一层 —— 动态 activation checkpointing（主动预防）：
          每个 batch 前根据 batch["num_nodes"].max() 和 batch["num_mm_atoms"].max()
          决定是否启用编码器的 activation checkpointing。
          checkpointing 以约 33% 额外计算为代价节省约 (L-1)/L 中间激活显存，
          大幅降低大分子体系的 OOM 概率。

        第二层 —— try-except 兜底（被动恢复）：
          将「前向传播 + autograd.grad + 损失计算」包在 try-except RuntimeError 中。
          OOM 时清空缓存、置位 oom_flag，与 NaN flag 合并为一次 all-reduce，
          确保所有 GPU 同步跳过该 batch，不触发 DDP AllReduce 挂起。

        Y-Branch 模型输出处理：
          - 模型可能返回 dict {"log_rho": [B,P], "color": [B,P]}（Y-Branch）
            或直接返回 tensor [B,P]（旧后端兼容）
          - autograd 仅对 log_rho 求导，Branch B 的 color 不参与梯度计算
          - IGMHMultiTaskLoss 接收完整 batch dict 用于 ProMolecularField 计算
        """
        for batch in self.train_dl:
            batch = self._to_device(batch)

            # ── 数据异常快速检查（本地，无需 all-reduce）────────────────────
            if torch.isnan(batch["probe_target"]).any():
                if self.local_rank == 0 and self.global_rank == 0:
                    logging.warning(f"step: {self.step + 1} 探针标签含有 NaN，已跳过本 batch")
                continue

            # ── 动态 activation checkpointing 决策 ───────────────────────────
            max_qm_atoms = int(batch["num_nodes"].max().item())
            max_mm_atoms = int(batch["num_mm_atoms"].max().item())
            need_ckpt = (
                max_qm_atoms > self.checkpoint_atom_threshold
                or max_mm_atoms > self.checkpoint_mm_threshold
            )
            self._set_model_checkpoint(need_ckpt)

            # ── 前向传播 + 损失计算（OOM try-except 兜底）────────────────────
            loss      = None
            loss_dict = None
            oom_local = False

            try:
                # 可选：为探针坐标开启梯度追踪（梯度联合监督）
                pred_grad = None
                if self.compute_probe_grad:
                    probe_xyz = batch["probe_xyz"].detach().requires_grad_(True)
                    batch["probe_xyz"] = probe_xyz

                # ── 前向传播 ─────────────────────────────────────────────────
                output = self.model(batch)

                # 兼容 Y-Branch（返回 dict）和旧后端（返回 tensor）
                if isinstance(output, dict):
                    pred_log_rho = output["log_rho"]       # [B, P]
                    pred_color   = output.get("color")     # [B, P] or None
                else:
                    pred_log_rho = output                  # [B, P]
                    pred_color   = None

                # ── 可选：计算 ∇log(ρ̂) ──────────────────────────────────────
                if self.compute_probe_grad:
                    # autograd.grad 对 log_rho 关于 probe_xyz 求导
                    # create_graph=True 使 loss.backward() 能反传到模型参数
                    pred_grad = torch.autograd.grad(
                        outputs=pred_log_rho.sum(),
                        inputs=probe_xyz,
                        create_graph=True,
                    )[0]  # [B, P, 3]，量纲 Å⁻¹

                # ── 统一损失计算 ─────────────────────────────────────────────
                loss_dict = self.criterion(
                    pred_log_rho   = pred_log_rho,
                    pred_color     = pred_color,
                    target_rho     = batch["probe_target"],
                    target_lambda2 = batch.get("probe_lambda2"),
                    target_delta_g = batch.get("probe_delta_g"),
                    pred_grad      = pred_grad,
                    target_grad    = batch.get("probe_grad"),
                    input_dict     = batch,
                    step           = self.step,
                    as_dict        = True,
                )
                loss = loss_dict["loss"]

            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    oom_local = True
                    torch.cuda.empty_cache()
                    self.optimizer.zero_grad()
                    if self.local_rank == 0 and self.global_rank == 0:
                        logging.warning(
                            f"step: {self.step + 1} 本卡前向传播 OOM "
                            f"(max_qm={max_qm_atoms}, max_mm={max_mm_atoms}, "
                            f"ckpt={'on' if need_ckpt else 'off'})，等待 all-reduce 同步跳过"
                        )
                else:
                    raise

            # ── NaN / OOM 联合 all-reduce（一次 collective）─────────────────
            self.optimizer.zero_grad()
            nan_val = (
                0.0 if loss is None
                else (1.0 if (torch.isnan(loss) or torch.isinf(loss)) else 0.0)
            )
            _skip_flag = torch.tensor(
                max(1.0 if oom_local else 0.0, nan_val),
                device=self.local_rank,
            )
            torch.distributed.all_reduce(_skip_flag, op=torch.distributed.ReduceOp.MAX)

            if _skip_flag.item() > 0.0:
                torch.cuda.empty_cache()
                if oom_local:
                    self._oom_skip_count += 1
                if self.local_rank == 0 and self.global_rank == 0:
                    reason = "OOM" if oom_local else "NaN/Inf loss"
                    logging.warning(
                        f"step: {self.step + 1} 检测到 {reason}，"
                        f"所有 GPU 同步跳过本 batch（参数不更新）"
                    )
                continue

            # ── 反向传播 & 梯度裁剪 & 参数更新, 损失函数的梯度也要进行裁剪──────────────────────────────
            loss.backward()
            all_params = list(self.model.parameters()) + list(self.criterion.parameters())
            total_norm = torch.nn.utils.clip_grad_norm_(all_params, max_norm=10.0)
            self.optimizer.step()
            self.scheduler.step()
            # 【修改点】：硬核防御同方差坍塌，强行限制 s 的下限和上限
            if hasattr(self.criterion, 'log_var'):
                with torch.no_grad():
                    self.criterion.log_var.clamp_(min=-8.0, max=10.0)
            self.step += 1

            # ── 课程阶段转换通知 ─────────────────────────────────────────────
            if self.local_rank == 0 and self.global_rank == 0:
                if self.step == self._phase1_end and not self._phase_notified[2]:
                    self._phase_notified[2] = True
                    logging.info("=" * 60)
                    logging.info("课程调度：进入 Phase 2/3 — 线性渐入 L_grad + L_color")
                    logging.info("=" * 60)
                if self.step == self._phase2_end and not self._phase_notified[3]:
                    self._phase_notified[3] = True
                    logging.info("=" * 60)
                    logging.info("课程调度：进入 Phase 3/3 — 全部四项损失激活 (L_rho + L_color + L_grad + L_IGMH)")
                    logging.info("=" * 60)

            # ── Rank-0 结构化日志记录 ────────────────────────────────────────
            if self.local_rank == 0 and self.global_rank == 0:
                if self.step % self.log_steps == 0:
                    last_lr = self.optimizer.param_groups[-1]["lr"]
                    phase = self._get_phase()

                    # ── 结构化控制台输出 ─────────────────────────────────────
                    if loss_dict is not None:
                        log_str = (
                            f"step: {self.step} [Phase {phase}/3] "
                            f"loss: {loss.item():.4f}"
                            f" | L_rho={loss_dict['loss_rho'].item():.4f}"
                            f" L_color={loss_dict['loss_color'].item():.4f}"
                            f" L_grad={loss_dict['loss_grad'].item():.4f}"
                            f" L_igmh={loss_dict['loss_igmh'].item():.4f}"
                            f" | sigma: {loss_dict['sigma_rho'].item():.2f}"
                            f"/{loss_dict['sigma_color'].item():.2f}"
                            f"/{loss_dict['sigma_grad'].item():.2f}"
                            f"/{loss_dict['sigma_igmh'].item():.2f}"
                            f" | gnorm={total_norm.item():.2f}"
                            f" lr={last_lr:.1e}"
                        )
                        if need_ckpt:
                            log_str += " [ckpt]"
                    else:
                        log_str = (
                            f"step: {self.step} loss: {loss.item():.6f} "
                            f"grad_norm: {total_norm.item():.4f} lr: {last_lr:.6f}"
                        )
                    logging.info(log_str)

                    # ── TensorBoard 标量 ────────────────────────────────────
                    self.tensorboard.add_scalar("train/loss",            loss.item(),                global_step=self.step)
                    self.tensorboard.add_scalar("train/grad_norm",       total_norm,                 global_step=self.step)
                    self.tensorboard.add_scalar("lr",                    last_lr,                    global_step=self.step)
                    self.tensorboard.add_scalar("train/checkpoint_used", 1.0 if need_ckpt else 0.0, global_step=self.step)
                    self.tensorboard.add_scalar("train/oom_skip_total",  self._oom_skip_count,       global_step=self.step)
                    self.tensorboard.add_scalar("train/phase",           float(phase),               global_step=self.step)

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
            output = _infer_model(batch)

            # 兼容 Y-Branch dict 输出和旧后端 tensor 输出
            log_preds = output["log_rho"] if isinstance(output, dict) else output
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
                        S_JK, V_JK = atom_repr
                        outputs = self.model.module.probe_model(sub_batch, S_JK, V_JK)
                    else:
                        outputs = self.model.module.probe_model(sub_batch, atom_repr)

                    # 兼容 dict 和 tensor 输出
                    log_rho = outputs["log_rho"] if isinstance(outputs, dict) else outputs

                    # 测试时仅用密度损失做粗略评估
                    loss = self.criterion(
                        pred_log_rho=log_rho,
                        pred_color=outputs.get("color") if isinstance(outputs, dict) else None,
                        target_rho=sub_batch["probe_target"],
                        as_dict=False,
                    )
                    physical_outputs = torch.exp(torch.clamp(log_rho, max=0.0))
                    all_loss.append(loss)
                    all_preds.append(physical_outputs)
                    all_targets.append(sub_batch["probe_target"])

                preds   = torch.cat(all_preds,   dim=1)
                loss    = torch.mean(torch.tensor(all_loss))
                targets = torch.cat(all_targets, dim=1)

            else:
                output    = self.model(batch)
                log_preds = output["log_rho"] if isinstance(output, dict) else output
                loss      = self.criterion(
                    pred_log_rho=log_preds,
                    pred_color=output.get("color") if isinstance(output, dict) else None,
                    target_rho=batch["probe_target"],
                    as_dict=False,
                )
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