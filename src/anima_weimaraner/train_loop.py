"""Production training loop for WEIMARANER CAWM-Mamba fusion.

Supports:
- Cosine annealing LR with linear warmup
- Early stopping on val_loss
- Checkpoint save/resume (best-K tracking)
- TensorBoard logging
- bf16 mixed precision on CUDA
- nohup+disown safe (no interactive prompts)

Usage:
    CUDA_VISIBLE_DEVICES=0 nohup python -m anima_weimaraner.train_loop \
        --config configs/train_cuda.toml > train.log 2>&1 &
    disown
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter

from anima_weimaraner.config import WeimaranerConfig, load_config
from anima_weimaraner.data.dataset import SyntheticPairDataset, create_dataloaders
from anima_weimaraner.data.split import SplitInfo, create_split
from anima_weimaraner.device import get_context
from anima_weimaraner.models import CAWMMambaBackbone

logger = logging.getLogger("anima_weimaraner.train")


def set_seed(seed: int) -> None:
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class CosineWarmupScheduler:
    """Cosine annealing with linear warmup."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_epochs: int,
        total_epochs: int,
        min_lr: float = 1e-6,
    ) -> None:
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.base_lrs = [pg["lr"] for pg in optimizer.param_groups]

    def step(self, epoch: int) -> float:
        if epoch < self.warmup_epochs:
            # Linear warmup
            scale = (epoch + 1) / max(self.warmup_epochs, 1)
        else:
            # Cosine annealing
            progress = (epoch - self.warmup_epochs) / max(
                self.total_epochs - self.warmup_epochs, 1
            )
            scale = 0.5 * (1.0 + math.cos(math.pi * progress))

        lr = 0.0
        for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            new_lr = max(self.min_lr, base_lr * scale)
            pg["lr"] = new_lr
            lr = new_lr
        return lr


class EarlyStopping:
    """Stop training when val_loss stops improving."""

    def __init__(self, patience: int = 10, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0

    def step(self, val_loss: float) -> bool:
        """Returns True if training should stop."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


class CheckpointManager:
    """Keep only the K best checkpoints by val_loss."""

    def __init__(self, output_dir: str, keep_best_k: int = 2, prefix: str = "weimaraner") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.keep_best_k = keep_best_k
        self.prefix = prefix
        self.checkpoints: list[tuple[float, Path]] = []

    def save(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        val_loss: float,
        config: dict,
    ) -> Path:
        name = f"{self.prefix}_cuda_v1_epoch{epoch:04d}_val{val_loss:.4f}.pth"
        path = self.output_dir / name

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "config": config,
                "timestamp": datetime.now().isoformat(),
            },
            path,
        )

        self.checkpoints.append((val_loss, path))
        self.checkpoints.sort(key=lambda x: x[0])

        # Remove excess checkpoints
        while len(self.checkpoints) > self.keep_best_k:
            _, old_path = self.checkpoints.pop()
            if old_path.exists():
                old_path.unlink()
                logger.info("Removed old checkpoint: %s", old_path.name)

        return path

    @property
    def best_path(self) -> Path | None:
        if not self.checkpoints:
            return None
        return self.checkpoints[0][1]


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler | None,
    device: str,
    grad_clip: float,
    log_interval: int,
    epoch: int,
    total_epochs: int,
    writer: SummaryWriter | None,
) -> float:
    model.train()
    total_loss = 0.0
    n_batches = 0

    for batch_idx, batch in enumerate(loader):
        vis = batch["visible"].to(device)
        ir = batch["infrared"].to(device)
        target = batch["target"].to(device)

        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with autocast("cuda", dtype=torch.bfloat16):
                out = model(vis, ir)
                loss = F.l1_loss(out.fused_image, target)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            out = model(vis, ir)
            loss = F.l1_loss(out.fused_image, target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        batch_loss = loss.item()
        total_loss += batch_loss
        n_batches += 1

        global_step = epoch * len(loader) + batch_idx
        if writer is not None and batch_idx % log_interval == 0:
            writer.add_scalar("train/batch_loss", batch_loss, global_step)

        if batch_idx % log_interval == 0:
            logger.info(
                "[Epoch %d/%d] [Batch %d/%d] loss=%.6f",
                epoch + 1, total_epochs, batch_idx, len(loader), batch_loss,
            )

    return total_loss / max(n_batches, 1)


@torch.inference_mode()
def validate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: str,
) -> float:
    model.eval()
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        vis = batch["visible"].to(device)
        ir = batch["infrared"].to(device)
        target = batch["target"].to(device)

        out = model(vis, ir)
        loss = F.l1_loss(out.fused_image, target)
        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


def build_optimizer(model: nn.Module, cfg: WeimaranerConfig) -> torch.optim.Optimizer:
    tc = cfg.training
    if tc.optimizer.lower() == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    elif tc.optimizer.lower() == "adam":
        return torch.optim.Adam(model.parameters(), lr=tc.lr)
    elif tc.optimizer.lower() == "sgd":
        return torch.optim.SGD(
            model.parameters(), lr=tc.lr, momentum=0.9, weight_decay=tc.weight_decay
        )
    else:
        return torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)


def train(config_path: str, resume: str | None = None, max_steps: int | None = None) -> None:
    """Main training entry point."""
    cfg = load_config(config_path)
    tc = cfg.training
    set_seed(tc.seed)

    # Setup logging
    log_dir = Path(cfg.checkpoint.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_dir / f"train_{datetime.now():%Y%m%d_%H%M}.log"),
        ],
    )

    # Device
    ctx = get_context(cfg.compute.backend)
    device = ctx.torch_device
    logger.info("Device: %s (backend=%s)", device, ctx.backend)

    # Model
    model = CAWMMambaBackbone(
        channels=cfg.fusion_channels,
        weather_dim=cfg.weather_embedding_dim,
        wssb_blocks=cfg.wssb_blocks,
    ).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    logger.info("Model parameters: %s (%.2fM)", param_count, param_count / 1e6)

    # Data
    batch_size = cfg.compute.batch_size_cuda if device == "cuda" else cfg.compute.batch_size_mlx

    if cfg.data.root and Path(cfg.data.root).is_dir():
        from anima_weimaraner.data.dataset import IRVisiblePairDataset

        full_ds = IRVisiblePairDataset(root=cfg.data.root, image_size=cfg.data.image_size)
        split = create_split(
            len(full_ds),
            train_ratio=cfg.data.train_ratio,
            val_ratio=cfg.data.val_ratio,
            seed=cfg.data.split_seed,
        )
        split.save(log_dir / "data_split.json")

        train_ds = IRVisiblePairDataset(
            root=cfg.data.root, indices=split.train, image_size=cfg.data.image_size
        )
        val_ds = IRVisiblePairDataset(
            root=cfg.data.root, indices=split.val, image_size=cfg.data.image_size
        )
        test_ds = IRVisiblePairDataset(
            root=cfg.data.root, indices=split.test, image_size=cfg.data.image_size
        )
    else:
        logger.warning("No dataset root configured — using synthetic data for smoke test")
        train_ds = SyntheticPairDataset(length=200, image_size=cfg.data.image_size)
        val_ds = SyntheticPairDataset(length=20, image_size=cfg.data.image_size)
        test_ds = SyntheticPairDataset(length=20, image_size=cfg.data.image_size)

    loaders = create_dataloaders(
        train_ds, val_ds, test_ds,
        batch_size=batch_size,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
    )

    # Optimizer + scheduler
    optimizer = build_optimizer(model, cfg)
    scheduler = CosineWarmupScheduler(
        optimizer, tc.warmup_epochs, tc.epochs, tc.min_lr
    )
    scaler = GradScaler("cuda") if (tc.mixed_precision and device == "cuda") else None
    early_stop = EarlyStopping(patience=tc.early_stop_patience, min_delta=tc.early_stop_min_delta)
    ckpt_mgr = CheckpointManager(
        cfg.checkpoint.output_dir, keep_best_k=tc.keep_best_k
    )

    # TensorBoard
    tb_dir = Path(cfg.checkpoint.tensorboard_dir)
    tb_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(tb_dir))

    # Resume
    start_epoch = 0
    if resume:
        logger.info("Resuming from %s", resume)
        ckpt = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        logger.info("Resumed at epoch %d", start_epoch)

    # Training history
    history: list[dict] = []
    total_steps = 0

    logger.info("Starting training: %d epochs, batch_size=%d", tc.epochs, batch_size)

    for epoch in range(start_epoch, tc.epochs):
        lr = scheduler.step(epoch)
        writer.add_scalar("train/lr", lr, epoch)

        t0 = time.time()
        train_loss = train_one_epoch(
            model, loaders["train"], optimizer, scaler, device,
            tc.grad_clip, tc.log_interval, epoch, tc.epochs, writer,
        )
        train_time = time.time() - t0

        total_steps += len(loaders["train"])
        if max_steps is not None and total_steps >= max_steps:
            logger.info("max_steps=%d reached, stopping", max_steps)
            break

        # Validation
        val_loss = float("inf")
        if epoch % tc.val_interval == 0:
            val_loss = validate(model, loaders["val"], device)
            writer.add_scalar("val/loss", val_loss, epoch)

        writer.add_scalar("train/epoch_loss", train_loss, epoch)

        logger.info(
            "[Epoch %d/%d] train_loss=%.6f val_loss=%.6f lr=%.2e time=%.1fs",
            epoch + 1, tc.epochs, train_loss, val_loss, lr, train_time,
        )

        # Checkpoint on new best
        if val_loss <= early_stop.best_loss:
            ckpt_path = ckpt_mgr.save(
                model, optimizer, epoch, val_loss,
                config=cfg.model_dump(),
            )
            logger.info("Saved checkpoint: %s", ckpt_path.name)

        # History
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "lr": lr,
            "time_s": train_time,
        }
        history.append(record)

        # Save history
        history_path = log_dir / "training_history.json"
        history_path.write_text(json.dumps(history, indent=2))

        # Early stopping
        if early_stop.step(val_loss):
            logger.info("Early stopping triggered at epoch %d", epoch + 1)
            break

    writer.close()
    logger.info("Training complete. Best val_loss=%.6f", early_stop.best_loss)
    if ckpt_mgr.best_path:
        logger.info("Best checkpoint: %s", ckpt_mgr.best_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="WEIMARANER training loop")
    parser.add_argument("--config", default="configs/default.toml", help="Config file path")
    parser.add_argument("--resume", default=None, help="Resume from checkpoint path")
    parser.add_argument("--max-steps", type=int, default=None, help="Max training steps (for smoke test)")
    args = parser.parse_args()
    train(args.config, resume=args.resume, max_steps=args.max_steps)


if __name__ == "__main__":
    main()
