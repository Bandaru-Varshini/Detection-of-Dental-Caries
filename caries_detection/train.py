# train.py — Training pipeline
#
# Features:
#   • Cross-entropy loss with class-frequency weighting
#   • StepLR learning-rate scheduler
#   • Early stopping (patience-based)
#   • Best-model checkpoint saving
#   • CSV + console loss/accuracy logging
#   • Mixed-precision training (torch.cuda.amp) when GPU is available

import os
import time
import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast

import config
from model import MobileNetV2
from dataset import build_loaders


# ─── Reproducibility ──────────────────────────────────────────────────────────

def set_seed(seed: int = config.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# ─── Metrics helpers ──────────────────────────────────────────────────────────

def compute_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == labels).float().mean().item()


# ─── One-epoch routines ───────────────────────────────────────────────────────

def train_one_epoch(
    model, loader, criterion, optimizer, scaler, device
) -> tuple[float, float]:
    model.train()
    total_loss, total_acc, n = 0.0, 0.0, 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        with autocast(enabled=(device.type == "cuda")):
            logits = model(imgs)
            loss   = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        bs = imgs.size(0)
        total_loss += loss.item() * bs
        total_acc  += compute_accuracy(logits.detach(), labels) * bs
        n          += bs

    return total_loss / n, total_acc / n


@torch.no_grad()
def evaluate(
    model, loader, criterion, device
) -> tuple[float, float]:
    model.eval()
    total_loss, total_acc, n = 0.0, 0.0, 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        logits = model(imgs)
        loss   = criterion(logits, labels)

        bs = imgs.size(0)
        total_loss += loss.item() * bs
        total_acc  += compute_accuracy(logits, labels) * bs
        n          += bs

    return total_loss / n, total_acc / n


# ─── CSV logger ───────────────────────────────────────────────────────────────

class CSVLogger:
    def __init__(self, path: str):
        self.path = path
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch", "train_loss", "train_acc",
                "val_loss", "val_acc", "lr"
            ])

    def log(self, epoch, train_loss, train_acc, val_loss, val_acc, lr):
        with open(self.path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch,
                f"{train_loss:.6f}", f"{train_acc:.4f}",
                f"{val_loss:.6f}",   f"{val_acc:.4f}",
                f"{lr:.8f}",
            ])


# ─── Early stopping ───────────────────────────────────────────────────────────

class EarlyStopping:
    def __init__(self, patience: int = 10, min_delta: float = 1e-4):
        self.patience  = patience
        self.min_delta = min_delta
        self.counter   = 0
        self.best      = float("inf")
        self.triggered = False

    def step(self, val_loss: float) -> bool:
        if val_loss < self.best - self.min_delta:
            self.best    = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.triggered = True
        return self.triggered


# ─── Main training loop ───────────────────────────────────────────────────────

def main():
    set_seed()

    # ── device ──
    device = torch.device(
        config.DEVICE if torch.cuda.is_available() else "cpu"
    )
    print(f"[Train] Device : {device}")

    # ── data ──
    train_loader, val_loader, _, class_weights = build_loaders(
        use_weighted_sampler=True
    )

    # ── model ──
    model = MobileNetV2(
        num_classes=config.NUM_CLASSES,
        width_mult=config.WIDTH_MULT,
        dropout=config.DROPOUT,
    ).to(device)
    print(f"[Model] Parameters : {model.count_parameters():,}")

    # ── loss, optimiser, scheduler ──
    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device)
    )
    optimizer = optim.Adam(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )
    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=config.LR_STEP_SIZE,
        gamma=config.LR_GAMMA,
    )
    scaler    = GradScaler(enabled=(device.type == "cuda"))

    # ── logging ──
    log_path = os.path.join(config.LOG_DIR, "training_log.csv")
    logger   = CSVLogger(log_path)
    stopper  = EarlyStopping(patience=10)

    best_val_acc = 0.0
    print(f"\n{'Epoch':>6}  {'T-Loss':>8}  {'T-Acc':>6}  "
          f"{'V-Loss':>8}  {'V-Acc':>6}  {'LR':>10}  {'Time':>6}")
    print("─" * 65)

    for epoch in range(1, config.EPOCHS + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device
        )
        val_loss, val_acc = evaluate(
            model, val_loader, criterion, device
        )
        scheduler.step()

        current_lr = scheduler.get_last_lr()[0]
        elapsed    = time.time() - t0

        logger.log(epoch, train_loss, train_acc, val_loss, val_acc, current_lr)

        print(f"{epoch:>6}  {train_loss:>8.4f}  {train_acc:>6.4f}  "
              f"{val_loss:>8.4f}  {val_acc:>6.4f}  "
              f"{current_lr:>10.2e}  {elapsed:>5.1f}s")

        # ── save best model ──
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "epoch"     : epoch,
                "model_state": model.state_dict(),
                "opt_state" : optimizer.state_dict(),
                "val_acc"   : val_acc,
                "val_loss"  : val_loss,
            }, config.BEST_MODEL)
            print(f"         ↑ Best model saved  (val_acc={val_acc:.4f})")

        # ── periodic checkpoint ──
        if epoch % config.SAVE_EVERY == 0:
            ckpt_path = os.path.join(
                config.CHECKPOINT_DIR, f"checkpoint_epoch{epoch:03d}.pth"
            )
            torch.save(model.state_dict(), ckpt_path)

        # ── early stopping ──
        if stopper.step(val_loss):
            print(f"\n[EarlyStopping] No improvement for "
                  f"{stopper.patience} epochs. Stopping.")
            break

    print(f"\n[Train] Done.  Best val_acc = {best_val_acc:.4f}")
    print(f"[Train] Log saved to {log_path}")
    print(f"[Train] Best model  : {config.BEST_MODEL}")


if __name__ == "__main__":
    main()