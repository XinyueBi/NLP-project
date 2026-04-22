"""
train.py
========
Training script for Audio Deepfake Detection.
Trains a model on ASVspoof 2019 LA with LFCC/Mel features.

Supports:
  - Early stopping based on dev EER
  - Smoke test mode (limited batches per epoch, via CLI flag only)
  - Per-epoch timing and ETA estimation
  - Run configuration saving for reproducibility

Usage:
    python src/train.py                  # Full training run
    python src/train.py --smoke-test 5   # Smoke test: 5 batches per epoch
"""

import os
import sys
import time
import json
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import config
from dataset import ASVspoofDataset, get_class_weights
from model import build_model
from metrics import compute_metrics


def parse_args():
    """Parse command-line arguments.

    Smoke test mode is intentionally a CLI-only flag (not an env var)
    to prevent accidental leakage across shell invocations.
    """
    parser = argparse.ArgumentParser(
        description="Train audio deepfake detection model"
    )
    parser.add_argument(
        "--smoke-test", type=int, default=0, metavar="N",
        help="Limit to N batches per epoch for pipeline validation (default: 0 = full run)"
    )
    return parser.parse_args()


def train_one_epoch(model, dataloader, criterion, optimizer, device, max_batches=0):
    """Train for one epoch. Returns average loss.

    Args:
        max_batches: If > 0, stop after this many batches (smoke test mode).
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    num_batches = len(dataloader) if max_batches <= 0 else min(max_batches, len(dataloader))

    for batch_idx, (features, labels, _, _) in enumerate(dataloader):
        if max_batches > 0 and batch_idx >= max_batches:
            break

        features = features.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(features)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * features.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        if (batch_idx + 1) % 50 == 0 or (batch_idx + 1) == num_batches:
            print(f"    Batch {batch_idx+1}/{num_batches}, "
                  f"Loss: {loss.item():.4f}")

    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


@torch.no_grad()
def evaluate(model, dataloader, criterion, device, max_batches=0):
    """Evaluate on dev/eval set. Returns loss, metrics dict, all labels/scores.

    Args:
        max_batches: If > 0, stop after this many batches (smoke test mode).
    """
    model.eval()
    total_loss = 0.0
    all_labels = []
    all_scores = []
    all_system_ids = []

    for batch_idx, (features, labels, system_ids, _) in enumerate(dataloader):
        if max_batches > 0 and batch_idx >= max_batches:
            break

        features = features.to(device)
        labels_dev = labels.to(device)

        outputs = model(features)
        loss = criterion(outputs, labels_dev)
        total_loss += loss.item() * features.size(0)

        # Softmax to get probabilities
        probs = torch.softmax(outputs, dim=1)
        spoof_scores = probs[:, 1].cpu().numpy()

        all_labels.extend(labels.numpy().tolist())
        all_scores.extend(spoof_scores.tolist())
        all_system_ids.extend(system_ids)

    avg_loss = total_loss / len(all_labels)
    metrics = compute_metrics(all_labels, all_scores)
    metrics["loss"] = avg_loss

    return metrics, all_labels, all_scores, all_system_ids


def save_run_config(output_dir):
    """Save the current run configuration for reproducibility."""
    run_config = {
        "data_root": config.DATA_ROOT,
        "feature_type": config.FEATURE_TYPE,
        "model_name": config.MODEL_NAME,
        "batch_size": config.BATCH_SIZE,
        "num_epochs": config.NUM_EPOCHS,
        "learning_rate": config.LEARNING_RATE,
        "weight_decay": config.WEIGHT_DECAY,
        "num_workers": config.NUM_WORKERS,
        "early_stopping_patience": config.EARLY_STOPPING_PATIENCE,
        "sample_rate": config.SAMPLE_RATE,
        "max_audio_len": config.MAX_AUDIO_LEN,
        "use_class_weight": config.USE_CLASS_WEIGHT,
    }
    config_path = os.path.join(output_dir, "run_config.json")
    with open(config_path, "w") as f:
        json.dump(run_config, f, indent=2)
    print(f"Run config saved to {config_path}")


def main():
    args = parse_args()
    smoke = args.smoke_test  # 0 = no limit (full run)

    # ============================================================
    # Setup
    # ============================================================
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Feature type: {config.FEATURE_TYPE}")
    print(f"Model: {config.MODEL_NAME}")
    print(f"Data root: {config.DATA_ROOT}")
    print(f"Output dir: {config.OUTPUT_DIR}")
    print(f"Early stopping patience: {config.EARLY_STOPPING_PATIENCE}")
    if smoke > 0:
        print(f"*** SMOKE TEST MODE: {smoke} batches per epoch ***")
    print()

    # Save run config
    save_run_config(config.OUTPUT_DIR)

    # ============================================================
    # Datasets & DataLoaders
    # ============================================================
    print("Loading datasets...")
    train_ds = ASVspoofDataset(config.TRAIN_PROTOCOL, config.TRAIN_AUDIO_DIR)
    dev_ds = ASVspoofDataset(config.DEV_PROTOCOL, config.DEV_AUDIO_DIR)

    print(f"  Train size: {len(train_ds)}")
    print(f"  Dev size:   {len(dev_ds)}")

    train_loader = DataLoader(
        train_ds, batch_size=config.BATCH_SIZE, shuffle=True,
        num_workers=config.NUM_WORKERS, pin_memory=True, drop_last=True,
        persistent_workers=(config.NUM_WORKERS > 0),
    )
    dev_loader = DataLoader(
        dev_ds, batch_size=config.BATCH_SIZE, shuffle=False,
        num_workers=config.NUM_WORKERS, pin_memory=True,
        persistent_workers=(config.NUM_WORKERS > 0),
    )

    # ============================================================
    # Model, Loss, Optimizer
    # ============================================================
    model = build_model().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Model parameters: {total_params:,}")

    # Class weights
    if config.USE_CLASS_WEIGHT:
        class_weights = get_class_weights(config.TRAIN_PROTOCOL).to(device)
        print(f"  Class weights: {class_weights.tolist()}")
    else:
        class_weights = None

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.NUM_EPOCHS
    )

    # ============================================================
    # Training Loop with Early Stopping
    # ============================================================
    best_eer = 1.0
    patience_counter = 0
    history = []
    total_train_time = 0.0

    print(f"\nStarting training for {config.NUM_EPOCHS} epochs...")
    print("=" * 70)

    for epoch in range(1, config.NUM_EPOCHS + 1):
        epoch_start = time.time()

        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, max_batches=smoke
        )

        # Evaluate on dev
        dev_metrics, _, _, _ = evaluate(
            model, dev_loader, criterion, device, max_batches=smoke
        )

        # Step scheduler
        scheduler.step()

        elapsed = time.time() - epoch_start
        total_train_time += elapsed

        # ETA estimation
        avg_epoch_time = total_train_time / epoch
        remaining_epochs = config.NUM_EPOCHS - epoch
        eta_seconds = avg_epoch_time * remaining_epochs
        eta_min = eta_seconds / 60.0

        # Log
        print(f"Epoch {epoch:02d}/{config.NUM_EPOCHS} ({elapsed:.1f}s, ETA: {eta_min:.1f}min) | "
              f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
              f"Dev Loss: {dev_metrics['loss']:.4f}, EER: {dev_metrics['eer']:.4f}, "
              f"AUC: {dev_metrics['auc']:.4f}")

        epoch_info = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "dev_loss": dev_metrics["loss"],
            "dev_eer": dev_metrics["eer"],
            "dev_auc": dev_metrics["auc"],
            "dev_f1": dev_metrics["f1"],
            "lr": optimizer.param_groups[0]["lr"],
            "elapsed_seconds": round(elapsed, 2),
            "total_time_seconds": round(total_train_time, 2),
        }
        history.append(epoch_info)

        # Save best model + early stopping check
        if dev_metrics["eer"] < best_eer:
            best_eer = dev_metrics["eer"]
            patience_counter = 0
            save_path = os.path.join(config.OUTPUT_DIR, "best_model.pth")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_eer": best_eer,
                "config": {
                    "feature_type": config.FEATURE_TYPE,
                    "model_name": config.MODEL_NAME,
                    "sample_rate": config.SAMPLE_RATE,
                    "max_audio_len": config.MAX_AUDIO_LEN,
                },
            }, save_path)
            print(f"  -> Saved best model (EER: {best_eer:.4f})")
        else:
            patience_counter += 1
            print(f"  -> No improvement ({patience_counter}/{config.EARLY_STOPPING_PATIENCE})")
            if patience_counter >= config.EARLY_STOPPING_PATIENCE:
                print(f"\n*** Early stopping triggered at epoch {epoch} ***")
                print(f"*** Best Dev EER: {best_eer:.4f} ***")
                break

    print("=" * 70)
    print(f"Training complete! Best Dev EER: {best_eer:.4f}")
    print(f"Total training time: {total_train_time/60:.1f} minutes")

    # Save training history
    history_path = os.path.join(config.OUTPUT_DIR, "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"Training history saved to {history_path}")


if __name__ == "__main__":
    main()

