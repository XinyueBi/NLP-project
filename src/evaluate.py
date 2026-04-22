"""
evaluate.py
===========
Evaluation script for Audio Deepfake Detection.
Loads a trained model and evaluates on the eval set with per-attack breakdown.

Configuration is auto-restored from run_config.json saved during training,
preventing silent mismatches (e.g. evaluating a mel-trained model with LFCC).

Usage:
    python src/evaluate.py
"""

import os
import json
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict
from torch.utils.data import DataLoader
from sklearn.metrics import roc_curve, confusion_matrix, ConfusionMatrixDisplay

import config
from dataset import ASVspoofDataset
from model import build_model
from metrics import compute_metrics, compute_eer


def restore_config_from_run(output_dir):
    """Restore experiment config from run_config.json saved during training.

    This prevents silent mismatches when the user forgets to set env vars
    (e.g. evaluating a mel-trained model with LFCC features).

    Returns:
        True if config was restored/validated, False if no run_config found.
    """
    run_config_path = os.path.join(output_dir, "run_config.json")
    if not os.path.exists(run_config_path):
        print("WARNING: No run_config.json found. Using current environment config.")
        print("         This may cause feature/model mismatches!")
        return False

    with open(run_config_path, "r") as f:
        run_cfg = json.load(f)

    # Auto-correct feature_type
    saved_feature = run_cfg.get("feature_type")
    if saved_feature and saved_feature != config.FEATURE_TYPE:
        print(f"  [AUTO-CORRECT] feature_type: '{config.FEATURE_TYPE}' -> '{saved_feature}' (from run_config.json)")
        config.FEATURE_TYPE = saved_feature

    # Auto-correct model_name
    saved_model = run_cfg.get("model_name")
    if saved_model and saved_model != config.MODEL_NAME:
        print(f"  [AUTO-CORRECT] model_name: '{config.MODEL_NAME}' -> '{saved_model}' (from run_config.json)")
        config.MODEL_NAME = saved_model

    # Auto-correct data_root (needed for protocol/audio paths)
    saved_data_root = run_cfg.get("data_root")
    if saved_data_root and saved_data_root != config.DATA_ROOT:
        print(f"  [AUTO-CORRECT] data_root: '{config.DATA_ROOT}' -> '{saved_data_root}' (from run_config.json)")
        config.DATA_ROOT = saved_data_root
        # Recompute derived paths
        config.PROTOCOL_DIR = os.path.join(config.DATA_ROOT, "ASVspoof2019_LA_cm_protocols")
        config.EVAL_PROTOCOL = os.path.join(config.PROTOCOL_DIR, "ASVspoof2019.LA.cm.eval.trl.txt")
        config.EVAL_AUDIO_DIR = os.path.join(config.DATA_ROOT, "ASVspoof2019_LA_eval", "flac")

    print(f"  Restored config: feature_type={config.FEATURE_TYPE}, model={config.MODEL_NAME}")
    return True


def validate_checkpoint_config(checkpoint):
    """Cross-validate checkpoint config against current (possibly restored) config.

    Raises RuntimeError if critical mismatches are found.
    """
    ckpt_cfg = checkpoint.get("config", {})

    ckpt_feature = ckpt_cfg.get("feature_type")
    if ckpt_feature and ckpt_feature != config.FEATURE_TYPE:
        raise RuntimeError(
            f"FATAL: Checkpoint was trained with feature_type='{ckpt_feature}', "
            f"but current config has feature_type='{config.FEATURE_TYPE}'. "
            f"This would produce invalid results. Aborting."
        )

    ckpt_model = ckpt_cfg.get("model_name")
    if ckpt_model and ckpt_model != config.MODEL_NAME:
        raise RuntimeError(
            f"FATAL: Checkpoint was trained with model_name='{ckpt_model}', "
            f"but current config has model_name='{config.MODEL_NAME}'. "
            f"This would produce invalid results. Aborting."
        )


def per_attack_analysis(labels, scores, system_ids):
    """Compute EER broken down by attack type (system_id).

    Returns:
        dict: { attack_id: { eer, count, ... } }
    """
    # Group by attack type
    attack_data = defaultdict(lambda: {"labels": [], "scores": []})

    for label, score, sid in zip(labels, scores, system_ids):
        if sid == "-":
            sid = "bonafide"
        attack_data[sid]["labels"].append(label)
        attack_data[sid]["scores"].append(score)

    results = {}
    for sid, data in sorted(attack_data.items()):
        if sid == "bonafide":
            continue  # Skip bonafide-only group

        # For per-attack EER, we need bonafide + this specific attack
        # Collect all bonafide samples
        bf_labels = attack_data.get("bonafide", {}).get("labels", [])
        bf_scores = attack_data.get("bonafide", {}).get("scores", [])

        combined_labels = bf_labels + data["labels"]
        combined_scores = bf_scores + data["scores"]

        if len(set(combined_labels)) < 2:
            results[sid] = {"eer": float("nan"), "count": len(data["labels"])}
            continue

        eer, _ = compute_eer(combined_labels, combined_scores)
        results[sid] = {
            "eer": eer,
            "count": len(data["labels"]),
        }

    return results


def plot_roc_curve(labels, scores, save_path):
    """Plot and save ROC curve."""
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, "b-", linewidth=2, label="ROC Curve")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.3, label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curve — Audio Deepfake Detection", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  ROC curve saved to {save_path}")


def plot_confusion_matrix(labels, scores, threshold, save_path):
    """Plot and save confusion matrix at given threshold."""
    preds = (np.array(scores) >= threshold).astype(int)
    cm = confusion_matrix(labels, preds)

    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(cm, display_labels=["Bonafide", "Spoof"])
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title(f"Confusion Matrix (threshold={threshold:.4f}, at EER)", fontsize=13)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Confusion matrix saved to {save_path}")


def plot_per_attack_eer(attack_results, save_path):
    """Plot per-attack EER bar chart."""
    attacks = sorted(attack_results.keys())
    eers = [attack_results[a]["eer"] * 100 for a in attacks]

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(attacks, eers, color="steelblue", edgecolor="navy", alpha=0.85)

    # Add value labels on bars
    for bar, eer_val in zip(bars, eers):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{eer_val:.1f}%", ha="center", va="bottom", fontsize=9)

    ax.set_xlabel("Attack Type", fontsize=12)
    ax.set_ylabel("EER (%)", fontsize=12)
    ax.set_title("Per-Attack EER on Evaluation Set", fontsize=14)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Per-attack EER chart saved to {save_path}")


def main():
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Output dir: {config.OUTPUT_DIR}")

    # ============================================================
    # Restore config from training run (P1b fix)
    # ============================================================
    print("\nRestoring experiment config...")
    restore_config_from_run(config.OUTPUT_DIR)
    print(f"Data root: {config.DATA_ROOT}")
    print(f"Feature type: {config.FEATURE_TYPE}")
    print(f"Model: {config.MODEL_NAME}")

    # ============================================================
    # Load Model
    # ============================================================
    model_path = os.path.join(config.OUTPUT_DIR, "best_model.pth")
    if not os.path.exists(model_path):
        print(f"ERROR: No trained model found at {model_path}")
        print("Please run train.py first.")
        return

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    # Cross-validate checkpoint config against restored config
    validate_checkpoint_config(checkpoint)

    model = build_model().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Loaded model from epoch {checkpoint['epoch']} "
          f"(best EER: {checkpoint['best_eer']:.4f})")

    # ============================================================
    # Load Eval Dataset
    # ============================================================
    eval_ds = ASVspoofDataset(config.EVAL_PROTOCOL, config.EVAL_AUDIO_DIR)
    eval_loader = DataLoader(
        eval_ds, batch_size=config.BATCH_SIZE, shuffle=False,
        num_workers=config.NUM_WORKERS, pin_memory=True
    )
    print(f"Eval set size: {len(eval_ds)}")

    # ============================================================
    # Run Evaluation
    # ============================================================
    print("\nRunning evaluation...")
    model.eval()
    all_labels = []
    all_scores = []
    all_system_ids = []

    with torch.no_grad():
        for features, labels, system_ids, _ in eval_loader:
            features = features.to(device)
            outputs = model(features)
            probs = torch.softmax(outputs, dim=1)
            spoof_scores = probs[:, 1].cpu().numpy()

            all_labels.extend(labels.numpy().tolist())
            all_scores.extend(spoof_scores.tolist())
            all_system_ids.extend(system_ids)

    # ============================================================
    # Overall Metrics (all at EER threshold — P2 fix)
    # ============================================================
    metrics = compute_metrics(all_labels, all_scores)
    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print(f"(all binary metrics at EER threshold = {metrics['eer_threshold']:.4f})")
    print("=" * 50)
    print(f"  EER:       {metrics['eer']*100:.2f}%")
    print(f"  AUC:       {metrics['auc']:.4f}")
    print(f"  Accuracy:  {metrics['accuracy']*100:.2f}%")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1:        {metrics['f1']:.4f}")

    # ============================================================
    # Per-Attack Analysis
    # ============================================================
    print("\nPer-Attack EER Breakdown:")
    print("-" * 40)
    attack_results = per_attack_analysis(all_labels, all_scores, all_system_ids)
    for attack_id, result in sorted(attack_results.items()):
        eer_pct = result["eer"] * 100
        print(f"  {attack_id}: EER = {eer_pct:6.2f}% (n={result['count']})")

    # ============================================================
    # Save Plots (confusion matrix also at EER threshold)
    # ============================================================
    print("\nGenerating plots...")
    plot_roc_curve(all_labels, all_scores,
                   os.path.join(config.OUTPUT_DIR, "roc_curve.png"))
    plot_confusion_matrix(all_labels, all_scores, metrics["eer_threshold"],
                          os.path.join(config.OUTPUT_DIR, "confusion_matrix.png"))
    if attack_results:
        plot_per_attack_eer(attack_results,
                            os.path.join(config.OUTPUT_DIR, "per_attack_eer.png"))

    # ============================================================
    # Save Results JSON
    # ============================================================
    results = {
        "overall": metrics,
        "per_attack": {k: {kk: float(vv) for kk, vv in v.items()}
                       for k, v in attack_results.items()},
        "model_checkpoint": model_path,
        "eval_set_size": len(eval_ds),
        "config_used": {
            "feature_type": config.FEATURE_TYPE,
            "model_name": config.MODEL_NAME,
            "data_root": config.DATA_ROOT,
        },
    }
    results_path = os.path.join(config.OUTPUT_DIR, "eval_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nAll results saved to {results_path}")


if __name__ == "__main__":
    main()

