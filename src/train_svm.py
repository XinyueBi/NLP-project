"""
train_svm.py
============
Train SVM classifier on pre-extracted LFCC statistical features
for the E1 experiment (LFCC-stat + SVM).

Pipeline:
  1. Load pre-extracted .npy features (from extract_lfcc_stats.py)
  2. StandardScaler: fit on train, transform all splits
  3. Train SVM with class_weight='balanced' for class imbalance
  4. Evaluate on dev → record EER for reference
  5. Evaluate on eval → generate full results + plots

Note:
  SVM has no native early stopping. Model selection is done via fixed
  hyperparameters chosen to match E2's LFCC-stat feature set, so the
  E1 vs E2 comparison isolates the classifier choice (SVM vs XGBoost).

Usage:
    python src/train_svm.py \\
        --features-dir "C:\\Users\\17811\\Desktop\\NLP\\features\\lfcc_stats" \\
        --output-dir "C:\\Users\\17811\\Desktop\\NLP\\E1"
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")

import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Add parent directory so we can import from src/
sys.path.insert(0, os.path.dirname(__file__))
from metrics import compute_metrics, compute_eer
from evaluate import per_attack_analysis, plot_roc_curve, plot_confusion_matrix, plot_per_attack_eer


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train SVM on LFCC statistical features (E1)"
    )
    parser.add_argument(
        "--features-dir", type=str, required=True,
        help="Directory containing pre-extracted .npy feature files"
    )
    parser.add_argument(
        "--output-dir", type=str, required=True,
        help="Directory to save model, results, and plots"
    )
    parser.add_argument(
        "--kernel", type=str, default="rbf",
        choices=["rbf", "linear", "poly"],
        help="SVM kernel (default: rbf)"
    )
    parser.add_argument(
        "--C", type=float, default=1.0,
        help="SVM regularization parameter (default: 1.0)"
    )
    parser.add_argument(
        "--gamma", type=str, default="scale",
        help="RBF kernel coefficient: 'scale', 'auto', or a float (default: scale)"
    )
    return parser.parse_args()


def load_features(features_dir, split_name):
    """Load pre-extracted features, labels, and system_ids for a split."""
    features = np.load(os.path.join(features_dir, f"{split_name}_features.npy"))
    labels = np.load(os.path.join(features_dir, f"{split_name}_labels.npy"))
    system_ids = np.load(os.path.join(features_dir, f"{split_name}_system_ids.npy"),
                         allow_pickle=True)
    return features, labels, system_ids


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 60)
    print("E1: LFCC-stat + SVM")
    print("=" * 60)
    print(f"Features dir: {args.features_dir}")
    print(f"Output dir:   {args.output_dir}")
    print(f"Kernel:       {args.kernel}")
    print(f"C:            {args.C}")
    print(f"Gamma:        {args.gamma}")
    print()

    # ============================================================
    # 1. Load pre-extracted features
    # ============================================================
    print("Loading features...")
    train_features, train_labels, _ = load_features(args.features_dir, "train")
    dev_features, dev_labels, dev_system_ids = load_features(args.features_dir, "dev")
    eval_features, eval_labels, eval_system_ids = load_features(args.features_dir, "eval")

    print(f"  Train: {train_features.shape} (bonafide={np.sum(train_labels==0)}, spoof={np.sum(train_labels==1)})")
    print(f"  Dev:   {dev_features.shape}")
    print(f"  Eval:  {eval_features.shape}")

    # ============================================================
    # 2. StandardScaler: fit on train only
    # ============================================================
    print("\nFitting StandardScaler on train set...")
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_features)
    dev_scaled = scaler.transform(dev_features)
    eval_scaled = scaler.transform(eval_features)

    scaler_path = os.path.join(args.output_dir, "standard_scaler.joblib")
    joblib.dump(scaler, scaler_path)
    print(f"  Scaler saved to {scaler_path}")

    # ============================================================
    # 3. Configure and train SVM
    # ============================================================
    try:
        gamma = float(args.gamma)
    except ValueError:
        gamma = args.gamma  # 'scale' or 'auto'

    svm_params = {
        "kernel": args.kernel,
        "C": args.C,
        "gamma": gamma,
        "class_weight": "balanced",
        "probability": True,
        "cache_size": 2000,
        "random_state": 42,
    }

    print(f"\nTraining SVM...")
    print(f"  Params: {svm_params}")
    print(f"  (SVM has no early stopping; this may take a while on large feature sets)")

    train_start = time.time()
    model = SVC(**svm_params)
    model.fit(train_scaled, train_labels)
    train_time = time.time() - train_start
    print(f"  Training completed in {train_time:.1f}s")
    print(f"  Support vectors: {model.n_support_}")

    model_path = os.path.join(args.output_dir, "svm_model.joblib")
    joblib.dump(model, model_path)
    print(f"  Model saved to {model_path}")

    # ============================================================
    # 4. Evaluate on Dev
    # ============================================================
    print("\n--- Dev Evaluation ---")
    dev_probs = model.predict_proba(dev_scaled)[:, 1]
    dev_metrics = compute_metrics(dev_labels.tolist(), dev_probs.tolist())

    print(f"  Dev EER:  {dev_metrics['eer']*100:.2f}%")
    print(f"  Dev AUC:  {dev_metrics['auc']:.4f}")
    print(f"  Dev F1:   {dev_metrics['f1']:.4f}")

    dev_results_path = os.path.join(args.output_dir, "dev_results.json")
    with open(dev_results_path, "w") as f:
        json.dump(dev_metrics, f, indent=2)

    # ============================================================
    # 5. Evaluate on Eval
    # ============================================================
    print("\n--- Eval Evaluation ---")
    eval_probs = model.predict_proba(eval_scaled)[:, 1]
    eval_metrics = compute_metrics(eval_labels.tolist(), eval_probs.tolist())

    print(f"  Eval EER:       {eval_metrics['eer']*100:.2f}%")
    print(f"  Eval AUC:       {eval_metrics['auc']:.4f}")
    print(f"  Eval Accuracy:  {eval_metrics['accuracy']*100:.2f}%")
    print(f"  Eval Precision: {eval_metrics['precision']:.4f}")
    print(f"  Eval Recall:    {eval_metrics['recall']:.4f}")
    print(f"  Eval F1:        {eval_metrics['f1']:.4f}")

    # ============================================================
    # 6. Per-Attack Analysis
    # ============================================================
    print("\nPer-Attack EER Breakdown:")
    print("-" * 40)
    attack_results = per_attack_analysis(
        eval_labels.tolist(), eval_probs.tolist(), eval_system_ids.tolist()
    )
    for attack_id, result in sorted(attack_results.items()):
        eer_pct = result["eer"] * 100
        print(f"  {attack_id}: EER = {eer_pct:6.2f}% (n={result['count']})")

    # ============================================================
    # 7. Generate Plots
    # ============================================================
    print("\nGenerating plots...")
    plot_roc_curve(
        eval_labels.tolist(), eval_probs.tolist(),
        os.path.join(args.output_dir, "roc_curve.png")
    )
    plot_confusion_matrix(
        eval_labels.tolist(), eval_probs.tolist(), eval_metrics["eer_threshold"],
        os.path.join(args.output_dir, "confusion_matrix.png")
    )
    if attack_results:
        plot_per_attack_eer(
            attack_results,
            os.path.join(args.output_dir, "per_attack_eer.png")
        )

    # ============================================================
    # 8. Save Results
    # ============================================================
    results = {
        "overall": eval_metrics,
        "per_attack": {k: {kk: float(vv) for kk, vv in v.items()}
                       for k, v in attack_results.items()},
        "dev_eer": dev_metrics["eer"],
        "dev_auc": dev_metrics["auc"],
        "n_support_vectors": [int(x) for x in model.n_support_],
        "eval_set_size": len(eval_labels),
        "config_used": {
            "method": "LFCC-stat + SVM",
            "feature_type": "lfcc_stats (mean+std, 120-dim)",
            "features_dir": args.features_dir,
        },
    }
    results_path = os.path.join(args.output_dir, "eval_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    run_config = {
        "experiment": "E1",
        "method": "LFCC-stat + SVM",
        "feature_dim": int(train_features.shape[1]),
        "svm_params": {
            "kernel": args.kernel,
            "C": args.C,
            "gamma": str(gamma),
            "class_weight": "balanced",
            "probability": True,
            "random_state": 42,
        },
        "n_support_vectors": [int(x) for x in model.n_support_],
        "scaler": "StandardScaler (fit on train)",
        "scaler_path": scaler_path,
        "train_samples": int(len(train_labels)),
        "dev_samples": int(len(dev_labels)),
        "eval_samples": int(len(eval_labels)),
        "training_time_seconds": round(train_time, 2),
    }
    config_path = os.path.join(args.output_dir, "run_config.json")
    with open(config_path, "w") as f:
        json.dump(run_config, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"E1 Complete!")
    print(f"  Eval EER: {eval_metrics['eer']*100:.2f}%")
    print(f"  Eval AUC: {eval_metrics['auc']:.4f}")
    print(f"  Eval F1:  {eval_metrics['f1']:.4f}")
    print(f"  Results saved to: {args.output_dir}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
