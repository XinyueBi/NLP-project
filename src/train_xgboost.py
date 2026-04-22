"""
train_xgboost.py
================
Train XGBoost classifier on pre-extracted LFCC statistical features
for the E2 experiment (LFCC-stat + XGBoost).

Pipeline:
  1. Load pre-extracted .npy features (from extract_lfcc_stats.py)
  2. StandardScaler: fit on train, transform all splits
  3. Train XGBoost with scale_pos_weight for class imbalance
  4. Evaluate on dev → record EER for model selection
  5. Evaluate on eval → generate full results + plots

Usage:
    python src/train_xgboost.py \\
        --features-dir "C:\\Users\\17811\\Desktop\\NLP\\features\\lfcc_stats" \\
        --output-dir "C:\\Users\\17811\\Desktop\\NLP\\E2"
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
from xgboost import XGBClassifier

# Add parent directory so we can import from src/
sys.path.insert(0, os.path.dirname(__file__))
from metrics import compute_metrics, compute_eer
from evaluate import per_attack_analysis, plot_roc_curve, plot_confusion_matrix, plot_per_attack_eer


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train XGBoost on LFCC statistical features (E2)"
    )
    parser.add_argument(
        "--features-dir", type=str, required=True,
        help="Directory containing pre-extracted .npy feature files"
    )
    parser.add_argument(
        "--output-dir", type=str, required=True,
        help="Directory to save model, results, and plots"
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
    print("E2: LFCC-stat + XGBoost")
    print("=" * 60)
    print(f"Features dir: {args.features_dir}")
    print(f"Output dir:   {args.output_dir}")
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

    # Save scaler for reproducibility (P2 fix)
    scaler_path = os.path.join(args.output_dir, "standard_scaler.joblib")
    joblib.dump(scaler, scaler_path)
    print(f"  Scaler saved to {scaler_path}")

    # ============================================================
    # 3. Configure and train XGBoost
    # ============================================================
    bonafide_count = np.sum(train_labels == 0)
    spoof_count = np.sum(train_labels == 1)
    scale_pos_weight = bonafide_count / spoof_count  # ~0.113

    early_stopping_rounds = 30

    xgb_params = {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "scale_pos_weight": scale_pos_weight,
        "random_state": 42,
        "n_jobs": -1,
        "verbosity": 1,
        "early_stopping_rounds": early_stopping_rounds,
    }

    print(f"\nTraining XGBoost...")
    print(f"  scale_pos_weight: {scale_pos_weight:.4f} (bonafide/spoof = {bonafide_count}/{spoof_count})")
    print(f"  n_estimators (max): {xgb_params['n_estimators']}")
    print(f"  max_depth: {xgb_params['max_depth']}")
    print(f"  early_stopping_rounds: {early_stopping_rounds}")

    train_start = time.time()
    model = XGBClassifier(**xgb_params)
    model.fit(
        train_scaled, train_labels,
        eval_set=[(dev_scaled, dev_labels)],
        verbose=50,
    )
    train_time = time.time() - train_start
    best_iteration = model.best_iteration  # dev-optimal boosting round
    print(f"  Training completed in {train_time:.1f}s")
    print(f"  Best iteration (dev): {best_iteration} / {xgb_params['n_estimators']}")

    # Save model (at best iteration)
    model_path = os.path.join(args.output_dir, "xgboost_model.json")
    model.save_model(model_path)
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

    # Save dev results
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
        "best_iteration": best_iteration,
        "eval_set_size": len(eval_labels),
        "config_used": {
            "method": "LFCC-stat + XGBoost",
            "feature_type": "lfcc_stats (mean+std, 120-dim)",
            "features_dir": args.features_dir,
        },
    }
    results_path = os.path.join(args.output_dir, "eval_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    # Save run config
    run_config = {
        "experiment": "E2",
        "method": "LFCC-stat + XGBoost",
        "feature_dim": train_features.shape[1],
        "xgboost_params": {k: v for k, v in xgb_params.items()
                           if k not in ("verbosity",)},
        "best_iteration": best_iteration,
        "scaler": "StandardScaler (fit on train)",
        "scaler_path": scaler_path,
        "train_samples": len(train_labels),
        "dev_samples": len(dev_labels),
        "eval_samples": len(eval_labels),
        "training_time_seconds": round(train_time, 2),
    }
    config_path = os.path.join(args.output_dir, "run_config.json")
    with open(config_path, "w") as f:
        json.dump(run_config, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"E2 Complete!")
    print(f"  Eval EER: {eval_metrics['eer']*100:.2f}%")
    print(f"  Eval AUC: {eval_metrics['auc']:.4f}")
    print(f"  Eval F1:  {eval_metrics['f1']:.4f}")
    print(f"  Results saved to: {args.output_dir}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
