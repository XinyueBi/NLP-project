"""
extract_lfcc_stats.py
=====================
Extract LFCC statistical features (mean + std) from ASVspoof 2019 LA audio.

For each audio file:
  1. Load FLAC → pad/truncate to 4s (64000 samples)
  2. Compute LFCC → shape (1, 60, T)
  3. Compute mean and std along time axis → (60,) + (60,) = (120,)

The resulting 120-dim feature vectors are saved as .npy files, shared by
E1 (SVM) and E2 (XGBoost) experiments.

Usage:
    python src/extract_lfcc_stats.py \\
        --data-root "D:\\NLP_data\\archive\\LA\\LA" \\
        --output-dir "C:\\Users\\17811\\Desktop\\NLP\\features\\lfcc_stats"
"""

import os
import sys
import argparse
import time
import numpy as np
import torch
import torchaudio
import soundfile as sf

# Add parent directory so we can import from src/
sys.path.insert(0, os.path.dirname(__file__))
import config
from dataset import parse_protocol, pad_or_truncate


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract LFCC mean+std statistics for E1/E2 experiments"
    )
    parser.add_argument(
        "--data-root", type=str,
        default=config.FULL_DATA_ROOT,
        help="Path to ASVspoof 2019 LA dataset root"
    )
    parser.add_argument(
        "--output-dir", type=str,
        default=os.path.join(config.PROJECT_ROOT, "features", "lfcc_stats"),
        help="Directory to save extracted features"
    )
    return parser.parse_args()


def build_lfcc_extractor():
    """Build the torchaudio LFCC extractor using config parameters."""
    return torchaudio.transforms.LFCC(
        sample_rate=config.SAMPLE_RATE,
        n_filter=config.LFCC_N_FILTER,
        n_lfcc=config.LFCC_N_LFCC,
        speckwargs={
            "n_fft": config.LFCC_WIN_LENGTH,
            "win_length": config.LFCC_WIN_LENGTH,
            "hop_length": config.LFCC_HOP_LENGTH,
        },
    )


def extract_one(audio_path, lfcc_extractor):
    """Extract LFCC mean+std from a single audio file.

    Returns:
        np.ndarray of shape (120,) — [mean_0..mean_59, std_0..std_59]
    """
    # Load audio
    data, sr = sf.read(audio_path, dtype="float32")
    if data.ndim == 1:
        waveform = torch.from_numpy(data).unsqueeze(0)  # (1, samples)
    else:
        waveform = torch.from_numpy(data.T)

    # Resample if needed
    if sr != config.SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(sr, config.SAMPLE_RATE)
        waveform = resampler(waveform)

    # Ensure mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Pad or truncate to 4s
    waveform = pad_or_truncate(waveform, config.MAX_AUDIO_LEN)

    # LFCC extraction → (1, 60, T)
    lfcc = lfcc_extractor(waveform)

    # Statistics along time axis: (60,) each
    feat = lfcc.squeeze(0)  # (60, T)
    feat_mean = feat.mean(dim=1).numpy()   # (60,)
    feat_std = feat.std(dim=1).numpy()     # (60,)

    # Concatenate → (120,)
    return np.concatenate([feat_mean, feat_std])


def extract_split(entries, audio_dir, lfcc_extractor, split_name):
    """Extract features for an entire split (train/dev/eval).

    Returns:
        features: np.ndarray (N, 120)
        labels: np.ndarray (N,) int
        system_ids: list of str (N,)
    """
    n = len(entries)
    features = np.zeros((n, config.LFCC_N_LFCC * 2), dtype=np.float32)
    labels = np.zeros(n, dtype=np.int32)
    system_ids = []

    label_map = {"bonafide": 0, "spoof": 1}
    start_time = time.time()

    for i, entry in enumerate(entries):
        audio_path = os.path.join(audio_dir, entry["audio_file"] + ".flac")
        features[i] = extract_one(audio_path, lfcc_extractor)
        labels[i] = label_map[entry["key"]]
        system_ids.append(entry["system_id"])

        if (i + 1) % 1000 == 0 or (i + 1) == n:
            elapsed = time.time() - start_time
            rate = (i + 1) / elapsed
            eta = (n - i - 1) / rate if rate > 0 else 0
            print(f"  [{split_name}] {i+1}/{n} ({rate:.1f} samples/s, ETA: {eta:.0f}s)")

    return features, labels, system_ids


def main():
    args = parse_args()
    data_root = args.data_root
    output_dir = args.output_dir

    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("LFCC Statistical Feature Extraction")
    print("=" * 60)
    print(f"Data root:  {data_root}")
    print(f"Output dir: {output_dir}")
    print(f"LFCC dims:  {config.LFCC_N_LFCC} → stat vector: {config.LFCC_N_LFCC * 2}")
    print()

    # Build LFCC extractor
    lfcc_extractor = build_lfcc_extractor()

    # Define splits
    protocol_dir = os.path.join(data_root, "ASVspoof2019_LA_cm_protocols")
    splits = {
        "train": {
            "protocol": os.path.join(protocol_dir, "ASVspoof2019.LA.cm.train.trn.txt"),
            "audio_dir": os.path.join(data_root, "ASVspoof2019_LA_train", "flac"),
        },
        "dev": {
            "protocol": os.path.join(protocol_dir, "ASVspoof2019.LA.cm.dev.trl.txt"),
            "audio_dir": os.path.join(data_root, "ASVspoof2019_LA_dev", "flac"),
        },
        "eval": {
            "protocol": os.path.join(protocol_dir, "ASVspoof2019.LA.cm.eval.trl.txt"),
            "audio_dir": os.path.join(data_root, "ASVspoof2019_LA_eval", "flac"),
        },
    }

    total_start = time.time()

    for split_name, paths in splits.items():
        print(f"\n--- Extracting {split_name} ---")
        entries = parse_protocol(paths["protocol"])
        print(f"  Samples: {len(entries)}")

        features, labels, system_ids = extract_split(
            entries, paths["audio_dir"], lfcc_extractor, split_name
        )

        # Save
        np.save(os.path.join(output_dir, f"{split_name}_features.npy"), features)
        np.save(os.path.join(output_dir, f"{split_name}_labels.npy"), labels)
        np.save(os.path.join(output_dir, f"{split_name}_system_ids.npy"),
                np.array(system_ids, dtype=object))

        # Stats
        bonafide = np.sum(labels == 0)
        spoof = np.sum(labels == 1)
        print(f"  Saved: features={features.shape}, bonafide={bonafide}, spoof={spoof}")

    total_elapsed = time.time() - total_start
    print(f"\n{'=' * 60}")
    print(f"All features extracted in {total_elapsed/60:.1f} minutes")
    print(f"Saved to: {output_dir}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
