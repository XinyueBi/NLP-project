"""
create_mini_dataset.py
======================
Extracts a small, balanced subset from the full ASVspoof 2019 LA dataset
for rapid pipeline testing and development.

Sampling Strategy:
  - Train: 200 bonafide + 600 spoof (100 per attack A01-A06) = 800 total
  - Dev:   200 bonafide + 600 spoof (100 per attack A01-A06) = 800 total
  - Eval:  200 bonafide + 650 spoof (50 per attack A07-A19)  = 850 total

This gives enough diversity to test the full pipeline while keeping data < 500 MB.

Full dataset location:  D:\\NLP_data\\archive\\LA\\LA
Mini dataset output:    C:\\Users\\17811\\Desktop\\NLP\\data\\mini_LA
"""

import os
import shutil
import random
from collections import defaultdict

random.seed(42)  # Reproducibility

# ============================================================
# Paths
# ============================================================
FULL_DATA_ROOT = r"D:\NLP_data\archive\LA\LA"
MINI_DATA_ROOT = r"C:\Users\17811\Desktop\NLP\data\mini_LA"

PROTOCOL_DIR = os.path.join(FULL_DATA_ROOT, "ASVspoof2019_LA_cm_protocols")
MINI_PROTOCOL_DIR = os.path.join(MINI_DATA_ROOT, "ASVspoof2019_LA_cm_protocols")

SPLITS = {
    "train": {
        "protocol_file": "ASVspoof2019.LA.cm.train.trn.txt",
        "audio_dir": "ASVspoof2019_LA_train",
        "num_bonafide": 200,
        "num_spoof_per_attack": 100,
    },
    "dev": {
        "protocol_file": "ASVspoof2019.LA.cm.dev.trl.txt",
        "audio_dir": "ASVspoof2019_LA_dev",
        "num_bonafide": 200,
        "num_spoof_per_attack": 100,
    },
    "eval": {
        "protocol_file": "ASVspoof2019.LA.cm.eval.trl.txt",
        "audio_dir": "ASVspoof2019_LA_eval",
        "num_bonafide": 200,
        "num_spoof_per_attack": 50,
    },
}


def parse_protocol(filepath):
    """Parse a CM protocol file and return list of entries.

    Each entry is a dict with keys:
      speaker_id, audio_file, unused, system_id, key
    """
    entries = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            entries.append({
                "speaker_id": parts[0],
                "audio_file": parts[1],
                "unused": parts[2],
                "system_id": parts[3],
                "key": parts[4],
            })
    return entries


def sample_subset(entries, num_bonafide, num_spoof_per_attack):
    """Sample a balanced subset from the entries."""
    bonafide = [e for e in entries if e["key"] == "bonafide"]
    spoof_by_attack = defaultdict(list)
    for e in entries:
        if e["key"] == "spoof":
            spoof_by_attack[e["system_id"]].append(e)

    # Sample bonafide
    sampled_bonafide = random.sample(bonafide, min(num_bonafide, len(bonafide)))

    # Sample spoof per attack type
    sampled_spoof = []
    for attack_id, attack_entries in sorted(spoof_by_attack.items()):
        n = min(num_spoof_per_attack, len(attack_entries))
        sampled_spoof.extend(random.sample(attack_entries, n))

    return sampled_bonafide + sampled_spoof


def write_protocol(entries, filepath):
    """Write protocol entries back to a text file."""
    with open(filepath, "w", encoding="utf-8") as f:
        for e in entries:
            line = f"{e['speaker_id']} {e['audio_file']} {e['unused']} {e['system_id']} {e['key']}\n"
            f.write(line)


def copy_audio_files(entries, src_audio_dir, dst_audio_dir):
    """Copy corresponding .flac audio files."""
    copied, skipped = 0, 0
    for e in entries:
        fname = e["audio_file"] + ".flac"
        src = os.path.join(src_audio_dir, "flac", fname)
        dst = os.path.join(dst_audio_dir, "flac", fname)
        if os.path.exists(src):
            shutil.copy2(src, dst)
            copied += 1
        else:
            skipped += 1
    return copied, skipped


def main():
    print("=" * 60)
    print("Creating Mini ASVspoof 2019 LA Dataset")
    print("=" * 60)
    print(f"Source: {FULL_DATA_ROOT}")
    print(f"Destination: {MINI_DATA_ROOT}")
    print()

    for split_name, cfg in SPLITS.items():
        print(f"--- Processing: {split_name} ---")

        # Parse full protocol
        protocol_path = os.path.join(PROTOCOL_DIR, cfg["protocol_file"])
        entries = parse_protocol(protocol_path)
        print(f"  Full protocol entries: {len(entries)}")

        # Sample subset
        subset = sample_subset(entries, cfg["num_bonafide"], cfg["num_spoof_per_attack"])
        random.shuffle(subset)  # Shuffle for training

        bonafide_count = sum(1 for e in subset if e["key"] == "bonafide")
        spoof_count = sum(1 for e in subset if e["key"] == "spoof")
        print(f"  Sampled: {len(subset)} total ({bonafide_count} bonafide, {spoof_count} spoof)")

        # Count unique attacks
        attacks = set(e["system_id"] for e in subset if e["key"] == "spoof")
        print(f"  Attack types included: {sorted(attacks)}")

        # Write mini protocol
        mini_protocol_path = os.path.join(MINI_PROTOCOL_DIR, cfg["protocol_file"])
        write_protocol(subset, mini_protocol_path)
        print(f"  Protocol written: {mini_protocol_path}")

        # Copy audio files
        src_audio = os.path.join(FULL_DATA_ROOT, cfg["audio_dir"])
        dst_audio = os.path.join(MINI_DATA_ROOT, cfg["audio_dir"])
        copied, skipped = copy_audio_files(subset, src_audio, dst_audio)
        print(f"  Audio copied: {copied}, skipped: {skipped}")
        print()

    # Calculate total size of mini dataset
    total_size = 0
    for root, dirs, files in os.walk(MINI_DATA_ROOT):
        for f in files:
            total_size += os.path.getsize(os.path.join(root, f))
    print(f"Mini dataset total size: {total_size / (1024*1024):.1f} MB")
    print("Done!")


if __name__ == "__main__":
    main()
