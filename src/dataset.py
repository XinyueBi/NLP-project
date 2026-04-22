"""
dataset.py
==========
PyTorch Dataset for ASVspoof 2019 LA.
Handles protocol parsing, audio loading, padding/truncation, and feature extraction.
"""

import os
import torch
import torchaudio
import soundfile as sf
import numpy as np
from torch.utils.data import Dataset

import config


def parse_protocol(protocol_path):
    """Parse CM protocol file.

    Returns:
        list of dict: Each dict has keys:
            speaker_id, audio_file, system_id, key (bonafide/spoof)
    """
    entries = []
    with open(protocol_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            entries.append({
                "speaker_id": parts[0],
                "audio_file": parts[1],
                "system_id": parts[3],         # A01-A19 or '-'
                "key": parts[4],               # bonafide or spoof
            })
    return entries


def pad_or_truncate(waveform, target_length):
    """Pad (with zeros) or truncate waveform to target_length."""
    current_length = waveform.shape[-1]
    if current_length >= target_length:
        # Truncate from center
        start = (current_length - target_length) // 2
        waveform = waveform[..., start:start + target_length]
    else:
        # Pad with zeros
        pad_amount = target_length - current_length
        waveform = torch.nn.functional.pad(waveform, (0, pad_amount))
    return waveform


class ASVspoofDataset(Dataset):
    """ASVspoof 2019 LA Dataset.

    Args:
        protocol_path: Path to the protocol .txt file
        audio_dir: Path to the directory containing .flac files
        feature_type: 'lfcc', 'mel', or 'mfcc'
        max_len: Maximum audio length in samples
    """

    def __init__(self, protocol_path, audio_dir, feature_type=None, max_len=None):
        self.audio_dir = audio_dir
        self.feature_type = feature_type or config.FEATURE_TYPE
        self.max_len = max_len or config.MAX_AUDIO_LEN
        self.entries = parse_protocol(protocol_path)

        # Label mapping
        self.label_map = {"bonafide": 0, "spoof": 1}

        # Initialize feature extractors
        self._init_feature_extractor()

    def _init_feature_extractor(self):
        """Initialize the appropriate torchaudio feature extractor."""
        if self.feature_type == "lfcc":
            self.extractor = torchaudio.transforms.LFCC(
                sample_rate=config.SAMPLE_RATE,
                n_filter=config.LFCC_N_FILTER,
                n_lfcc=config.LFCC_N_LFCC,
                speckwargs={
                    "n_fft": config.LFCC_WIN_LENGTH,
                    "win_length": config.LFCC_WIN_LENGTH,
                    "hop_length": config.LFCC_HOP_LENGTH,
                },
            )
        elif self.feature_type == "mel":
            self.extractor = torchaudio.transforms.MelSpectrogram(
                sample_rate=config.SAMPLE_RATE,
                n_fft=config.MEL_N_FFT,
                win_length=config.MEL_WIN_LENGTH,
                hop_length=config.MEL_HOP_LENGTH,
                n_mels=config.MEL_N_MELS,
            )
        elif self.feature_type == "mfcc":
            self.extractor = torchaudio.transforms.MFCC(
                sample_rate=config.SAMPLE_RATE,
                n_mfcc=40,
                melkwargs={
                    "n_fft": config.MEL_N_FFT,
                    "win_length": config.MEL_WIN_LENGTH,
                    "hop_length": config.MEL_HOP_LENGTH,
                    "n_mels": config.MEL_N_MELS,
                },
            )
        else:
            raise ValueError(f"Unknown feature type: {self.feature_type}")

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        entry = self.entries[idx]

        # Load audio using soundfile (avoids torchcodec issues)
        audio_path = os.path.join(self.audio_dir, entry["audio_file"] + ".flac")
        data, sr = sf.read(audio_path, dtype="float32")
        # soundfile returns (samples,) for mono or (samples, channels) for stereo
        if data.ndim == 1:
            waveform = torch.from_numpy(data).unsqueeze(0)  # (1, samples)
        else:
            waveform = torch.from_numpy(data.T)  # (channels, samples)

        # Resample if needed (should already be 16kHz)
        if sr != config.SAMPLE_RATE:
            resampler = torchaudio.transforms.Resample(sr, config.SAMPLE_RATE)
            waveform = resampler(waveform)

        # Ensure mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # Pad or truncate
        waveform = pad_or_truncate(waveform, self.max_len)

        # Extract features -> shape: (1, n_features, time_frames)
        features = self.extractor(waveform)

        # Apply log scaling for mel spectrogram
        if self.feature_type == "mel":
            features = torch.log(features + 1e-9)

        # Label
        label = self.label_map[entry["key"]]

        return features, label, entry["system_id"], entry["audio_file"]


def get_class_weights(protocol_path):
    """Calculate inverse frequency class weights for imbalanced data."""
    entries = parse_protocol(protocol_path)
    bonafide_count = sum(1 for e in entries if e["key"] == "bonafide")
    spoof_count = sum(1 for e in entries if e["key"] == "spoof")
    total = bonafide_count + spoof_count

    # Inverse frequency
    w_bonafide = total / (2.0 * bonafide_count)
    w_spoof = total / (2.0 * spoof_count)

    return torch.FloatTensor([w_bonafide, w_spoof])


if __name__ == "__main__":
    # Quick test: load one sample
    print("Testing dataset loading...")
    ds = ASVspoofDataset(config.TRAIN_PROTOCOL, config.TRAIN_AUDIO_DIR)
    print(f"Dataset size: {len(ds)}")
    features, label, system_id, audio_file = ds[0]
    print(f"Features shape: {features.shape}")
    print(f"Label: {label} ({'bonafide' if label == 0 else 'spoof'})")
    print(f"System ID: {system_id}, Audio: {audio_file}")

    # Test class weights
    weights = get_class_weights(config.TRAIN_PROTOCOL)
    print(f"Class weights: bonafide={weights[0]:.3f}, spoof={weights[1]:.3f}")
