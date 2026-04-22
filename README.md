# NLP Project: Audio Deepfake Detection

This repository contains code and selected experiment results for an audio deepfake detection project based on the ASVspoof 2019 LA benchmark.

The project studies a clear model progression:

| ID | Method | Input | Role |
| --- | --- | --- | --- |
| E1 | LFCC-stat + SVM | LFCC statistical features | Traditional baseline |
| E2 | LFCC-stat + XGBoost | LFCC statistical features | Stronger traditional baseline |
| E3 | log-Mel + Simple CNN | log-Mel spectrogram | Entry deep learning baseline |
| E4 | log-Mel + ResNet18 | log-Mel spectrogram | Stronger generic deep model |
| E5 | AASIST | Raw waveform | Domain-specific advanced model |

The core question is whether richer feature representations and stronger model architectures improve generalization to unseen spoofing attacks.

## Included in This Repository

This repository currently includes:

- Core source code in [src](src)
- Dependency list in [requirements.txt](requirements.txt)
- Full-result artifacts for:
  - [E2](E2): LFCC-stat + XGBoost
  - [E4](E4): log-Mel + ResNet18

The repository does not include raw datasets, derived full feature caches, or oversized training artifacts such as the E4 checkpoint file.

## Current Uploaded Experiments

### E2: LFCC-stat + XGBoost

- Input: 120-dim LFCC statistics (`mean + std`)
- Model: XGBoost with StandardScaler preprocessing
- Eval EER: `17.50%`
- Eval AUC: `0.9103`
- Eval F1: `0.8943`
- Key observation: fast and lightweight, but weak on hard unseen attacks such as `A17` and `A18`

Main files:

- [E2/E2_experiment_report.md](E2/E2_experiment_report.md)
- [E2/eval_results.json](E2/eval_results.json)
- [E2/xgboost_model.json](E2/xgboost_model.json)

### E4: log-Mel + ResNet18

- Input: 80-bin log-Mel spectrogram
- Model: single-channel ResNet18
- Eval EER: `6.68%`
- Eval AUC: `0.9672`
- Eval F1: `0.9616`
- Key observation: much stronger than the traditional baseline overall, but `A17` remains the major failure case

Main files:

- [E4/E4_experiment_report.md](E4/E4_experiment_report.md)
- [E4/eval_results.json](E4/eval_results.json)
- [E4/training_history.json](E4/training_history.json)

## Repository Structure

```text
.
|-- src/
|-- E2/
|-- E4/
|-- requirements.txt
`-- README.md
```

### Source Code

- `src/train.py`: neural model training
- `src/evaluate.py`: evaluation and visualization
- `src/model.py`: model definitions
- `src/dataset.py`: dataset loading and preprocessing
- `src/metrics.py`: EER, AUC, F1, per-attack metrics
- `src/extract_lfcc_stats.py`: LFCC statistical feature extraction
- `src/train_xgboost.py`: XGBoost baseline training
- `src/config.py`: experiment configuration

## Reproducibility Notes

- Dataset used for formal experiments: `ASVspoof 2019 LA (Full)`
- The dataset itself is not redistributed in this repository
- Some result JSON files still record local absolute paths from the original training environment
- E4 model weights are excluded from the repository because the checkpoint exceeds GitHub's normal file-size limit

## Summary

The current results already support the main project story:

- Traditional LFCC-stat + XGBoost provides a meaningful baseline
- log-Mel + ResNet18 significantly improves overall detection performance
- Unseen hard attacks, especially `A17`, remain an open problem and motivate the later AASIST stage
