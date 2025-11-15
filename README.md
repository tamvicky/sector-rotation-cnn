# Clustered CNN for US Stock Sector Rotation Prediction

Deep learning model using multi-cluster 3D CNNs to predict sector rotation in US equity markets (9 sector ETFs).

## Overview

This repository implements a hierarchical clustered CNN architecture that combines:
- **Momentum Cluster (3D CNN)**: Per-asset and cross-asset temporal patterns with group-aware learning
- **Regime Cluster (1D CNN)**: Multi-window market regime detection (VIX, sentiment, breadth indicators)
- **Technical Cluster (2D CNN)**: Mean reversion signals from moving average deviations (optional)

The model predicts future excess returns (10-day or 20-day horizons) for sector rotation strategies.

## Quick Start

```bash
# Train with 10-day prediction horizon
python train.py --config config_momentum_regime_10days

# Train with 20-day prediction horizon
python train.py --config config_momentum_regime_20days
```

## Project Structure

```
sector_rotation_clustered_cnn/
├── train.py                          # Training entry point
├── src/
│   ├── config.py                     # Config loader (fail-fast, no defaults)
│   ├── config_momentum_regime_10days.py   # 10-day prediction config
│   ├── config_momentum_regime_20days.py   # 20-day prediction config
│   ├── model.py                      # Clustered CNN architecture
│   ├── data_loader.py                # Data pipeline and preprocessing
│   ├── train.py                      # Training loop and checkpointing
│   └── metrics.py                    # Evaluation metrics (Hit@k, Spearman, etc.)
├── data/                             # Market data (not included)
└── checkpoints/                      # Model checkpoints
```


