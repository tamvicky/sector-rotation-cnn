"""
Training script for Clustered CNN
"""
import os
import sys
import argparse
import importlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from datetime import datetime

# Set random seeds for reproducibility
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_checkpoint(model, optimizer, epoch, metrics, checkpoint_path):
    """Save model checkpoint"""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics
    }, checkpoint_path)
    print(f"Checkpoint saved: {checkpoint_path}")


def save_predictions_to_csv(predictions, actuals, output_path, assets=None):
    """
    Save predictions and actuals to CSV

    Args:
        predictions: [N, Assets] array
        actuals: [N, Assets] array
        output_path: Path to save CSV
        assets: List of asset names
    """
    from src import config

    if assets is None:
        assets = config.ASSETS

    n_samples, n_assets = predictions.shape

    # Create dataframe
    rows = []
    for i in range(n_samples):
        pred_rank = np.argsort(predictions[i])[::-1]  # Descending order
        actual_rank = np.argsort(actuals[i])[::-1]

        for j in range(n_assets):
            rows.append({
                'sample_idx': i,
                'asset': assets[j],
                'pred_return': predictions[i, j],
                'actual_return': actuals[i, j],
                'pred_rank': int(np.where(pred_rank == j)[0][0]) + 1,
                'actual_rank': int(np.where(actual_rank == j)[0][0]) + 1
            })

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print(f"Predictions saved: {output_path}")


def evaluate_best_checkpoints(exp_name, test_loader, device, exp_dir):
    """
    Evaluate all 3 best checkpoints on test set

    Args:
        exp_name: Experiment name
        test_loader: Test data loader
        device: Device to run evaluation on
        exp_dir: Experiment directory to save results
    """
    # Import config and modules (using dynamically loaded config)
    from src import config
    from src.model import ClusteredCNN
    from src.metrics import evaluate_model, compute_top1_asset_distribution

    checkpoint_paths = {
        'Best R²': os.path.join(config.CHECKPOINT_DIR, f"{exp_name}_best_r2.pth"),
        'Best Spearman': os.path.join(config.CHECKPOINT_DIR, f"{exp_name}_best_spearman.pth"),
        'Best Top3 Any Match': os.path.join(config.CHECKPOINT_DIR, f"{exp_name}_best_top3_any_match.pth")
    }

    print("\n" + "="*70)
    print("Evaluating Best Checkpoints on Test Set")
    print("="*70)

    results = []

    for name, ckpt_path in checkpoint_paths.items():
        if not os.path.exists(ckpt_path):
            print(f"\nERROR:  {name}: Checkpoint not found")
            continue

        # Load checkpoint (weights_only=False to support older checkpoints)
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)

        # Create model and load weights
        # IMPORTANT: Must match training configuration!
        model = ClusteredCNN(
            n_assets=len(config.ASSETS),
            n_regime_features=10
        ).to(device)
        model.load_state_dict(checkpoint['model_state_dict'])

        # Evaluate
        metrics, preds, actuals = evaluate_model(model, test_loader, device)

        # Compute asset distribution
        dist_count, dist_pct = compute_top1_asset_distribution(preds, asset_names=config.ASSETS)

        print(f"\n{name}:")
        print(f"  Saved at Epoch: {checkpoint['epoch']}")
        print(f"  Test R²: {metrics['r2']:.6f}")
        print(f"  Test Spearman: {metrics['spearman']:.6f}")
        print(f"  Test Hit@1: {metrics['hit@1']:.4f} | Hit@3: {metrics['hit@3']:.4f} | Hit@5: {metrics['hit@5']:.4f}")
        print(f"  Test Top3 Any Match: {metrics['top3_any_match']:.4f}")
        print(f"  Test Precision@3: {metrics['precision@3']:.4f} | F1@3: {metrics['f1@3']:.4f}")
        print(f"  Test Realized Return@1: {metrics['realized_return@1']:.6f}%")
        print(f"  Test Positive Rate@1: {metrics['positive_rate@1']:.4f}")

        # Display top-1 asset distribution
        print(f"  Top-1 Predictions Distribution:")
        for asset in config.ASSETS:
            print(f"    {asset}: {dist_pct[asset]:5.1f}% ({dist_count[asset]:3d} times)")

        results.append({
            'checkpoint': name,
            'epoch': checkpoint['epoch'],
            **metrics
        })

        # Save predictions for this checkpoint
        save_predictions_to_csv(
            preds, actuals,
            os.path.join(exp_dir, f'test_predictions_{name.lower().replace(" ", "_").replace("²", "2")}.csv'),
            assets=config.ASSETS
        )

        # Save asset distribution for this checkpoint
        dist_df = pd.DataFrame({
            'asset': config.ASSETS,
            'count': [dist_count[asset] for asset in config.ASSETS],
            'percentage': [dist_pct[asset] for asset in config.ASSETS]
        })
        dist_df.to_csv(
            os.path.join(exp_dir, f'asset_distribution_{name.lower().replace(" ", "_").replace("²", "2")}.csv'),
            index=False
        )

    # Summary comparison
    if results:
        print("\n" + "="*70)
        print("Checkpoint Comparison Summary")
        print("="*70)

        df = pd.DataFrame(results)

        # Display key metrics (note: realized_return@1 is in percentage points)
        print("\nNote: realized_return@1 is in percentage points (e.g., 2.5 = 2.5%)\n")
        print(df[['checkpoint', 'epoch', 'r2', 'spearman', 'hit@3', 'top3_any_match', 'realized_return@1', 'positive_rate@1']].to_string(index=False))

        # Find best on test set
        best_hit3_idx = df['hit@3'].idxmax()
        best_spearman_idx = df['spearman'].idxmax()
        best_return_idx = df['realized_return@1'].idxmax()

        print(f"\nBest Test Hit@3: {df.iloc[best_hit3_idx]['checkpoint']} ({df.iloc[best_hit3_idx]['hit@3']:.4f})")
        print(f"Best Test Spearman: {df.iloc[best_spearman_idx]['checkpoint']} ({df.iloc[best_spearman_idx]['spearman']:.4f})")
        print(f"Best Test Return@1: {df.iloc[best_return_idx]['checkpoint']} ({df.iloc[best_return_idx]['realized_return@1']:.6f}%)")

        # Save comparison
        comparison_path = os.path.join(exp_dir, 'checkpoint_comparison.csv')
        df.to_csv(comparison_path, index=False)
        print(f"\n✓ Comparison saved: {comparison_path}")

    print("\n" + "="*70)


def train_epoch(model, train_loader, criterion, optimizer, device):
    """
    Train for one epoch

    Args:
        model: The neural network model
        train_loader: Training data loader
        criterion: Loss function (MAE or MSE from config)
        optimizer: Optimizer
        device: Device to train on

    Returns:
        float: Average loss for the epoch
    """
    from src import config  # Import config (using dynamically loaded config)

    model.train()
    total_loss = 0

    for momentum_data, regime_data, technical_data, target in train_loader:
        momentum_data = momentum_data.to(device)
        regime_data = regime_data.to(device)
        technical_data = technical_data.to(device) if technical_data is not None else None
        target = target.to(device)

        # Forward pass
        predictions = model(momentum_data, regime_data, technical_data)

        # Compute loss (MAE or MSE based on config)
        loss = criterion(predictions, target)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRADIENT_CLIP)

        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(train_loader)


def main():
    # Import config and modules (after they've been dynamically loaded in __main__)
    from src import config
    from src.data_loader import create_dataloaders
    from src.model import ClusteredCNN
    from src.metrics import evaluate_model, compute_top1_asset_distribution
    
    # DEBUG: Print what config is actually loaded
    # print(f"\n🔍 DEBUG: Config module: {config.__file__}")
    # print(f"🔍 DEBUG: USE_MOMENTUM={config.USE_MOMENTUM_CLUSTER}")
    # print(f"🔍 DEBUG: USE_TECHNICAL={config.USE_TECHNICAL_CLUSTER}")
    # print(f"🔍 DEBUG: USE_REGIME={config.USE_REGIME_CLUSTER}")

    # Setup
    set_seed(config.RANDOM_SEED)

    # Validate configuration
    print("\n=== Validating Configuration ===")
    try:
        config.validate_config()
        #print("✓ Configuration validated successfully")
    except ValueError as e:
        print(f"✗ Configuration error: {e}")
        return

    # Create directories
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)

    # Experiment timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    exp_name = f"separate_clusters_mae_{timestamp}"
    exp_dir = os.path.join(config.OUTPUT_DIR, exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load data
    print("\n=== Loading Data ===")
    print(f"Lookback window: {config.LOOKBACK_WINDOW} days")
    print(f"Prediction horizon: {config.TARGET_HORIZON} days")

    momentum_path = os.path.join(config.DATA_DIR, 'excess_return_1d_lags.csv')
    sentiment_path = os.path.join(config.DATA_DIR, 'sentiment_data.csv')
    macro_path = os.path.join(config.DATA_DIR, 'macro_data.csv')
    breadth_path = os.path.join(config.DATA_DIR, 'market_breadth.csv')
    target_path = os.path.join(config.DATA_DIR, f'future_exccess_return_{config.TARGET_HORIZON}d.csv')  # Dynamic horizon

    # Only set technical_path if technical cluster is enabled
    if config.USE_TECHNICAL_CLUSTER:
        technical_path = os.path.join(config.DATA_DIR, 'technical_data.csv')
    else:
        technical_path = None

    train_loader, val_loader, test_loader, scalers = create_dataloaders(
        momentum_path, sentiment_path, macro_path, breadth_path, target_path,
        technical_path=technical_path,
        batch_size=config.BATCH_SIZE
    )

    # Initialize model
    print("\n=== Initializing Model ===")
    model = ClusteredCNN(
        n_assets=len(config.ASSETS),
        n_regime_features=10
        # use_momentum, use_technical, use_regime will be read from config
    ).to(device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Print cluster-specific parameters
    if config.USE_MOMENTUM_CLUSTER:
        print(f"Momentum cluster params: {sum(p.numel() for p in model.momentum_cluster.parameters()):,}")
    if config.USE_TECHNICAL_CLUSTER:
        print(f"Technical cluster params: {sum(p.numel() for p in model.technical_cluster.parameters()):,}")
    if config.USE_REGIME_CLUSTER:
        print(f"Regime cluster params: {sum(p.numel() for p in model.regime_cluster.parameters()):,}")

    # Dynamic architecture description
    enabled_clusters = []
    if config.USE_MOMENTUM_CLUSTER:
        enabled_clusters.append("Momentum")
    if config.USE_TECHNICAL_CLUSTER:
        enabled_clusters.append("Technical")
    if config.USE_REGIME_CLUSTER:
        enabled_clusters.append("RegimeCNN")

    print(f"Architecture: {len(enabled_clusters)} Cluster{'s' if len(enabled_clusters) > 1 else ''} ({' + '.join(enabled_clusters)})")
    if config.USE_MOMENTUM_CLUSTER:
        print(f"  Momentum: [batch, 4, {config.LOOKBACK_WINDOW}, 9, {config.LOOKBACK_WINDOW}] - momentum + groups")
    if config.USE_TECHNICAL_CLUSTER:
        print(f"  Technical: [batch, 2, 9, {config.LOOKBACK_WINDOW}] - percent_off MAs")
    if config.USE_REGIME_CLUSTER:
        print(f"  Regime: [batch, 10, {config.LOOKBACK_WINDOW}] - temporal regime features")
    print(f"  Fusion: Concatenate features → FC layers")

    # Loss function selection from config
    if config.LOSS_FUNCTION == 'MAE':
        criterion = nn.L1Loss()  # Mean Absolute Error
        loss_name = 'MAE (L1Loss)'
    elif config.LOSS_FUNCTION == 'MSE':
        criterion = nn.MSELoss()  # Mean Squared Error
        loss_name = 'MSE (MSELoss)'
    else:
        raise ValueError(f"Unsupported loss function: {config.LOSS_FUNCTION}")

    # Optimizer with L2 regularization (weight decay)
    optimizer = optim.Adam(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY  # L2 regularization
    )

    print(f"\n=== Training Configuration ===")
    print(f"Batch Size: {config.BATCH_SIZE}")
    print(f"Dropout Rate: {config.DROPOUT_RATE}")
    print(f"Weight Decay (L2): {config.WEIGHT_DECAY}")
    print(f"Learning Rate: {config.LEARNING_RATE}")
    print(f"Gradient Clipping: {config.GRADIENT_CLIP}")
    print(f"Training Epochs: {config.NUM_EPOCHS}")

    # Count enabled clusters
    num_clusters = sum([config.USE_MOMENTUM_CLUSTER, config.USE_TECHNICAL_CLUSTER, config.USE_REGIME_CLUSTER])
    print(f"\nArchitecture: {num_clusters} Cluster{'s' if num_clusters > 1 else ''}")

    cluster_idx = 1
    if config.USE_MOMENTUM_CLUSTER:
        print(f"  • Cluster {cluster_idx}: Momentum (3D CNN) - hierarchical per-asset + cross-asset learning")
        print(f"    - Kernels: {config.MOMENTUM_KERNELS}")
        print(f"    - Features: {len(config.MOMENTUM_KERNELS) * config.MOMENTUM_FILTERS} dims")
        cluster_idx += 1

    if config.USE_TECHNICAL_CLUSTER:
        print(f"  • Cluster {cluster_idx}: Technical (3D CNN) - mean reversion signals per asset")
        print(f"    - Kernels: {config.TECHNICAL_KERNELS}")
        print(f"    - Features: {len(config.TECHNICAL_KERNELS) * config.TECHNICAL_FILTERS} dims")
        print(f"    - Indicators: percent_off_50ma, percent_off_200ma")
        cluster_idx += 1

    if config.USE_REGIME_CLUSTER:
        print(f"  • Cluster {cluster_idx}: Regime (1D CNN) - multi-window temporal patterns")
        print(f"    - Windows: {config.REGIME_WINDOWS}")
        print(f"    - Kernels per window: {config.REGIME_KERNELS}")
        print(f"    - Features: {len(config.REGIME_WINDOWS) * len(config.REGIME_KERNELS) * config.REGIME_FILTERS} dims")

    print(f"  • Fusion: Late concatenation of features → FC layers")
    print(f"\nLoss Function: {loss_name} for return prediction accuracy")
    print(f"Key Benefits: Multi-scale temporal patterns, balanced gradients across all clusters")

    # Training tracking
    best_r2 = -np.inf
    best_spearman = -np.inf
    best_top3_any_match = -np.inf

    train_losses = []
    val_metrics_history = []

    # Training loop
    print("\n=== Training ===")
    for epoch in range(1, config.NUM_EPOCHS + 1):
        # Train
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        train_losses.append(train_loss)

        # Validate
        val_metrics, val_preds, val_actuals = evaluate_model(model, val_loader, device)
        val_metrics_history.append(val_metrics)

        # Print progress
        if epoch % 10 == 0 or epoch == 1:
            print(f"\nEpoch {epoch}/{config.NUM_EPOCHS}")
            print(f"  Train Loss: {train_loss:.6f}")
            print(f"  Val R2: {val_metrics['r2']:.4f} | Spearman: {val_metrics['spearman']:.4f}")
            print(f"  Val Hit@1: {val_metrics['hit@1']:.4f} | Hit@3: {val_metrics['hit@3']:.4f} | Hit@5: {val_metrics['hit@5']:.4f}")
            print(f"  Val Top3 Any Match: {val_metrics['top3_any_match']:.4f}")
            print(f"  Val Precision@3: {val_metrics['precision@3']:.4f} | Recall@3: {val_metrics['recall@3']:.4f} | F1@3: {val_metrics['f1@3']:.4f}")
            print(f"  Val Realized Return@1: {val_metrics['realized_return@1']:.6f}% | Positive Rate@1: {val_metrics['positive_rate@1']:.4f}")

        # Save best checkpoints
        if val_metrics['r2'] > best_r2:
            best_r2 = val_metrics['r2']
            save_checkpoint(
                model, optimizer, epoch, val_metrics,
                os.path.join(config.CHECKPOINT_DIR, f"{exp_name}_best_r2.pth")
            )

        if val_metrics['spearman'] > best_spearman:
            best_spearman = val_metrics['spearman']
            save_checkpoint(
                model, optimizer, epoch, val_metrics,
                os.path.join(config.CHECKPOINT_DIR, f"{exp_name}_best_spearman.pth")
            )

        if val_metrics['top3_any_match'] > best_top3_any_match:
            best_top3_any_match = val_metrics['top3_any_match']
            save_checkpoint(
                model, optimizer, epoch, val_metrics,
                os.path.join(config.CHECKPOINT_DIR, f"{exp_name}_best_top3_any_match.pth")
            )

    # Final evaluation on test set
    print("\n=== Final Evaluation on Test Set ===")
    test_metrics, test_preds, test_actuals = evaluate_model(model, test_loader, device)

    print("\nTest Metrics:")
    for key, value in test_metrics.items():
        print(f"  {key}: {value:.6f}")

    # Save test predictions
    save_predictions_to_csv(
        test_preds, test_actuals,
        os.path.join(exp_dir, 'test_predictions.csv'),
        assets=config.ASSETS
    )

    # Save training history
    history_df = pd.DataFrame(val_metrics_history)
    history_df['epoch'] = range(1, config.NUM_EPOCHS + 1)
    history_df['train_loss'] = train_losses
    history_df.to_csv(os.path.join(exp_dir, 'training_history.csv'), index=False)

    # Evaluate all best checkpoints on test set
    evaluate_best_checkpoints(exp_name, test_loader, device, exp_dir)

    print(f"\n=== Training Complete ===")
    print(f"Results saved to: {exp_dir}")
    print(f"Best Validation R2: {best_r2:.4f}")
    print(f"Best Validation Spearman: {best_spearman:.4f}")
    print(f"Best Validation Top3 Any Match: {best_top3_any_match:.4f}")


if __name__ == '__main__':
    main()
