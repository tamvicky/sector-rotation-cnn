"""
Evaluation metrics for sector rotation prediction
"""
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import r2_score, precision_score, recall_score, f1_score


def compute_r2(y_true, y_pred):
    """Compute R-squared score"""
    return r2_score(y_true.flatten(), y_pred.flatten())


def compute_spearman(y_true, y_pred):
    """
    Compute average Spearman correlation across all samples

    Args:
        y_true: [N, Assets] actual returns
        y_pred: [N, Assets] predicted returns

    Returns:
        mean_correlation: Average Spearman correlation
    """
    correlations = []
    for i in range(len(y_true)):
        corr, _ = spearmanr(y_true[i], y_pred[i])
        if not np.isnan(corr):
            correlations.append(corr)

    return np.mean(correlations) if correlations else 0.0


def compute_hit_at_k(y_true, y_pred, k):
    """
    Hit@k: Check if top-1 predicted asset is in top-k actual assets

    Args:
        y_true: [N, Assets] actual returns
        y_pred: [N, Assets] predicted returns
        k: Top-k threshold

    Returns:
        hit_rate: Proportion of samples where top-1 pred is in top-k actual
    """
    hits = 0
    n_samples = len(y_true)

    for i in range(n_samples):
        # Get top-1 predicted asset
        top_pred_idx = np.argmax(y_pred[i])

        # Get top-k actual assets
        top_k_actual_idx = np.argsort(y_true[i])[-k:]

        # Check if top-1 pred is in top-k actual
        if top_pred_idx in top_k_actual_idx:
            hits += 1

    return hits / n_samples


def compute_precision_recall_f1_at_k(y_true, y_pred, k=3):
    """
    Compute precision, recall, F1 for top-k predictions

    Args:
        y_true: [N, Assets] actual returns
        y_pred: [N, Assets] predicted returns
        k: Top-k threshold

    Returns:
        precision, recall, f1
    """
    n_samples, n_assets = y_true.shape

    # Create binary labels: 1 if in top-k, 0 otherwise
    y_true_binary = np.zeros_like(y_true)
    y_pred_binary = np.zeros_like(y_pred)

    for i in range(n_samples):
        # Mark top-k actual
        top_k_actual_idx = np.argsort(y_true[i])[-k:]
        y_true_binary[i, top_k_actual_idx] = 1

        # Mark top-k predicted
        top_k_pred_idx = np.argsort(y_pred[i])[-k:]
        y_pred_binary[i, top_k_pred_idx] = 1

    # Compute metrics
    precision = precision_score(y_true_binary.flatten(), y_pred_binary.flatten(), zero_division=0)
    recall = recall_score(y_true_binary.flatten(), y_pred_binary.flatten(), zero_division=0)
    f1 = f1_score(y_true_binary.flatten(), y_pred_binary.flatten(), zero_division=0)

    return precision, recall, f1


def compute_realized_return_at_1(y_true, y_pred):
    """
    Realized return if we buy top-1 predicted asset

    Args:
        y_true: [N, Assets] actual returns (in percentage points, e.g., 2.5 = 2.5%)
        y_pred: [N, Assets] predicted returns (in percentage points)

    Returns:
        mean_return: Average actual return of top-1 predicted assets (in percentage points)
                     e.g., 2.5 means 2.5% average return
        positive_rate: Proportion of times top-1 has positive return (0.0 to 1.0)
    """
    returns = []
    positive_count = 0
    n_samples = len(y_true)

    for i in range(n_samples):
        # Get top-1 predicted asset
        top_pred_idx = np.argmax(y_pred[i])

        # Get actual return of that asset
        actual_return = y_true[i, top_pred_idx]
        returns.append(actual_return)

        if actual_return > 0:
            positive_count += 1

    mean_return = np.mean(returns)
    positive_rate = positive_count / n_samples

    return mean_return, positive_rate


def compute_top3_any_match(y_true, y_pred):
    """
    Check if predicted top-3 has ANY overlap with actual top-3

    This is a more lenient metric than precision@3.
    It returns the proportion of samples where at least one asset
    in the predicted top-3 is also in the actual top-3.

    Args:
        y_true: [N, Assets] actual returns
        y_pred: [N, Assets] predicted returns

    Returns:
        any_match_rate: Proportion of samples with at least 1 overlap
    """
    matches = 0
    n_samples = len(y_true)

    for i in range(n_samples):
        # Get top-3 predicted assets
        top3_pred_idx = set(np.argsort(y_pred[i])[-3:])

        # Get top-3 actual assets
        top3_actual_idx = set(np.argsort(y_true[i])[-3:])

        # Check if there's any overlap
        if len(top3_pred_idx & top3_actual_idx) > 0:
            matches += 1

    return matches / n_samples


def compute_top1_asset_distribution(predictions, asset_names=None):
    """
    Compute how often each asset is predicted as top-1

    This helps detect model bias toward specific assets.
    Ideally, distribution should be relatively balanced (~11% per asset for 9 assets).

    Args:
        predictions: [N, Assets] array
        asset_names: List of asset names

    Returns:
        distribution: Dictionary of {asset: count}
        distribution_pct: Dictionary of {asset: percentage}
    """
    n_samples, n_assets = predictions.shape

    # Count top-1 predictions per asset
    top1_counts = np.zeros(n_assets, dtype=int)

    for i in range(n_samples):
        top1_idx = np.argmax(predictions[i])
        top1_counts[top1_idx] += 1

    # Create distribution dictionaries
    if asset_names is None:
        asset_names = [f'Asset_{j}' for j in range(n_assets)]

    distribution = {asset_names[j]: int(top1_counts[j]) for j in range(n_assets)}
    distribution_pct = {asset_names[j]: (top1_counts[j] / n_samples * 100) for j in range(n_assets)}

    return distribution, distribution_pct


def evaluate_model(model, dataloader, device='cpu'):
    """
    Comprehensive evaluation of model

    Returns:
        metrics: Dictionary of all metrics
        predictions: [N, Assets] array of predictions
        actuals: [N, Assets] array of actual values
    """
    model.eval()

    all_preds = []
    all_targets = []

    with torch.no_grad():
        for batch in dataloader:
            # All clusters return consistent (momentum, regime, technical, target) tuples
            momentum_data, regime_data, technical_data, target = batch

            # Move to device
            momentum_data = momentum_data.to(device)
            regime_data = regime_data.to(device)
            technical_data = technical_data.to(device)  
            target = target.to(device)

            # Forward pass
            predictions = model(momentum_data, regime_data, technical_data)

            all_preds.append(predictions.cpu().numpy())
            all_targets.append(target.cpu().numpy())

    # Concatenate all batches
    predictions = np.concatenate(all_preds, axis=0)  # [N, Assets]
    actuals = np.concatenate(all_targets, axis=0)    # [N, Assets]

    # Compute all metrics
    r2 = compute_r2(actuals, predictions)
    spearman = compute_spearman(actuals, predictions)

    hit1 = compute_hit_at_k(actuals, predictions, k=1)
    hit2 = compute_hit_at_k(actuals, predictions, k=2)
    hit3 = compute_hit_at_k(actuals, predictions, k=3)
    hit5 = compute_hit_at_k(actuals, predictions, k=5)

    precision, recall, f1 = compute_precision_recall_f1_at_k(actuals, predictions, k=3)

    realized_return, positive_rate = compute_realized_return_at_1(actuals, predictions)

    top3_any_match = compute_top3_any_match(actuals, predictions)

    metrics = {
        'r2': r2,
        'spearman': spearman,
        'hit@1': hit1,
        'hit@2': hit2,
        'hit@3': hit3,
        'hit@5': hit5,
        'precision@3': precision,
        'recall@3': recall,
        'f1@3': f1,
        'realized_return@1': realized_return,
        'positive_rate@1': positive_rate,
        'top3_any_match': top3_any_match
    }

    return metrics, predictions, actuals


# if __name__ == '__main__':
#     # Test metrics
#     np.random.seed(42)
#     y_true = np.random.randn(100, 9)
#     y_pred = np.random.randn(100, 9)

#     r2 = compute_r2(y_true, y_pred)
#     spearman = compute_spearman(y_true, y_pred)
#     hit3 = compute_hit_at_k(y_true, y_pred, k=3)
#     precision, recall, f1 = compute_precision_recall_f1_at_k(y_true, y_pred, k=3)
#     realized_return, positive_rate = compute_realized_return_at_1(y_true, y_pred)

#     print(f"R2: {r2:.4f}")
#     print(f"Spearman: {spearman:.4f}")
#     print(f"Hit@3: {hit3:.4f}")
#     print(f"Precision@3: {precision:.4f}, Recall@3: {recall:.4f}, F1@3: {f1:.4f}")
#     print(f"Realized Return@1: {realized_return:.4f}, Positive Rate@1: {positive_rate:.4f}")
