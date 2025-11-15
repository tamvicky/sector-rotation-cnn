"""
Data loading and preprocessing for Clustered CNN
"""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from src import config

class MultiClusterDataset(Dataset):
    """Dataset for momentum + technical + regime clusters"""

    def __init__(self, momentum_data, regime_data, target_data, technical_data=None,
                 momentum_scaler=None, regime_scaler=None, technical_scaler=None,
                 fit_scalers=False):
        """
        Args:
            momentum_data: [T, Assets, Lags] numpy array
            regime_data: [T, 10] numpy array (8 continuous + 2 binary)
            target_data: [T, Assets] numpy array of 10-day forward returns
            technical_data: [T, 2, Assets] numpy array (percent_off_50ma, percent_off_200ma)
            momentum_scaler: Pre-fitted momentum scaler (for val/test)
            regime_scaler: Pre-fitted regime scaler (for val/test)
            technical_scaler: Pre-fitted technical scaler (for val/test)
            fit_scalers: Whether to fit the scalers (True for train)
        """
        self.momentum_data = momentum_data
        self.regime_data = regime_data
        self.target_data = target_data
        self.technical_data = technical_data
        self.use_technical = technical_data is not None
        self.lookback = config.LOOKBACK_WINDOW
        self.regime_window = config.REGIME_WINDOW  # Always use RegimeCNN temporal window

        # Normalize momentum (per-lag, cross-asset)
        if fit_scalers:
            self.momentum_scaler = StandardScaler()
            # Reshape to (T*Assets, Lags) for per-lag normalization
            T, A, L = momentum_data.shape
            reshaped = momentum_data.reshape(-1, L)
            normalized = self.momentum_scaler.fit_transform(reshaped)
            self.momentum_data = normalized.reshape(T, A, L)
        elif momentum_scaler is not None:
            self.momentum_scaler = momentum_scaler
            T, A, L = momentum_data.shape
            reshaped = momentum_data.reshape(-1, L)
            normalized = self.momentum_scaler.transform(reshaped)
            self.momentum_data = normalized.reshape(T, A, L)
        else:
            self.momentum_scaler = None

        # Normalize regime (only continuous features, skip binary)
        if fit_scalers:
            self.regime_scaler = StandardScaler()
            # Split continuous (first 8) and binary (last 2)
            regime_continuous = regime_data[:, :8]
            regime_binary = regime_data[:, 8:]

            # Normalize only continuous features
            regime_continuous_normalized = self.regime_scaler.fit_transform(regime_continuous)

            # Concatenate back
            self.regime_data = np.concatenate([regime_continuous_normalized, regime_binary], axis=1)
        elif regime_scaler is not None:
            self.regime_scaler = regime_scaler
            regime_continuous = regime_data[:, :8]
            regime_binary = regime_data[:, 8:]

            regime_continuous_normalized = self.regime_scaler.transform(regime_continuous)
            self.regime_data = np.concatenate([regime_continuous_normalized, regime_binary], axis=1)
        else:
            self.regime_scaler = None

        # Normalize technical indicators (percent_off_50ma, percent_off_200ma)
        if self.use_technical:
            if fit_scalers:
                self.technical_scaler = StandardScaler()
                # Reshape [T, 2, 9] → [T*9, 2] for per-feature normalization
                T, F, A = technical_data.shape  # T=time, F=2 features, A=9 assets
                reshaped = technical_data.transpose(0, 2, 1).reshape(-1, F)  # [T*9, 2]
                normalized = self.technical_scaler.fit_transform(reshaped)
                self.technical_data = normalized.reshape(T, A, F).transpose(0, 2, 1)  # Back to [T, 2, 9]
            elif technical_scaler is not None:
                self.technical_scaler = technical_scaler
                T, F, A = technical_data.shape
                reshaped = technical_data.transpose(0, 2, 1).reshape(-1, F)
                normalized = self.technical_scaler.transform(reshaped)
                self.technical_data = normalized.reshape(T, A, F).transpose(0, 2, 1)
            else:
                self.technical_scaler = None
        else:
            self.technical_scaler = None

        # Create valid indices
        # Need: lookback historical data + target_horizon future
        self.valid_indices = list(range(
            self.lookback,
            len(momentum_data) - config.TARGET_HORIZON
        ))

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        """
        Returns:
            momentum_window: [1, Lags=60, Assets=9, Days=60] tensor
            regime_data: [Features=10, Days=60] tensor (aligned with momentum window)
            technical_data: [2, Assets=9, Days=60] tensor (if available) or None
            target: [Assets] tensor of future excess returns
        """
        actual_idx = self.valid_indices[idx]

        # Get momentum lookback window: [Days, Assets, Lags]
        momentum_window = self.momentum_data[
            actual_idx - self.lookback:actual_idx
        ]

        # Get regime data (temporal window aligned with momentum)
        # Extract same 60-day window as momentum
        regime_window = self.regime_data[
            actual_idx - self.lookback:actual_idx
        ]  # [60 days, 10 features]

        # Transpose to [features, days] for projection
        regime_data = np.transpose(regime_window, (1, 0))  # [10, 60]

        # Get technical data - always return tensor (use dummy if disabled)
        if self.use_technical:
            technical_window = self.technical_data[
                actual_idx - self.lookback:actual_idx
            ]  # [60 days, 2 features, 9 assets]
            # Transpose to [2 features, 9 assets, 60 days]
            technical_data = np.transpose(technical_window, (1, 2, 0))  # [2, 9, 60]
        else:
            # Return dummy tensor (same shape, won't be used by model)
            # This ensures consistent batch shapes and eliminates need for custom collate
            technical_data = np.zeros((2, 9, self.lookback), dtype=np.float32)

        # Get target at t+10
        target = self.target_data[actual_idx + config.TARGET_HORIZON]

        # Transpose momentum to match paper: [Days, Assets, Lags] → [Lags, Assets, Days]
        momentum_window = np.transpose(momentum_window, (2, 1, 0))  # [Lags=60, Assets=9, Days=60]

        # Convert all to torch tensors (no None values)
        momentum_window = torch.FloatTensor(momentum_window).unsqueeze(0)  # [1, Lags=60, Assets=9, Days=60]
        regime_data = torch.FloatTensor(regime_data)  # [10, 60]
        technical_data = torch.FloatTensor(technical_data)  # [2, 9, 60] - always tensor
        target = torch.FloatTensor(target)  # [Assets=9]

        return momentum_window, regime_data, technical_data, target


def load_momentum_data(data_path):
    """
    Load momentum lag features from CSV

    Returns:
        momentum_array: [T, Assets, Lags] numpy array
        dates: pd.DatetimeIndex
    """
    df = pd.read_csv(data_path, parse_dates=['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    dates = pd.to_datetime(df['Date'])

    # Extract lag features for each asset in order
    momentum_list = []
    for asset in config.ASSETS:
        # Get all lag columns for this asset
        lag_cols = [col for col in df.columns if col.startswith(f'{asset}_') and 'lagged_excess_return' in col]
        # Sort by lag number (0D, 1D, ..., 60D)
        lag_cols = sorted(lag_cols, key=lambda x: int(x.split('_')[1].replace('D', '')))

        # Use only lags 0D through 59D (skip 60D, keep exactly 60 lags)
        # 0D = today's return, 59D = 59 days ago
        lag_cols = lag_cols[:60]  

        # Flip so that index 0 = oldest (59D), index 59 = most recent (0D)
        asset_lags = df[lag_cols].values  
        asset_lags = asset_lags[:, ::-1]  
        momentum_list.append(asset_lags)

    # Stack: [T, Assets, Lags]
    momentum_array = np.stack(momentum_list, axis=1)

    return momentum_array, dates


def load_technical_data(data_path):
    """
    Load technical indicators from CSV

    Returns:
        technical_array: [T, 2, Assets=9] numpy array
                         Feature 0: percent_off_50ma
                         Feature 1: percent_off_200ma
        dates: pd.DatetimeIndex
    """
    df = pd.read_csv(data_path, parse_dates=['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    dates = pd.to_datetime(df['Date'])

    # Extract percent_off_50ma and percent_off_200ma for each asset
    technical_list = []
    for asset in config.ASSETS:
        percent_50ma = df[f'{asset}_percent_off_50ma'].values
        percent_200ma = df[f'{asset}_percent_off_200ma'].values

        # Stack: [T, 2]
        asset_technical = np.stack([percent_50ma, percent_200ma], axis=1)
        technical_list.append(asset_technical)

    # Stack all assets: [Assets, T, 2] → transpose to [T, 2, Assets]
    technical_array = np.stack(technical_list, axis=0)  # [9, T, 2]
    technical_array = np.transpose(technical_array, (1, 2, 0))  # [T, 2, 9]

    print(f"Loaded technical: {technical_array.shape[0]} days, {technical_array.shape[2]} assets, {technical_array.shape[1]} features")

    return technical_array, dates


def load_regime_data(sentiment_path, macro_path, breadth_path):
    """
    Load and combine regime features from multiple sources

    Regime features (10 total):
    - 8 continuous features (to be normalized)
    - 2 binary features (NOT normalized)

    Returns:
        regime_array: [T, 10] numpy array
        dates: pd.DatetimeIndex
    """
    # Load sentiment data
    sentiment_df = pd.read_csv(sentiment_path, parse_dates=['Date'])
    sentiment_df = sentiment_df.sort_values('Date').reset_index(drop=True)

    # Load macro data
    macro_df = pd.read_csv(macro_path, parse_dates=['Date'])
    macro_df = macro_df.sort_values('Date').reset_index(drop=True)

    # Load breadth data
    breadth_df = pd.read_csv(breadth_path, parse_dates=['Date'])
    breadth_df = breadth_df.sort_values('Date').reset_index(drop=True)

    # Merge on Date
    df = sentiment_df[['Date']].copy()
    df = df.merge(sentiment_df[['Date', 'vix_percentile_252d', 'AAIIBULL Index', 'AAIIBEAR Index', 'VIX']],
                  on='Date', how='inner')
    df = df.merge(macro_df[['Date', 'spx_return_60d', 'spx_above_50ma', 'spx_above_200ma']],
                  on='Date', how='inner')
    df = df.merge(breadth_df[['Date', 'SPX_Pct_memb_above_mov_avg_200d', 'NDX_Pct_memb_above_mov_avg_200d',
                               'NDX_Pct_members_with_new_52_wk_lows']],
                  on='Date', how='inner')

    dates = pd.to_datetime(df['Date'])

    # Extract features in order
    # Continuous features (8): will be normalized
    continuous_features = [
        'vix_percentile_252d',
        'AAIIBULL Index',
        'AAIIBEAR Index',
        'spx_return_60d',
        'SPX_Pct_memb_above_mov_avg_200d',
        'VIX',
        'NDX_Pct_memb_above_mov_avg_200d',
        'NDX_Pct_members_with_new_52_wk_lows'
    ]

    # Binary features (2): NOT normalized
    binary_features = [
        'spx_above_50ma',
        'spx_above_200ma'
    ]

    # Combine: [T, 10]
    regime_array = df[continuous_features + binary_features].values

    return regime_array, dates


def load_target_data(data_path, horizon=None):
    """
    Load forward excess returns for specified horizon

    Args:
        data_path: Path to CSV file (e.g., future_exccess_return_10d.csv)
        horizon: Prediction horizon in days (e.g., 5, 10, 20)
                 If None, uses config.TARGET_HORIZON

    Returns:
        target_array: [T, Assets] numpy array
        dates: pd.DatetimeIndex
    """
    if horizon is None:
        horizon = config.TARGET_HORIZON

    df = pd.read_csv(data_path, parse_dates=['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    dates = pd.to_datetime(df['Date'])

    # Extract target columns in asset order
    target_cols = [f'{asset}_{horizon}D_excess_return' for asset in config.ASSETS]
    target_array = df[target_cols].values  # [T, Assets]

    print(f"Loaded targets: {target_array.shape[0]} days, {target_array.shape[1]} assets, {horizon}-day horizon")

    return target_array, dates


def create_dataloaders(momentum_path, sentiment_path, macro_path, breadth_path, target_path,
                      technical_path=None, batch_size=None):
    """
    Create train/val/test dataloaders for momentum + technical + regime clusters

    Args:
        technical_path: Path to technical_data.csv (optional)
        batch_size: Batch size for dataloaders (default: config.BATCH_SIZE)

    Returns:
        train_loader, val_loader, test_loader, scalers
    """
    if batch_size is None:
        batch_size = config.BATCH_SIZE

    # Load data
    momentum_data, momentum_dates = load_momentum_data(momentum_path)
    regime_data, regime_dates = load_regime_data(sentiment_path, macro_path, breadth_path)
    target_data, target_dates = load_target_data(target_path, horizon=config.TARGET_HORIZON)

    # Load technical data if provided and enabled
    if technical_path and config.USE_TECHNICAL_CLUSTER:
        technical_data, technical_dates = load_technical_data(technical_path)
        use_technical = True
    else:
        technical_data = None
        use_technical = False

    dates_list = [momentum_dates, regime_dates, target_dates]
    if use_technical:
        dates_list.append(technical_dates)

    # Find common date range
    start_date = max([d.min() for d in dates_list])
    end_date = min([d.max() for d in dates_list])

    print(f"\n=== Data Alignment ===")
    print(f"Common date range: {start_date} to {end_date}")

    # Align momentum data
    momentum_mask = (momentum_dates >= start_date) & (momentum_dates <= end_date)
    momentum_data = momentum_data[momentum_mask]
    dates = momentum_dates[momentum_mask]

    # Align regime data
    regime_mask = (regime_dates >= start_date) & (regime_dates <= end_date)
    regime_data = regime_data[regime_mask]

    # Align target data
    target_mask = (target_dates >= start_date) & (target_dates <= end_date)
    target_data = target_data[target_mask]

    # Align technical data if present
    if use_technical:
        technical_mask = (technical_dates >= start_date) & (technical_dates <= end_date)
        technical_data = technical_data[technical_mask]

    print(f"Loaded momentum: {momentum_data.shape[0]} days, {momentum_data.shape[1]} assets, {momentum_data.shape[2]} lags")
    print(f"Loaded regime: {regime_data.shape[0]} days, {regime_data.shape[1]} features (RegimeCNN temporal window)")
    if use_technical:
        print(f"Loaded technical: {technical_data.shape[0]} days, {technical_data.shape[1]} features, {technical_data.shape[2]} assets")
    print(f"Date range: {dates.min()} to {dates.max()}")

    # Temporal split
    n_samples = len(momentum_data)
    train_end = int(n_samples * config.TRAIN_RATIO)
    val_end = int(n_samples * (config.TRAIN_RATIO + config.VAL_RATIO))

    train_momentum = momentum_data[:train_end]
    train_regime = regime_data[:train_end]
    train_target = target_data[:train_end]

    val_momentum = momentum_data[train_end:val_end]
    val_regime = regime_data[train_end:val_end]
    val_target = target_data[train_end:val_end]

    test_momentum = momentum_data[val_end:]
    test_regime = regime_data[val_end:]
    test_target = target_data[val_end:]

    # Split technical data if available
    if use_technical:
        train_technical = technical_data[:train_end]
        val_technical = technical_data[train_end:val_end]
        test_technical = technical_data[val_end:]
    else:
        train_technical = None
        val_technical = None
        test_technical = None

    print(f"Train: {len(train_momentum)} days")
    print(f"Val: {len(val_momentum)} days")
    print(f"Test: {len(test_momentum)} days")

    # Create datasets with proper normalization
    train_dataset = MultiClusterDataset(
        train_momentum, train_regime, train_target, train_technical,
        momentum_scaler=None, regime_scaler=None, technical_scaler=None,
        fit_scalers=True
    )

    val_dataset = MultiClusterDataset(
        val_momentum, val_regime, val_target, val_technical,
        momentum_scaler=train_dataset.momentum_scaler,
        regime_scaler=train_dataset.regime_scaler,
        technical_scaler=train_dataset.technical_scaler,
        fit_scalers=False
    )

    test_dataset = MultiClusterDataset(
        test_momentum, test_regime, test_target, test_technical,
        momentum_scaler=train_dataset.momentum_scaler,
        regime_scaler=train_dataset.regime_scaler,
        technical_scaler=train_dataset.technical_scaler,
        fit_scalers=False
    )

    # Create dataloaders - use default collate_fn (all clusters return tensors)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size,
        shuffle=True, num_workers=4
    )

    val_loader = DataLoader(
        val_dataset, batch_size=batch_size,
        shuffle=False, num_workers=0
    )

    test_loader = DataLoader(
        test_dataset, batch_size=batch_size,
        shuffle=False, num_workers=0
    )

    # Return scalers as dict for clarity
    scalers = {
        'momentum': train_dataset.momentum_scaler,
        'regime': train_dataset.regime_scaler
    }

    return train_loader, val_loader, test_loader, scalers
