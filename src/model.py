"""
Clustered 3D CNN Model for Sector Rotation
"""
import torch
import torch.nn as nn
from src import config


class MomentumCluster(nn.Module):
    """
    Hierarchical 3D CNN cluster with group-aware per-asset and cross-asset learning

    Input shape: [batch, 4, Lags=60, Assets=9, Days=60]
    - Channel 0: Lag features (momentum indicators)
    - Channel 1: AGG group indicator (XLK, XLY)
    - Channel 2: CYC group indicator (XLE, XLI, XLF, XLB)
    - Channel 3: DEF group indicator (XLP, XLV, XLU)

    Architecture:
    Stage 1 (Per-Asset): Learns patterns for EACH asset independently
                         Kernel: (lags, 1, temporal) - single asset focus
    Stage 2 (Cross-Asset): Learns interactions ACROSS all assets
                           Kernel: (1, assets, temporal) - cross-asset patterns
    """

    def __init__(self, n_assets=9, n_lags=60, n_days=60, temporal_kernels=None, filters=None):
        super(MomentumCluster, self).__init__()

        if temporal_kernels is None:
            temporal_kernels = config.MOMENTUM_KERNELS
        if filters is None:
            filters = config.CONV_FILTERS

        self.temporal_kernels = temporal_kernels
        self.n_assets = n_assets
        self.n_lags = n_lags
        self.n_days = n_days
        self.filters = filters

        # Stage 1: Per-Asset Pattern Learning
        self.stage1_branches = nn.ModuleList()

        for k in temporal_kernels:
            conv1 = nn.Conv3d(
                in_channels=4,  # lag features + 3 group indicators
                out_channels=filters,
                kernel_size=(n_lags, 1, k),  # Per-asset: look at ONE asset at a time
                stride=(1, 1, k),
                padding=0
            )
            self.stage1_branches.append(conv1)

        self.relu1 = nn.ReLU()
        self.bn1 = nn.BatchNorm3d(filters)

        # Stage 2: Cross-Asset Pattern Learning
        # For each temporal scale, create conv that looks at ALL assets
        self.stage2_branches = nn.ModuleList()
        self.pool_branches = nn.ModuleList()

        for k in temporal_kernels:
            stage1_out_days = (n_days - k) // k + 1

            conv2 = nn.Conv3d(
                in_channels=filters,
                out_channels=filters,
                kernel_size=(1, n_assets, min(k, stage1_out_days)),  # Cross-asset: ALL 9 assets
                stride=(1, 1, 1),
                padding=0
            )
            self.stage2_branches.append(conv2)

            # MaxPool after stage2
            stage2_out_days = stage1_out_days - min(k, stage1_out_days) + 1
            if stage2_out_days > 1:
                pool = nn.MaxPool3d(
                    kernel_size=(1, 1, stage2_out_days),
                    stride=(1, 1, stage2_out_days)
                )
            else:
                pool = nn.Identity()
            self.pool_branches.append(pool)

        self.relu2 = nn.ReLU()
        self.bn2 = nn.BatchNorm3d(filters)

        # Calculate concatenated feature dimension
        # Each branch outputs: [batch, filters, 1, 1, 1] after pooling
        self.feature_dim = filters * len(temporal_kernels)

    def forward(self, x):
        """
        Args:
            x: [batch, 4, lags=60, assets=9, days=60]
               Channel 0: lag features
               Channel 1-3: group indicators (AGG, CYC, DEF)

        Stage 1 (Per-Asset): Each asset learns its own temporal patterns
            - XLY learns consumer sector dynamics
            - XLK learns tech sector dynamics
            - Group indicators help distinguish asset characteristics

        Stage 2 (Cross-Asset): Learn how assets interact
            - Tech up → Energy down (sector rotation)
            - Capture inter-sector relationships

        Returns:
            features: [batch, feature_dim] concatenated multi-scale features
        """
        branch_outputs = []

        for stage1_conv, stage2_conv, pool in zip(
            self.stage1_branches, self.stage2_branches, self.pool_branches
        ):
            # Stage 1: Per-Asset Convolution
            out = stage1_conv(x)
            out = self.bn1(out)
            out = self.relu1(out)

            # Stage 2: Cross-Asset Convolution
            out = stage2_conv(out)
            out = self.bn2(out)
            out = self.relu2(out)

            # Max pooling
            out = pool(out)  # [batch, filters, 1, 1, 1]

            # Flatten
            out = out.view(out.size(0), -1)  # [batch, filters]
            branch_outputs.append(out)

        # Concatenate all temporal scales
        features = torch.cat(branch_outputs, dim=1)

        return features


class TechnicalCluster(nn.Module):
    """
    3D CNN cluster for technical indicators (per-asset analysis)

    Input shape: [batch, 2, Assets=9, Days=60]
    - Channel 0: percent_off_50ma for each asset
    - Channel 1: percent_off_200ma for each asset

    Architecture:
    Stage 1 (Per-Asset): Learns patterns for EACH asset independently
                         Kernel: (1, temporal) - single asset focus
    Stage 2 (Cross-Asset): Learns interactions ACROSS all assets
                           Kernel: (assets, temporal) - cross-asset patterns

    Design Philosophy:
    - Similar to MomentumCluster but simpler (only 2 features vs 60 lags)
    - Detects overbought/oversold conditions per asset
    - Captures cross-asset technical patterns (correlation in deviations)
    """

    def __init__(self, n_assets=9, n_days=60, temporal_kernels=None, filters=8):
        """
        Args:
            n_assets: Number of assets (default 9)
            n_days: Temporal window (default 60)
            temporal_kernels: Multi-scale temporal kernels (default [5, 10, 20, 40])
            filters: Convolution filters per branch (default 8, lighter than momentum)
        """
        super(TechnicalCluster, self).__init__()

        if temporal_kernels is None:
            temporal_kernels = config.TECHNICAL_KERNELS

        self.temporal_kernels = temporal_kernels
        self.n_assets = n_assets
        self.n_days = n_days
        self.filters = filters

        # Stage 1: Per-Asset Pattern Learning
        self.stage1_branches = nn.ModuleList()

        for k in temporal_kernels:
            conv1 = nn.Conv2d(
                in_channels=2,  # percent_off_50ma, percent_off_200ma
                out_channels=filters,
                kernel_size=(1, k),  # Per-asset: look at ONE asset at a time
                stride=(1, k),
                padding=0
            )
            self.stage1_branches.append(conv1)

        self.relu1 = nn.ReLU()
        self.bn1 = nn.BatchNorm2d(filters)

        # Stage 2: Cross-Asset Pattern Learning
        self.stage2_branches = nn.ModuleList()
        self.pool_branches = nn.ModuleList()

        for k in temporal_kernels:
            stage1_out_days = (n_days - k) // k + 1

            # Conv2d: (all_assets, temporal_k)
            conv2 = nn.Conv2d(
                in_channels=filters,
                out_channels=filters,
                kernel_size=(n_assets, min(k, stage1_out_days)),  # Cross-asset: ALL 9 assets
                stride=(1, 1),
                padding=0
            )
            self.stage2_branches.append(conv2)

            # MaxPool after stage2
            stage2_out_days = stage1_out_days - min(k, stage1_out_days) + 1
            if stage2_out_days > 1:
                pool = nn.MaxPool2d(
                    kernel_size=(1, stage2_out_days),
                    stride=(1, stage2_out_days)
                )
            else:
                pool = nn.Identity()
            self.pool_branches.append(pool)

        self.relu2 = nn.ReLU()
        self.bn2 = nn.BatchNorm2d(filters)

        # Feature dimension: filters × number of temporal kernels
        self.feature_dim = filters * len(temporal_kernels)

    def forward(self, x):
        """
        Hierarchical feature extraction with per-asset and cross-asset stages

        Args:
            x: [batch, 2, assets=9, days=60]
               Channel 0: percent_off_50ma for all assets
               Channel 1: percent_off_200ma for all assets

        Stage 1 (Per-Asset): Each asset learns its own technical patterns
            - XLY: consumer sector overbought/oversold patterns
            - XLK: tech sector mean reversion patterns

        Stage 2 (Cross-Asset): Learn how technical conditions interact
            - All sectors oversold → market bounce
            - Mixed conditions → rotation opportunity

        Returns:
            features: [batch, feature_dim] concatenated multi-scale features
        """
        branch_outputs = []

        for stage1_conv, stage2_conv, pool in zip(
            self.stage1_branches, self.stage2_branches, self.pool_branches
        ):
            # Stage 1: Per-Asset Convolution
            out = stage1_conv(x)
            out = self.bn1(out)
            out = self.relu1(out)

            # Stage 2: Cross-Asset Convolution
            out = stage2_conv(out)
            out = self.bn2(out)
            out = self.relu2(out)

            # Max pooling
            out = pool(out)  # [batch, filters, 1, 1]

            # Flatten
            out = out.view(out.size(0), -1)  # [batch, filters]
            branch_outputs.append(out)

        # Concatenate all temporal scales
        features = torch.cat(branch_outputs, dim=1)

        return features


class RegimeCNN(nn.Module):
    """
    Multi-Window 1D CNN for temporal regime pattern detection

    INSPIRED BY MOMENTUM CLUSTER: Uses multiple temporal windows!

    Input shape: [batch, features=10, days=60]
    - Features: VIX percentile, sentiment, breadth, etc. (10 regime indicators)
    - Days: Longest window (60 days to match momentum)

    Architecture:
    - Window Branch 1: 20-day regime (recent/short-term)
    - Window Branch 2: 40-day regime (medium-term)
    - Window Branch 3: 60-day regime (long-term, matches momentum!)
    - Each window has its own kernels [5, 10, 20]
    - Total: 3 windows × 3 kernels × 32 filters = 288 features!

    Example patterns detected:
    - 20-day window: Recent regime shifts (last month)
    - 40-day window: Medium-term transitions (last 2 months)
    - 60-day window: Long-term regime evolution (last 3 months)
    """

    def __init__(self, n_features=10, regime_windows=None, temporal_kernels=None, filters=32, dropout=0.3):
        super(RegimeCNN, self).__init__()

        if regime_windows is None:
            regime_windows = config.REGIME_WINDOWS  # [20, 40, 60]
        if temporal_kernels is None:
            temporal_kernels = config.REGIME_KERNELS  # [5, 10, 20]

        self.regime_windows = regime_windows
        self.temporal_kernels = temporal_kernels
        self.n_features = n_features
        self.max_window = max(regime_windows)
        self.filters = filters

        # Multi-window, multi-scale architecture
        # For each window size, create branches for each kernel
        self.window_branches = nn.ModuleList()

        for window in regime_windows:
            # Create kernel branches for this window
            kernel_branches = nn.ModuleList()
            pool_branches = nn.ModuleList()

            for k in temporal_kernels:
                # 1D convolution over time
                conv = nn.Conv1d(
                    in_channels=n_features,
                    out_channels=filters,
                    kernel_size=k,
                    stride=1,
                    padding=0
                )
                kernel_branches.append(conv)

                # Pooling after convolution
                out_days = window - k + 1
                if out_days > 1:
                    pool = nn.MaxPool1d(kernel_size=out_days)
                else:
                    pool = nn.Identity()
                pool_branches.append(pool)

            # Store both conv and pool for this window
            self.window_branches.append(nn.ModuleDict({
                'convs': kernel_branches,
                'pools': pool_branches
            }))

        self.relu = nn.ReLU()
        self.bn = nn.BatchNorm1d(filters)
        self.dropout = nn.Dropout(dropout)

        # Output: n_windows × n_kernels × filters
        self.feature_dim = filters * len(temporal_kernels) * len(regime_windows)

    def forward(self, x):
        """
        Args:
            x: [batch, features=10, days=60]
               Full temporal window of regime features (longest window)

        Returns:
            features: [batch, 288] multi-window multi-scale features

        Processing:
        - Extract 3 different windows: 20-day, 40-day, 60-day
        - For each window:
          - Apply kernels [5, 10, 20]
          - Each kernel → 32 features
        - Concatenate all: 3 windows × 3 kernels × 32 = 288 features
        """
        all_window_outputs = []

        for window_size, window_branch in zip(self.regime_windows, self.window_branches):
            actual_window_size = min(window_size, x.size(-1))
            window_data = x[:, :, -actual_window_size:]  # [batch, 10, actual_window_size]

            # Apply all kernels to this window
            kernel_outputs = []
            for conv, pool in zip(window_branch['convs'], window_branch['pools']):
                # Convolution: Extract temporal patterns
                out = conv(window_data) 
                out = self.bn(out)
                out = self.relu(out)
                out = self.dropout(out)

                # Pooling: Aggregate to single value per filter
                if out.size(-1) > 1:
                    out = nn.functional.adaptive_max_pool1d(out, 1)  # [batch, 32, 1]
                out = out.squeeze(-1)    # [batch, 32]

                kernel_outputs.append(out)

            # Concatenate all kernels for this window
            window_features = torch.cat(kernel_outputs, dim=1)  # [batch, 96]
            all_window_outputs.append(window_features)

        # Concatenate all windows
        features = torch.cat(all_window_outputs, dim=1)  # [batch, 288]

        return features


class ClusteredCNN(nn.Module):
    """
    Full Clustered CNN model - Momentum + Technical + Regime clusters
    """

    def __init__(self, n_assets=9, n_regime_features=10,
                 use_momentum=None, use_technical=None, use_regime=None):
        """
        Args:
            n_assets: Number of assets to predict
            n_regime_features: Number of regime features
            use_momentum: Enable momentum cluster (default: from config.USE_MOMENTUM_CLUSTER)
            use_technical: Enable technical cluster (default: from config.USE_TECHNICAL_CLUSTER)
            use_regime: Enable regime cluster (default: from config.USE_REGIME_CLUSTER)
        """
        super(ClusteredCNN, self).__init__()

        self.n_assets = n_assets

        # Use config defaults if not specified
        self.use_momentum = use_momentum if use_momentum is not None else config.USE_MOMENTUM_CLUSTER
        self.use_technical = use_technical if use_technical is not None else config.USE_TECHNICAL_CLUSTER
        self.use_regime = use_regime if use_regime is not None else config.USE_REGIME_CLUSTER

        # Validate: at least one cluster must be enabled
        if not (self.use_momentum or self.use_technical or self.use_regime):
            raise ValueError("At least one cluster (momentum/technical/regime) must be enabled")

        # Asset to group mapping for momentum cluster
        # 0=AGG (XLK, XLY), 1=CYC (XLE, XLI, XLF, XLB), 2=DEF (XLP, XLV, XLU)
        self.asset_to_group = torch.tensor([0, 0, 1, 1, 1, 1, 2, 2, 2])

        # Cluster 1: Hierarchical momentum cluster
        if self.use_momentum:
            self.momentum_cluster = MomentumCluster(
                n_assets=n_assets,
                n_lags=60,
                n_days=config.LOOKBACK_WINDOW,
                temporal_kernels=config.MOMENTUM_KERNELS,
                filters=config.MOMENTUM_FILTERS
            )

        # Cluster 2: Technical cluster (percent_off_50ma, percent_off_200ma)
        if self.use_technical:
            self.technical_cluster = TechnicalCluster(
                n_assets=n_assets,
                n_days=config.LOOKBACK_WINDOW,
                temporal_kernels=config.TECHNICAL_KERNELS,
                filters=config.TECHNICAL_FILTERS
            )

        # Cluster 3: Regime cluster (RegimeCNN - multi-window temporal CNN)
        if self.use_regime:
            self.regime_cluster = RegimeCNN(
                n_features=n_regime_features,
                regime_windows=config.REGIME_WINDOWS,  # [20, 40, 60]
                temporal_kernels=config.REGIME_KERNELS,  # [5, 10, 20]
                filters=config.REGIME_FILTERS,
                dropout=config.REGIME_DROPOUT
            )

        # Fully connected layers (fusion)
        feature_dim = 0
        if self.use_momentum:
            feature_dim += self.momentum_cluster.feature_dim
        if self.use_technical:
            feature_dim += self.technical_cluster.feature_dim
        if self.use_regime:
            feature_dim += self.regime_cluster.feature_dim

        self.fc1 = nn.Linear(feature_dim, config.HIDDEN_DIM)
        self.relu1 = nn.ReLU()  # Better for returns (can be negative)
        self.dropout1 = nn.Dropout(config.DROPOUT_RATE)

        self.fc2 = nn.Linear(config.HIDDEN_DIM, config.HIDDEN_DIM)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(config.DROPOUT_RATE)

        # Output layer: No activation (linear) for regression
        self.output = nn.Linear(config.HIDDEN_DIM, n_assets)

    def add_group_indicators(self, momentum_data):
        """
        Add group one-hot indicators as additional channels

        Args:
            momentum_data: [batch, 1, lags=60, assets=9, days=60]

        Returns:
            augmented: [batch, 4, lags=60, assets=9, days=60]
                       Channel 0: original lag features
                       Channel 1: AGG indicator (1 for XLK/XLY)
                       Channel 2: CYC indicator (1 for XLE/XLI/XLF/XLB)
                       Channel 3: DEF indicator (1 for XLP/XLV/XLU)
        """
        batch, _, lags, assets, days = momentum_data.shape
        device = momentum_data.device

        # Create group indicator channels
        # Shape: [batch, 3, lags, assets, days]
        group_indicators = torch.zeros(batch, 3, lags, assets, days, device=device)

        for asset_idx in range(assets):
            group_idx = self.asset_to_group[asset_idx].item()
            # Set indicator to 1 for this asset's group
            group_indicators[:, group_idx, :, asset_idx, :] = 1.0

        # Concatenate: [batch, 1+3, lags, assets, days]
        augmented = torch.cat([momentum_data, group_indicators], dim=1)

        return augmented

    def forward(self, momentum_data=None, regime_data=None, technical_data=None):
        """
        Args:
            momentum_data: [batch, 1, lags=60, assets=9, days=60] (optional if momentum disabled)
            regime_data: [batch, 10, 60] temporal window (optional if regime disabled)
            technical_data: [batch, 2, assets=9, days=60] (optional if technical disabled)
                           Channel 0: percent_off_50ma
                           Channel 1: percent_off_200ma

        Returns:
            predictions: [batch, 9] predicted forward excess returns
        """
        feature_list = []

        # Cluster 1: Extract features from hierarchical momentum cluster
        if self.use_momentum:
            if momentum_data is None:
                raise ValueError("momentum_data required when USE_MOMENTUM_CLUSTER=True")
            augmented_data = self.add_group_indicators(momentum_data)
            momentum_features = self.momentum_cluster(augmented_data)
            feature_list.append(momentum_features)

        # Cluster 2: Extract technical features
        if self.use_technical:
            if technical_data is None:
                raise ValueError("technical_data required when USE_TECHNICAL_CLUSTER=True")
            technical_features = self.technical_cluster(technical_data)
            feature_list.append(technical_features)

        # Cluster 3: Extract regime features
        if self.use_regime:
            if regime_data is None:
                raise ValueError("regime_data required when USE_REGIME_CLUSTER=True")
            regime_features = self.regime_cluster(regime_data)
            feature_list.append(regime_features)

        # Fusion: Concatenate all enabled cluster features
        features = torch.cat(feature_list, dim=1)

        # Fully connected layers with ReLU (better for unbounded returns)
        x = self.fc1(features)
        x = self.relu1(x)
        x = self.dropout1(x)

        x = self.fc2(x)
        x = self.relu2(x)
        x = self.dropout2(x)

        # Output layer: Linear activation for regression (returns can be negative)
        predictions = self.output(x)

        return predictions

