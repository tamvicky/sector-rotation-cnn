"""
Configuration: Momentum + Regime Clusters - 10-Day Prediction
"""

# Asset configuration
ASSETS = ['XLK', 'XLY', 'XLE', 'XLI', 'XLF', 'XLB', 'XLP', 'XLV', 'XLU']

GROUPS = {
    'AGG': ['XLK', 'XLY'],       # Aggressive
    'CYC': ['XLE', 'XLI', 'XLF', 'XLB'],  # Cyclical
    'DEF': ['XLP', 'XLV', 'XLU']  # Defensive
}

# Data configuration - FLEXIBLE PARAMETERS
LOOKBACK_WINDOW = 60
TARGET_HORIZON = 10

# Temporal kernel scales for each cluster
MOMENTUM_KERNELS = [5, 10, 20, 40]  # Multi-scale temporal patterns
#TECHNICAL_KERNELS = [5, 10, 20, 40]

# Regime CNN configuration - MULTI-WINDOW TEMPORAL SCALES
REGIME_WINDOWS = [20, 40, 60]
REGIME_KERNELS = [5, 10, 20]
REGIME_DROPOUT = 0.35

REGIME_WINDOW = max(REGIME_WINDOWS)  # Use longest window (60) for data loading

BATCH_SIZE = 48
LEARNING_RATE = 0.0001
NUM_EPOCHS = 50       
DROPOUT_RATE = 0.35   
WEIGHT_DECAY = 5e-5   
GRADIENT_CLIP = 1.0   
WARMUP_EPOCHS = 3     

# Loss function configuration
LOSS_FUNCTION = 'MAE'   # Options: 'MAE' (L1Loss) or 'MSE' (MSELoss), default: MAE

# Cluster Configuration - MOMENTUM + REGIME (BEST BASELINE)
USE_MOMENTUM_CLUSTER = True   
USE_TECHNICAL_CLUSTER = False 
USE_REGIME_CLUSTER = True     

# Cluster-specific settings
MOMENTUM_FILTERS = 16       
#TECHNICAL_FILTERS = 8     
REGIME_FILTERS = 32        

# Data splits
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Model configuration
CONV_FILTERS = 16       # Default conv filters (used by MOMENTUM_FILTERS)
HIDDEN_DIM = 128        # Hidden dimension for FC layers

# File paths
DATA_DIR = 'data/2010_2024_v8'
OUTPUT_DIR = 'experiments'
CHECKPOINT_DIR = 'checkpoints'

# Seed for reproducibility
RANDOM_SEED = 42
