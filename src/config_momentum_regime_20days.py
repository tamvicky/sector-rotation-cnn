"""
Configuration: Momentum + Regime - 20-Day Prediction
"""

# Asset configuration
ASSETS = ['XLK', 'XLY', 'XLE', 'XLI', 'XLF', 'XLB', 'XLP', 'XLV', 'XLU']

GROUPS = {
    'AGG': ['XLK', 'XLY'],       # Aggressive
    'CYC': ['XLE', 'XLI', 'XLF', 'XLB'],  # Cyclical
    'DEF': ['XLP', 'XLV', 'XLU']  # Defensive
}

# Data configuration
LOOKBACK_WINDOW = 120     
TARGET_HORIZON = 20       

MOMENTUM_KERNELS = [10, 20, 30, 40] 
#TECHNICAL_KERNELS = [10, 20, 30, 40]  

# Regime CNN configuration
REGIME_WINDOWS = [30, 60, 90]       
REGIME_KERNELS = [10, 20, 30]       
REGIME_DROPOUT = 0.15               

# Legacy single window (for backward compatibility)
REGIME_WINDOW = max(REGIME_WINDOWS)

# Training configuration 
BATCH_SIZE = 48         
LEARNING_RATE = 0.00015 
NUM_EPOCHS = 50        
DROPOUT_RATE = 0.10    
WEIGHT_DECAY = 1e-6    
GRADIENT_CLIP = 1.0    
WARMUP_EPOCHS = 5     

# Loss function configuration
LOSS_FUNCTION = 'MSE'   # Options: 'MAE' (L1Loss) or 'MSE' (MSELoss), default: MAE

# Learning rate scheduler
#USE_LR_SCHEDULER = True  # Enable cosine annealing LR decay

# Cluster Configuration
USE_MOMENTUM_CLUSTER = True    # Enable momentum cluster
USE_TECHNICAL_CLUSTER = False  # Disable technical cluster
USE_REGIME_CLUSTER = True      # Enable regime cluster

# Cluster-specific settings - INCREASED CAPACITY
MOMENTUM_FILTERS = 24          # Increased from 16 (more expressive features)
#TECHNICAL_FILTERS = 8          # Not used
REGIME_FILTERS = 40            # Increased from 32 (capture more regime patterns)

# Data splits
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Model configuration - INCREASED CAPACITY
CONV_FILTERS = 24       # Increased from 16 (used by MOMENTUM_FILTERS)
HIDDEN_DIM = 256        # Increased from 128 (more complex feature combinations)

# File paths
DATA_DIR = 'data/2010_2024_v8'
OUTPUT_DIR = 'experiments'
CHECKPOINT_DIR = 'checkpoints'

# Seed for reproducibility
RANDOM_SEED = 42
