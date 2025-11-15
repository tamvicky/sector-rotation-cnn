"""
Main training entry point - handles config loading
"""
import sys
import os
import argparse

if __name__ == '__main__':
    # Parse arguments FIRST, before any imports from src
    parser = argparse.ArgumentParser(description='Train Clustered CNN for Sector Rotation Prediction')
    parser.add_argument('--config', type=str, required=True,
                        help='Config module name (e.g., config_momentum_only, config_momentum_regime)')
    args = parser.parse_args()

    # Add project root to Python path
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    print(f"\n=== Loading Config: {args.config} ===")
    os.environ['TRAIN_CONFIG_MODULE'] = args.config

    # NOW import - config will be loaded correctly
    from src.train import main

    # Run training
    main()
