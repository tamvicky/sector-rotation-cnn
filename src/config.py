"""
Configuration Loader - Fail Fast, No Defaults

Loads config specified by TRAIN_CONFIG_MODULE environment variable (set by train.py).
Raises error if config module not found or cannot be loaded.
No fallback config - explicit config required.
"""
import os
import importlib
import sys

# Get config module name from environment variable (set by train.py)
_config_module_name = os.environ.get('TRAIN_CONFIG_MODULE', None)

if not _config_module_name:
    raise RuntimeError(
        "ERROR: No config module specified. Use --config <config_name> to specify a config."
    )

# Load the specified config module - fail fast if not found
print(f"Loading config from: src.{_config_module_name}")

try:
    _config_module = importlib.import_module(f'src.{_config_module_name}')

    # Import all public attributes from the config module into this namespace
    for _attr in dir(_config_module):
        if not _attr.startswith('_'):
            globals()[_attr] = getattr(_config_module, _attr)

    print(f"Config loaded: USE_MOMENTUM={USE_MOMENTUM_CLUSTER}, "
          f"USE_TECHNICAL={USE_TECHNICAL_CLUSTER}, "
          f"USE_REGIME={USE_REGIME_CLUSTER}")
    print(f"   TARGET_HORIZON={TARGET_HORIZON} days, LOOKBACK_WINDOW={LOOKBACK_WINDOW} days")

except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        f"ERROR: Config module 'src.{_config_module_name}' not found."
    ) from e

except AttributeError as e:
    raise AttributeError(
        f"ERROR: Config module 'src.{_config_module_name}' is missing required attributes.\n"
        f"   Error: {e}"
    ) from e

except Exception as e:
    raise RuntimeError(
        f"ERROR: Error loading config 'src.{_config_module_name}': {e}"
    ) from e

# Configuration Validation
def validate_config():
    """Validate configuration parameters loaded from config module"""
    errors = []

    # At least one cluster must be enabled
    if not (USE_MOMENTUM_CLUSTER or USE_TECHNICAL_CLUSTER or USE_REGIME_CLUSTER):
        errors.append("At least one cluster (MOMENTUM/TECHNICAL/REGIME) must be enabled")

    # Lookback window must be positive
    if LOOKBACK_WINDOW <= 0:
        errors.append(f"LOOKBACK_WINDOW must be positive, got {LOOKBACK_WINDOW}")

    # Target horizon must be positive
    if TARGET_HORIZON <= 0:
        errors.append(f"TARGET_HORIZON must be positive, got {TARGET_HORIZON}")

    # Validate kernels don't exceed lookback window
    if USE_MOMENTUM_CLUSTER:
        if 'MOMENTUM_KERNELS' not in globals():
            errors.append("USE_MOMENTUM_CLUSTER=True but MOMENTUM_KERNELS not defined")
        elif max(MOMENTUM_KERNELS) > LOOKBACK_WINDOW:
            errors.append(f"MOMENTUM_KERNELS max ({max(MOMENTUM_KERNELS)}) exceeds LOOKBACK_WINDOW ({LOOKBACK_WINDOW})")

    if USE_TECHNICAL_CLUSTER:
        if 'TECHNICAL_KERNELS' not in globals():
            errors.append("USE_TECHNICAL_CLUSTER=True but TECHNICAL_KERNELS not defined")
        elif max(TECHNICAL_KERNELS) > LOOKBACK_WINDOW:
            errors.append(f"TECHNICAL_KERNELS max ({max(TECHNICAL_KERNELS)}) exceeds LOOKBACK_WINDOW ({LOOKBACK_WINDOW})")

    if USE_REGIME_CLUSTER:
        if 'REGIME_WINDOWS' not in globals():
            errors.append("USE_REGIME_CLUSTER=True but REGIME_WINDOWS not defined")
        elif max(REGIME_WINDOWS) > LOOKBACK_WINDOW:
            errors.append(f"REGIME_WINDOWS max ({max(REGIME_WINDOWS)}) exceeds LOOKBACK_WINDOW ({LOOKBACK_WINDOW})")

    if errors:
        raise ValueError("Configuration validation failed:\n  - " + "\n  - ".join(errors))

    return True
