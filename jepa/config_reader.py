"""Read and validate experiment configuration from YAML."""

from pathlib import Path
from typing import Any

import yaml


CONFIG_KEYS = {
    "room_size",
    "agent_size",
    "embed_dim",
    "n_train_transitions",
    "n_epochs",
    "batch_size",
    "n_probe_samples",
    "n_eval_episodes",
    "max_steps",
    "n_sequences",
    "horizon",
}


def load_config(config_path: str | Path = "config.yaml") -> dict[str, int]:
    """Load the experiment settings and reject missing or unknown values."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as config_file:
        values: Any = yaml.safe_load(config_file)

    if not isinstance(values, dict):
        raise ValueError("Configuration must contain a YAML mapping")

    missing_keys = CONFIG_KEYS - values.keys()
    unknown_keys = values.keys() - CONFIG_KEYS
    if missing_keys:
        raise ValueError(f"Missing configuration values: {sorted(missing_keys)}")
    if unknown_keys:
        raise ValueError(f"Unknown configuration values: {sorted(unknown_keys)}")

    config = {key: values[key] for key in CONFIG_KEYS}
    invalid_values = [key for key, value in config.items() if isinstance(value, bool) or not isinstance(value, int)]
    if invalid_values:
        raise TypeError(f"Configuration values must be integers: {sorted(invalid_values)}")
    if any(value <= 0 for value in config.values()):
        raise ValueError("All configuration values must be positive")

    return config
