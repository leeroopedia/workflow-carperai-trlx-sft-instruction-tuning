"""
Training configuration builder for SFT workflows.

Builds a TRLConfig from either YAML config files or programmatic overrides,
using trlx's default_sft_config() as the base.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from trlx.data.configs import TRLConfig
from trlx.data.default_configs import default_sft_config

logger = logging.getLogger(__name__)


def load_yaml_config(config_path: str) -> Dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Dictionary of configuration values.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path) as f:
        config = yaml.safe_load(f)

    logger.info("Loaded config from %s", config_path)
    return config


def build_sft_config(
    config_path: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> TRLConfig:
    """Build a TRLConfig for SFT training.

    Starts from the trlx default SFT config, then optionally applies
    overrides from a YAML file and/or a dictionary.

    Args:
        config_path: Optional path to a YAML config file. Values from
            this file override the defaults.
        overrides: Optional dictionary of additional overrides, applied
            after the YAML config. Supports dotted keys
            (e.g., "train.batch_size": 16).

    Returns:
        Fully configured TRLConfig ready for training.

    Example:
        >>> config = build_sft_config("config/alpaca.yaml")
        >>> config = build_sft_config(overrides={"train.batch_size": 16})
    """
    config = default_sft_config()

    if config_path is not None:
        yaml_config = load_yaml_config(config_path)
        trlx_overrides = _yaml_to_trlx_overrides(yaml_config)
        config = config.evolve(**trlx_overrides)
        logger.info("Applied YAML config overrides from %s", config_path)

    if overrides:
        config = TRLConfig.update(config.to_dict(), overrides)
        logger.info("Applied %d programmatic overrides", len(overrides))

    return config


def _yaml_to_trlx_overrides(yaml_config: Dict[str, Any]) -> Dict[str, Any]:
    """Convert YAML config structure to trlx evolve() kwargs.

    Maps the user-friendly YAML structure to the nested dict format
    expected by TRLConfig.evolve().

    Args:
        yaml_config: Parsed YAML config dictionary.

    Returns:
        Dictionary of kwargs for TRLConfig.evolve().
    """
    overrides = {}

    if "model" in yaml_config:
        overrides["model"] = yaml_config["model"]

    if "tokenizer" in yaml_config:
        overrides["tokenizer"] = yaml_config["tokenizer"]

    if "train" in yaml_config:
        overrides["train"] = yaml_config["train"]

    if "optimizer" in yaml_config:
        opt = yaml_config["optimizer"]
        overrides["optimizer"] = {
            "name": opt.get("name", "adamw"),
            "kwargs": {
                k: v for k, v in opt.items() if k != "name"
            },
        }

    if "scheduler" in yaml_config:
        sched = yaml_config["scheduler"]
        overrides["scheduler"] = {
            "name": sched.get("name", "cosine_annealing"),
            "kwargs": {
                k: v for k, v in sched.items() if k != "name"
            },
        }

    if "generation" in yaml_config:
        overrides["method"] = {"gen_kwargs": yaml_config["generation"]}

    return overrides
