#!/usr/bin/env python3
"""
SFT Training Entry Point

Runs supervised fine-tuning on either plain text or instruction-following
datasets using the trlx framework.

Usage:
    # Train on positive IMDB reviews (plain text SFT)
    python scripts/train.py --mode plain_text --dataset imdb

    # Train on Alpaca instructions (instruction tuning)
    python scripts/train.py --mode instruction --dataset tatsu-lab/alpaca --config config/alpaca.yaml

    # Train with a custom config
    python scripts/train.py --config config/default.yaml --mode plain_text --dataset imdb

    # Override specific parameters
    python scripts/train.py --mode plain_text --dataset imdb --overrides '{"train.batch_size": 16}'
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import load_instruction_dataset, load_plain_text_dataset
from src.data.templates import alpaca_template
from src.training.config import build_sft_config
from src.training.trainer import run_sft_training

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file (default: uses trlx defaults)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["plain_text", "instruction"],
        default="plain_text",
        help="Training mode: 'plain_text' for text SFT, 'instruction' for instruction tuning",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="imdb",
        help="HuggingFace dataset name (default: imdb)",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        help="Dataset split to use (default: train)",
    )
    parser.add_argument(
        "--text-column",
        type=str,
        default="text",
        help="Column name for text data in plain_text mode (default: text)",
    )
    parser.add_argument(
        "--filter-positive",
        action="store_true",
        help="Filter to only positive sentiment samples (for IMDB-like datasets)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="sft-model",
        help="Directory to save the fine-tuned model (default: sft-model)",
    )
    parser.add_argument(
        "--eval-prompts",
        type=str,
        nargs="*",
        default=None,
        help="Evaluation prompts (space-separated strings)",
    )
    parser.add_argument(
        "--overrides",
        type=str,
        default="{}",
        help='JSON string of config overrides (e.g., \'{"train.batch_size": 16}\')',
    )
    args = parser.parse_args()

    # Build configuration
    overrides = json.loads(args.overrides) if args.overrides != "{}" else None
    config = build_sft_config(config_path=args.config, overrides=overrides)

    # Load dataset
    if args.mode == "plain_text":
        filter_fn = None
        if args.filter_positive:
            filter_fn = lambda sample: sample["label"] == 1
        samples = load_plain_text_dataset(
            dataset_name=args.dataset,
            split=args.split,
            text_column=args.text_column,
            filter_fn=filter_fn,
        )
    elif args.mode == "instruction":
        samples = load_instruction_dataset(
            dataset_name=args.dataset,
            split=args.split,
            format_fn=alpaca_template,
        )
    else:
        raise ValueError(f"Unknown mode: {args.mode}")

    # Set up eval prompts
    eval_prompts = args.eval_prompts
    if eval_prompts is None and args.mode == "plain_text":
        eval_prompts = ["I don't know much about Hungarian underground"] * 64

    # Run training
    logger.info("=" * 60)
    logger.info("SFT Training")
    logger.info("=" * 60)
    logger.info("Mode: %s", args.mode)
    logger.info("Dataset: %s", args.dataset)
    logger.info("Samples: %d", len(samples))
    logger.info("Output: %s", args.output_dir)
    logger.info("=" * 60)

    model_path = run_sft_training(
        samples=samples,
        config=config,
        eval_prompts=eval_prompts,
        output_dir=args.output_dir,
    )

    logger.info("Training complete! Model saved to: %s", model_path)


if __name__ == "__main__":
    main()
