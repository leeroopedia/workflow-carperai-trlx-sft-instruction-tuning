"""
Dataset loading and preprocessing for SFT training.

Supports two modes:
  - Plain text: List[str] for domain adaptation / style transfer
  - Instruction pairs: List[List[str]] for instruction-following fine-tuning
"""

import logging
from typing import Callable, List, Optional, Union

from datasets import load_dataset

logger = logging.getLogger(__name__)


def load_plain_text_dataset(
    dataset_name: str,
    split: str = "train",
    text_column: str = "text",
    filter_fn: Optional[Callable] = None,
) -> List[str]:
    """Load a plain text dataset from HuggingFace Hub.

    Args:
        dataset_name: HuggingFace dataset identifier (e.g., "imdb").
        split: Dataset split to load (e.g., "train", "train+test").
        text_column: Name of the column containing text samples.
        filter_fn: Optional filter function applied to each sample.

    Returns:
        List of text strings for SFT training.

    Example:
        >>> samples = load_plain_text_dataset(
        ...     "imdb", split="train+test",
        ...     filter_fn=lambda s: s["label"] == 1,
        ... )
    """
    logger.info("Loading dataset '%s' (split: %s)", dataset_name, split)
    dataset = load_dataset(dataset_name, split=split)

    if filter_fn is not None:
        original_size = len(dataset)
        dataset = dataset.filter(filter_fn)
        logger.info(
            "Filtered dataset from %d to %d samples", original_size, len(dataset)
        )

    samples = dataset[text_column]
    logger.info("Loaded %d plain text samples", len(samples))
    return samples


def load_instruction_dataset(
    dataset_name: str,
    split: str = "train",
    format_fn: Optional[Callable] = None,
) -> Union[List[List[str]], List[str]]:
    """Load an instruction-following dataset and format as prompt-completion pairs.

    Args:
        dataset_name: HuggingFace dataset identifier (e.g., "tatsu-lab/alpaca").
        split: Dataset split to load.
        format_fn: Function that takes a dataset row and returns either a
            [prompt, completion] pair or a single string. If None, expects
            the dataset to have "prompt" and "completion" columns.

    Returns:
        List of [prompt, completion] pairs or list of strings.

    Example:
        >>> from src.data.templates import alpaca_template
        >>> pairs = load_instruction_dataset(
        ...     "tatsu-lab/alpaca",
        ...     format_fn=alpaca_template,
        ... )
    """
    logger.info("Loading instruction dataset '%s' (split: %s)", dataset_name, split)
    dataset = load_dataset(dataset_name, split=split)

    if format_fn is not None:
        samples = [format_fn(row) for row in dataset]
    else:
        samples = [[row["prompt"], row["completion"]] for row in dataset]

    logger.info("Loaded %d instruction samples", len(samples))
    return samples
