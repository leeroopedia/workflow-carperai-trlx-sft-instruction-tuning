"""
SFT training execution using trlx.

Orchestrates the full training workflow: configuring the run, launching
trlx.train(), and saving the resulting model.
"""

import logging
from typing import Callable, Dict, List, Optional, Union

import trlx
from trlx.data.configs import TRLConfig

logger = logging.getLogger(__name__)


def run_sft_training(
    samples: Union[List[str], List[List[str]]],
    config: TRLConfig,
    eval_prompts: Optional[List[str]] = None,
    metric_fn: Optional[Callable] = None,
    output_dir: Optional[str] = None,
) -> str:
    """Run the SFT training loop and save the fine-tuned model.

    This is the main training entry point. It calls trlx.train() with the
    provided samples and configuration, then saves the resulting model to
    a HuggingFace-compatible directory.

    Args:
        samples: Training data. Either a list of strings (plain text SFT)
            or a list of [prompt, completion] pairs (instruction tuning).
        config: TRLConfig with SFT method configuration.
        eval_prompts: Optional list of prompts for periodic evaluation.
        metric_fn: Optional function for computing evaluation metrics.
            Signature: metric_fn(samples, prompts, outputs) -> Dict[str, List[float]]
        output_dir: Directory to save the fine-tuned model. If None,
            defaults to "sft-model".

    Returns:
        Path to the saved model directory.

    Example:
        >>> from src.training.config import build_sft_config
        >>> config = build_sft_config("config/default.yaml")
        >>> model_path = run_sft_training(
        ...     samples=["Sample text 1", "Sample text 2"],
        ...     config=config,
        ... )
    """
    if output_dir is None:
        output_dir = "sft-model"

    logger.info("Starting SFT training with %d samples", len(samples))
    logger.info("Model: %s", config.model.model_path)
    logger.info("Batch size: %d", config.train.batch_size)
    logger.info("Total steps: %d", config.train.total_steps)

    if isinstance(samples[0], list):
        logger.info("Training mode: instruction tuning (prompt-completion pairs)")
    else:
        logger.info("Training mode: plain text SFT")

    trainer = trlx.train(
        samples=samples,
        eval_prompts=eval_prompts,
        metric_fn=metric_fn,
        config=config,
    )

    logger.info("Training complete. Saving model to '%s'", output_dir)
    trainer.save_pretrained(output_dir)
    logger.info("Model saved successfully to '%s'", output_dir)

    return output_dir
