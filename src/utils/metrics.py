"""
Evaluation metric functions for monitoring SFT training quality.

These functions are called periodically during training to assess
model behavior on evaluation prompts.
"""

import logging
import os
from typing import Callable, Dict, List

logger = logging.getLogger(__name__)


def build_sentiment_metric_fn(
    model_name: str = "lvwerra/distilbert-imdb",
    batch_size: int = 256,
) -> Callable[[List[str], List[str], List[str]], Dict[str, List[float]]]:
    """Build a sentiment-based evaluation metric function.

    Creates a metric function that scores generated text using a sentiment
    classifier. Useful for monitoring whether the model is learning to
    generate positive/negative text.

    Args:
        model_name: HuggingFace model for sentiment classification.
        batch_size: Batch size for the sentiment pipeline.

    Returns:
        A metric function with signature:
            metric_fn(samples, prompts, outputs) -> {"sentiments": List[float]}

    Example:
        >>> metric_fn = build_sentiment_metric_fn()
        >>> scores = metric_fn(["Great movie!"], ["Review:"], ["Great movie!"])
    """
    from transformers import pipeline

    device = 0 if int(os.environ.get("LOCAL_RANK", 0)) == 0 else -1

    sentiment_pipeline = pipeline(
        "sentiment-analysis",
        model_name,
        top_k=2,
        truncation=True,
        batch_size=batch_size,
        device=device,
    )

    def _get_positive_score(scores: List[Dict]) -> float:
        """Extract positive sentiment probability from pipeline output."""
        return dict(map(lambda x: tuple(x.values()), scores))["POSITIVE"]

    def metric_fn(
        samples: List[str], prompts: List[str], outputs: List[str]
    ) -> Dict[str, List[float]]:
        """Compute sentiment scores for generated samples.

        Args:
            samples: Full generated texts.
            prompts: Original prompts.
            outputs: Generated completions.

        Returns:
            Dictionary mapping "sentiments" to a list of positive sentiment scores.
        """
        sentiments = list(map(_get_positive_score, sentiment_pipeline(outputs)))
        return {"sentiments": sentiments}

    return metric_fn
