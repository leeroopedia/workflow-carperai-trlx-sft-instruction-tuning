#!/usr/bin/env python3
"""
Model Evaluation Script

Loads a fine-tuned model and generates text from evaluation prompts
to assess training quality.

Usage:
    python scripts/evaluate.py --model-path sft-model --prompts "Once upon a time" "The best thing about"
    python scripts/evaluate.py --model-path sft-model --num-samples 10
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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
        "--model-path",
        type=str,
        required=True,
        help="Path to the fine-tuned model directory",
    )
    parser.add_argument(
        "--prompts",
        type=str,
        nargs="+",
        default=["Once upon a time", "The meaning of life is", "In summary,"],
        help="Prompts to generate completions for",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=100,
        help="Maximum number of tokens to generate (default: 100)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (default: 0.7)",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.9,
        help="Top-p (nucleus) sampling threshold (default: 0.9)",
    )
    parser.add_argument(
        "--num-return-sequences",
        type=int,
        default=1,
        help="Number of sequences to generate per prompt (default: 1)",
    )
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger.info("Loading model from '%s'", args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(args.model_path)
    model.eval()

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    logger.info("Generating completions for %d prompts", len(args.prompts))
    print("\n" + "=" * 60)

    for prompt in args.prompts:
        inputs = tokenizer(prompt, return_tensors="pt", padding=True)
        outputs = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            do_sample=True,
            num_return_sequences=args.num_return_sequences,
            pad_token_id=tokenizer.pad_token_id,
        )

        print(f"\nPrompt: {prompt}")
        print("-" * 40)
        for i, output in enumerate(outputs):
            generated = tokenizer.decode(output, skip_special_tokens=True)
            if args.num_return_sequences > 1:
                print(f"  [{i+1}] {generated}")
            else:
                print(f"  {generated}")
        print()

    print("=" * 60)
    logger.info("Evaluation complete.")


if __name__ == "__main__":
    main()
