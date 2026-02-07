"""
Prompt templates for formatting instruction-following datasets.

These templates convert raw dataset rows into [prompt, completion] pairs
that the SFT trainer can consume.
"""

from typing import Dict, List, Union


def alpaca_template(row: Dict[str, str]) -> List[str]:
    """Format an Alpaca-style dataset row into a [prompt, completion] pair.

    The Alpaca format has three fields: instruction, input (optional), and output.
    When input is present, it's included as additional context.

    Args:
        row: Dictionary with keys "instruction", "input", and "output".

    Returns:
        [prompt, completion] pair as a two-element list.

    Example:
        >>> row = {"instruction": "Translate to French.", "input": "Hello", "output": "Bonjour"}
        >>> prompt, completion = alpaca_template(row)
    """
    instruction = row["instruction"]
    input_text = row.get("input", "")
    output = row["output"]

    if input_text:
        prefix = (
            "Below is an instruction that describes a task, paired with an input "
            "that provides further context. "
            "Write a response that appropriately completes the request."
        )
        prompt = (
            f"{prefix}\n\n### Instruction:\n{instruction}\n\n"
            f"### Input:\n{input_text}\n\n### Response:\n"
        )
    else:
        prefix = (
            "Below is an instruction that describes a task. "
            "Write a response that appropriately completes the request."
        )
        prompt = f"{prefix}\n\n### Instruction:\n{instruction}\n\n### Response:\n"

    return [prompt, output]


def format_prompt_completion_pairs(
    rows: List[Dict[str, str]],
    template_fn: callable = alpaca_template,
) -> List[List[str]]:
    """Apply a template function to a list of dataset rows.

    Args:
        rows: List of dataset row dictionaries.
        template_fn: Function that converts a row to a [prompt, completion] pair.

    Returns:
        List of [prompt, completion] pairs.
    """
    return [template_fn(row) for row in rows]
