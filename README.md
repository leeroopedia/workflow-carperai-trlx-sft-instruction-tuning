# SFT Instruction Tuning with trlX

> Supervised fine-tuning (SFT) of language models on text or instruction-following datasets using the trlX framework.

## Overview

### What is this?

This workflow fine-tunes a pretrained language model to follow instructions or imitate a target style by training on curated demonstration data. It uses standard supervised learning (next-token prediction) — the simplest and most reliable approach to adapting a language model to new tasks.

### Why use this?

Without fine-tuning, pretrained language models generate generic text and often fail to follow specific instructions. This workflow bridges that gap: given a dataset of high-quality examples, it teaches the model to produce similar outputs. SFT is also the standard first stage before RLHF (reinforcement learning from human feedback), making it a foundational step in modern LLM alignment pipelines.

### When to use this?

Use this workflow when you have:

- A dataset of high-quality text you want the model to replicate (e.g., positive reviews, domain-specific documents)
- Instruction-response pairs for teaching a model to follow instructions (e.g., Alpaca, Dolly)
- A need for a supervised warm-up model before PPO or ILQL reinforcement learning

**Example use cases:**
- Fine-tuning GPT-2 on positive movie reviews to generate upbeat text
- Training GPT-J on Alpaca instructions for a general-purpose assistant
- Creating an SFT base model as Stage 1 of a 3-stage RLHF pipeline

---

## Quick Start

### Prerequisites

- Python 3.10+
- GPU with 8+ GB VRAM (for GPT-2); 24+ GB for larger models like GPT-J
- CUDA 11.7+

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-carperai-trlx-sft-instruction-tuning.git
cd workflow-carperai-trlx-sft-instruction-tuning
pip install -r requirements.txt
```

### Basic Usage

```bash
# Plain text SFT on positive IMDB reviews (GPT-2, small and fast)
python scripts/train.py --mode plain_text --dataset imdb --filter-positive

# Instruction tuning on Alpaca dataset (requires larger GPU)
python scripts/train.py --mode instruction --dataset tatsu-lab/alpaca --config config/alpaca.yaml

# Evaluate the trained model
python scripts/evaluate.py --model-path sft-model --prompts "Tell me about science"
```

---

## Project Structure

```
workflow-carperai-trlx-sft-instruction-tuning/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml           # Default training hyperparameters (GPT-2)
│   └── alpaca.yaml            # Alpaca instruction tuning config (GPT-J)
├── src/
│   ├── data/
│   │   ├── dataset.py         # Dataset loading (plain text & instruction)
│   │   └── templates.py       # Prompt templates (Alpaca format)
│   ├── training/
│   │   ├── config.py          # TRLConfig builder from YAML/overrides
│   │   └── trainer.py         # Training orchestration via trlx.train()
│   └── utils/
│       └── metrics.py         # Evaluation metric functions
└── scripts/
    ├── train.py               # Main training entry point
    └── evaluate.py            # Model evaluation and generation
```

**Why this structure?** This follows ML training conventions: `config/` for hyperparameters, `src/` for library code organized by responsibility (data, training, utils), and `scripts/` for runnable entry points. This separation makes it straightforward to swap datasets, change models, or extend the pipeline.

---

## Configuration

Training is configured through YAML files in `config/`. The system loads trlx's default SFT config, then applies overrides from your YAML file.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model.model_path` | HuggingFace model name or local path | `gpt2` |
| `model.num_layers_unfrozen` | Layers to train (-1 = all) | `-1` |
| `train.seq_length` | Maximum sequence length | `1024` |
| `train.batch_size` | Training batch size per device | `8` |
| `train.total_steps` | Total training steps | `1000` |
| `train.eval_interval` | Steps between evaluations | `100` |
| `optimizer.lr` | Learning rate | `1e-4` |
| `generation.max_new_tokens` | Max tokens generated during eval | `40` |

### Using Config Files

```bash
# Use the default config (GPT-2, general purpose)
python scripts/train.py --mode plain_text --dataset imdb

# Use the Alpaca config (GPT-J, instruction tuning)
python scripts/train.py --mode instruction --dataset tatsu-lab/alpaca --config config/alpaca.yaml
```

### Overriding Parameters

```bash
# Override via JSON string
python scripts/train.py --mode plain_text --dataset imdb \
    --overrides '{"train.batch_size": 16, "train.total_steps": 500}'
```

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows five steps:

#### 1. Configure Training
Load a default SFT config and optionally override hyperparameters. Use `config/default.yaml` for GPT-2 or `config/alpaca.yaml` for GPT-J instruction tuning.

#### 2. Prepare Training Data
Load data from HuggingFace Hub. Two formats are supported:
- **Plain text** (`List[str]`): The model learns next-token prediction on full sequences
- **Prompt-completion pairs** (`List[[prompt, completion]]`): Loss is computed only on completion tokens

#### 3. Define Evaluation Metrics (Optional)
A metric function can monitor training quality by scoring generated text during periodic evaluations. The built-in `build_sentiment_metric_fn()` uses a sentiment classifier.

#### 4. Launch SFT Training
`trlx.train()` dispatches to `AccelerateSFTTrainer`, which handles tokenization, data collation, gradient accumulation, mixed precision, distributed training, and checkpointing.

#### 5. Save the Fine-Tuned Model
The trained model is saved in HuggingFace-compatible format, ready for inference, Hub upload, or as input to RLHF (PPO/ILQL).

### Training Modes

**Plain Text SFT** — Train on a collection of text samples:
```bash
python scripts/train.py --mode plain_text --dataset imdb --filter-positive
```

**Instruction Tuning** — Train on instruction-response pairs:
```bash
python scripts/train.py --mode instruction --dataset tatsu-lab/alpaca --config config/alpaca.yaml
```

### Multi-GPU Training

Use `accelerate` for distributed training:
```bash
accelerate launch scripts/train.py --mode instruction --dataset tatsu-lab/alpaca --config config/alpaca.yaml
```

### Advanced Options

| Flag | Description |
|------|-------------|
| `--config PATH` | YAML config file path |
| `--mode {plain_text,instruction}` | Training mode |
| `--dataset NAME` | HuggingFace dataset identifier |
| `--split SPLIT` | Dataset split (default: `train`) |
| `--text-column COL` | Text column name for plain text mode |
| `--filter-positive` | Filter to positive-label samples only |
| `--output-dir DIR` | Model save directory (default: `sft-model`) |
| `--eval-prompts "..." "..."` | Custom evaluation prompts |
| `--overrides '{...}'` | JSON config overrides |

---

## References

- [trlX Repository](https://github.com/CarperAI/trlx) — The underlying training framework
- [trlX Documentation](https://trlX.readthedocs.io)
- [Training language models to follow instructions (InstructGPT)](https://arxiv.org/abs/2203.02155)
- [Alpaca: A Strong, Replicable Instruction-Following Model](https://crfm.stanford.edu/2023/03/13/alpaca.html)

---

## License

This project is provided under the MIT License. The trlX framework it depends on is licensed under the MIT License.
