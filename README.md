# BIRD: Bootstrapped Iterative Self-Reasoning Distillation

Official implementation of "Better Starts, Better Ends: Bootstrapped Iterative Self-Reasoning Distillation for Compressed Reasoning."

## Overview

BIRD is a two-stage distribution matching framework for reasoning compression. The first stage uses a lightweight SFT bootstrap to obtain a warm-start model with cleaner prefix support. This repository focuses on the second stage, on-policy reverse-KL self-distillation (OPSD), together with data preparation and evaluation utilities. You can produce the SFT warm-start checkpoint with your preferred SFT framework, such as LLaMA-Factory, and then use it as the input model for OPSD refinement.

## Installation

```bash
conda env create -f environment.yml
conda activate opsd
```

## Quick Start

### 1. Prepare Data

We provide processed OPSD train/validation files under `data/`:

```text
data/train.parquet
data/val.parquet
```

Each parquet file contains `sd_prompt` and `sft_prompt` columns. `sd_prompt` is used for student rollouts, and `sft_prompt` is used for the concise context.

### 2. Prepare a Warm-Start Model

Train the SFT bootstrap checkpoint outside this repository, for example with LLaMA-Factory, using concise traces generated from the base model. The resulting checkpoint should be passed to `--model_name_or_path` in the OPSD command below.

### 3. OPSD Refinement

```bash
bash scripts/run_8b_bird.sh
```

Before launching, edit the script to set `--model_name_or_path` to your warm-start checkpoint and `--output_dir` to your desired output directory.

### 4. Evaluation

```bash
bash eval/run_eval.sh
```

Before launching, edit `eval/run_eval.sh` to set `BASE_MODEL`, and optionally set `CHECKPOINT_ROOT` if you want to evaluate a LoRA checkpoint.

## Citation

## Citation

If you find this repository useful, please consider cite our paper:

```bibtex
@article{dong2026better,
  title   = {Better Starts, Better Ends: Bootstrapped Iterative Self-Reasoning Distillation for Compressed Reasoning},
  author  = {Dong, Leichao and Zhang, Dongxu and Sun, Yiding and Wang, Qirui and Wang, Yuhan and Chen, Lin and Zhu, Jihua},
  journal = {arXiv preprint arXiv:2607.15736},
  year    = {2026}
}
```


## License

MIT
