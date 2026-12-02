# SparSROT

This repository contains the reference Python implementation used for our SparSROT experiments, including:

- core optimal-transport solvers and sparse SROT approximations;
- synthetic RMAE and runtime experiments;
- the MNIST auto-encoder experiment with Balanced OT, Dense-SROT, and SparSROT objectives;
- the frozen-CLIP multi-label classification experiments on VOC2007 and COCO2014;
- the real COCO cat/2048 category-pool scalability experiment;
- the MNIST Feature-Fréchet-64 evaluation code.

The code is organized so that the default MNIST experiment can be run directly from the configuration file in `mnist_AE/default_experiment_config.json`.

## Repository layout

```text
SparSROT.py              # Core SROT/OT solvers and sparse-kernel utilities
SparSROT_fast.py         # Fast solver implementation used by the experiments
RMAE.py                  # Synthetic relative mean absolute error experiment
runtime.py               # Runtime scaling experiment
plot_RMAE.py             # Plotting script for RMAE results
plot_runtime.py          # Plotting script for runtime results
requirements.txt         # Python dependencies

mnist_AE/
  default_experiment_config.json  # Default MNIST-AE experiment configuration
  run_experiment.py               # Supervisor for training, checkpointing, evaluation
  train.py                        # MNIST auto-encoder trainer
  transport.py                    # AE transport regularizers built on SparSROT_fast.py
  data_preprocessing.py           # MNIST and contamination data loaders
  mnist_fid.py                    # Feature-Fréchet-64 evaluator
  visualize_checkpoint_png.py     # Checkpoint visualization utility
  torch_compat.py                 # Torch checkpoint-loading compatibility helper
  ae/models/mnist.py              # Convolutional MNIST auto-encoder

multi_label_classification/
  default_experiment_config.json  # Final released VLM parameters and portable paths
  run_experiment.py               # Single entry point for feature, mAP, and pool experiments
  data_preprocessing.py           # VOC/COCO splits and real category-pool loaders
  feature_extraction.py           # Frozen curated8 prompt/global/patch features
  transport.py                    # Dense, debiased, and sparse SROT solvers
  baselines.py                    # Trunc-SROT, Nys-SROT, and FeatSROT kernels
  classification.py               # Full-dataset mAP and sparse-fidelity evaluation
  category_pool.py                # cat/2048 RMAE, CPU, wall, and memory benchmark
  evaluation.py                   # Metrics, timers, seed aggregation, and JSON output
  tagclip/                        # Minimal frozen patch-token encoder used by the experiment
```

Experiment outputs, datasets, cached checkpoints, and logs are intentionally not included in the release archive.

## Environment

The code was developed with Python 3.9+ and CPU execution. CUDA can be used for the MNIST auto-encoder if a compatible PyTorch installation is available.

Install the required packages:

```bash
pip install -r requirements.txt
```

Required Python packages:

- `numpy`
- `scipy`
- `pandas`
- `matplotlib`
- `torch`
- `torchvision`

For reproducible CPU timing, we recommend setting BLAS thread counts explicitly:

```bash
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
```

The default MNIST supervisor also sets these variables internally according to `training.blas_threads_per_run`.

## Quick start: default MNIST auto-encoder experiment

From the repository root:

```bash
cd mnist_AE
python run_experiment.py --prepare
python run_experiment.py --device cpu
```

`--prepare` downloads MNIST and the optional real-contamination dataset cache used by the visualization/evaluation utilities.

The default configuration runs:

- dataset: MNIST;
- noise mode: clean;
- methods: `balanced_ot_ae`, `dense_srot_ae`, `sparsrot_ae`;
- reconstruction loss: `bce_l1`;
- regularizer mode: `debiased`;
- batch size: `1000`;
- epochs: `80`;
- maximum train batches per epoch: `60`;
- checkpoint interval: every `10` epochs;
- epsilon: `0.001`;
- SROT lambda: `0.01`;
- SparSROT sparse budget multiplier: `8.0`;
- cross transport maximum iterations: `3000`;
- self-transport maximum iterations: `100`;
- stopping threshold: `1e-8`;
- damping: `0.1`;
- AE regularization weight: `0.5`.

Outputs are written according to the `outputs` block in `default_experiment_config.json`.

## Multi-label classification

The released configuration fixes the final protocol:

- `epsilon=0.001`, `lambda=0.01`, `damping=1`;
- `max_iter=1000`, `stop_thr=1e-6`;
- eight curated prompts per class;
- full VOC2007 test and COCO2014 validation splits;
- debiased SROT classification scores;
- SparSROT budgets `1s0/2s0`, seeds `0/1/2`;
- cat/2048 cross-SROT pool with a `0.18s0` budget.

Edit only the paths in
`multi_label_classification/default_experiment_config.json`, then run:

```bash
python multi_label_classification/run_experiment.py --experiment prepare
python multi_label_classification/run_experiment.py --experiment classification
python multi_label_classification/run_experiment.py --experiment category_pool
```

`prepare` extracts frozen prompt, global, and patch features. Classification
reports mAP and sparse fidelity. The category-pool command reports RMAE,
algorithm CPU/wall time, memory, convergence, and hard-row residuals.

The included `tagclip` directory contains only the frozen ViT patch-token
extractor required to reproduce the local features. It is not trained or
modified by these experiments. These files are derived from TagCLIP/OpenAI
CLIP and retain their accompanying license in `tagclip/LICENSE`.

## Running on CUDA

If your PyTorch installation supports CUDA:

```bash
cd mnist_AE
python run_experiment.py --device cuda
```

Use `--device auto` to let the code select CUDA when available.

## Running fewer jobs

The supervisor launches one training job per method. To limit concurrent jobs:

```bash
cd mnist_AE
python run_experiment.py --device cpu --max-workers 1
```

To train first and evaluate later:

```bash
python run_experiment.py --device cpu --skip-quality
python run_experiment.py --device cpu --skip-train
```

## Changing the MNIST experiment configuration

Edit `mnist_AE/default_experiment_config.json`.

The current code supports two data modes:

```json
"scope": {
  "dataset": "MNIST",
  "noise_type": "clean",
  "contamination": {
    "dataset": "fashion_mnist",
    "rate": 0.0
  }
}
```

For real dataset contamination, set:

```json
"noise_type": "contamination",
"contamination": {
  "dataset": "fashion_mnist",
  "rate": 0.01
}
```

The contamination loader replaces a fixed fraction of MNIST training samples with images from the selected out-of-distribution dataset. The evaluation set remains clean MNIST.

Supported contamination datasets:

- `fashion_mnist`
- `kmnist`

## Evaluation metrics

The MNIST supervisor records reconstruction metrics and Feature-Fréchet-64 at each configured checkpoint epoch.

Feature-Fréchet-64 is a MNIST-domain Fréchet metric:

1. a MNIST classifier extracts 64-dimensional image features;
2. features are collected for clean MNIST test images and generated AE samples;
3. the Fréchet distance between the two Gaussian feature distributions is reported.

This metric is not ImageNet Inception FID. It uses the same Fréchet formula, but replaces the ImageNet Inception-v3 feature extractor with a MNIST classifier feature extractor, which is more appropriate for grayscale handwritten digits.

If the evaluator checkpoint is missing, `mnist_fid.py` trains it automatically before computing Feature-Fréchet-64.

## Checkpoints and resuming

Each MNIST run saves:

- `checkpoint.pt`: resumable checkpoint for the latest epoch;
- `checkpoint_epoch_<k>.pt`: resumable checkpoint every configured checkpoint interval;
- `model.pt`: final model weights;
- `model_epoch_<k>.pt`: model weights at checkpoint epochs;
- `metrics.jsonl`: per-epoch training metrics.

To resume a single run manually:

```bash
cd mnist_AE
python train.py \
  --method sparsrot_ae \
  --data-dir mnist \
  --results-dir results \
  --epochs 80 \
  --resume-from path/to/checkpoint_epoch_40.pt
```

When resuming, `--epochs` is interpreted as the target total epoch count.

## Synthetic RMAE experiment

Run a small RMAE experiment:

```bash
python RMAE.py \
  --out-dir rmse_output \
  --tag demo \
  --n 1000 \
  --reps 5 \
  --cases C1,C2 \
  --dims 5,10 \
  --epsilons 0.01 \
  --lambdas 1.0 \
  --budget-mults 8 \
  --workers 1
```

Plot the RMAE results:

```bash
python plot_RMAE.py \
  --results-dir rmse_output \
  --tag demo
```

## Runtime experiment

Run a small runtime benchmark:

```bash
python runtime.py \
  --out-dir runtime_output \
  --tag demo \
  --ns 800,1600 \
  --epsilons 0.01 \
  --reps 3 \
  --workers 1 \
  --plot
```

Or plot an existing runtime CSV:

```bash
python plot_runtime.py \
  --raw runtime_output/runtime_raw_demo.csv \
  --out-dir runtime_output \
  --tag demo
```

## Common issues

### MNIST data not found

Run:

```bash
cd mnist_AE
python run_experiment.py --prepare
```

### Evaluator checkpoint not found

No manual action is required in the default workflow. The evaluator is trained automatically by `mnist_fid.py` if the checkpoint is missing.

### CPU runs are slow

The default MNIST configuration is intended for the full experiment. For a smoke test, temporarily reduce:

- `training.epochs`
- `training.max_train_batches`
- `evaluation.fid_sample_count`

For stable CPU timing, use one BLAS thread per process.

### Import error for `SparSROT_fast`

Run scripts from the repository root or from `mnist_AE` using the provided supervisor. The MNIST transport code expects the repository root to contain `SparSROT_fast.py`.
