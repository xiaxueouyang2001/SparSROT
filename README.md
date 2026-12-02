# SparSROT

Code for **SparSROT**, a sparse Sinkhorn method for semi-relaxed optimal transport. This repository contains the core implementation and the experiments used in our paper.

| Path | Contents |
| --- | --- |
| `SparSROT.py`, `SparSROT_fast.py` | Core OT and SparSROT solvers |
| `RMAE.py`, `runtime.py` | Synthetic approximation and runtime experiments |
| `plot_RMAE.py`, `plot_runtime.py` | Experiment plots |
| `mnist_AE/` | MNIST auto-encoder experiment |
| `multi_label_classification/` | VOC2007 and COCO2014 classification experiments |

## Setup

Python 3.9+ is required. Install the dependencies from the repository root:

```bash
pip install -r requirements.txt
```

Datasets, model checkpoints, and experiment outputs are not included.

## Run

**Synthetic experiments**

```bash
python RMAE.py --help
python runtime.py --help
```

**MNIST auto-encoder**

```bash
cd mnist_AE
python run_experiment.py --prepare
python run_experiment.py --device cpu
```

The default settings are in `mnist_AE/default_experiment_config.json`. Use `--device cuda` with a compatible PyTorch installation.

**Multi-label classification**

Set the local dataset and checkpoint paths in `multi_label_classification/default_experiment_config.json`, then run from the repository root:

```bash
python multi_label_classification/run_experiment.py --experiment prepare
python multi_label_classification/run_experiment.py --experiment classification
python multi_label_classification/run_experiment.py --experiment category_pool
```

The included `multi_label_classification/tagclip/` components retain their own [MIT license](multi_label_classification/tagclip/LICENSE).
