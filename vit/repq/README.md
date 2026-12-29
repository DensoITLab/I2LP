# I2LP with RepQViT+ on DeiT

This directory covers the 15 mixed-precision results in Table 1(c) on ImageNet-1K. Each run uses one CUDA GPU and one distributed process. Run the commands below from this directory. The CNN experiments have a separate entry point in [cnn](../../cnn/README.md).

## Setup

The reference environment uses Linux, Python 3.9.25, PyTorch 2.6.0, torchvision 0.21.0, timm 1.0.14 and the CBC solver supplied with Python-MIP. In a fresh virtual environment, install the PyTorch builds for your GPU first. For CUDA 12.4, use

```bash
python3 -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python3 -m pip install -r requirements.txt
python3 -B -m unittest discover -s tests -v
```

The CPU tests load all 15 configurations, check the integer BOPs limits and switch all 38 quantization targets on a randomly initialized DeiT-T model between uniform and mixed precision. A small linear model exercises calibration, the ILP solver and final evaluation. The tests require no network, pretrained checkpoint or ImageNet images.

## Run one experiment

Provide ImageNet-1K in class subdirectories under both `train/` and `val/`. The default root is `data/imagenet`. Set `IMAGENET_ROOT` or pass `--data-root` to override it. The model uses pretrained timm weights. For offline runs, populate the timm model cache in advance.

```bash
export IMAGENET_ROOT=/path/to/imagenet
bash scripts/run_i2lp.bash --list
bash scripts/run_i2lp.bash deit-tiny-bops6 --dry-run
bash scripts/run_i2lp.bash deit-tiny-bops6
```

Replace `tiny` with `small` or `base` to select DeiT-S or DeiT-B. The timm names follow the pattern `deit_tiny_patch16_224.fb_in1k`. Each row below gives the suffix to append to `deit-tiny-`, `deit-small-` or `deit-base-`.

| Suffix | Reference bits | First and last layer budget |
|---|---:|---:|
| `bops6-fl8` | 6 | 8 |
| `bops6` | 6 | 6 |
| `bops4-fl8` | 4 | 8 |
| `bops4` | 4 | 4 |
| `bops3-fl8` | 3 | 8 |

These bit widths define the BOPs budget. The search starts at 8 bits and can choose 2 through 8 bits for all 38 targets, including both endpoints. Each of the 12 transformer blocks contributes one attention module and two MLP linear layers. The patch projection and classifier contribute the other two targets. The attention cost includes both projections and both attention matrix products.

The launcher combines the ImageNet and model YAML files with the shared settings in [src/configs](src/configs) and the budget selected in [scripts/launch.py](scripts/launch.py). Use `--dry-run` to inspect the exact command for a preset.

The launcher creates a fresh directory under `runs/i2lp/<preset>/`. You can pass `--output-dir` with a new path outside ImageNet. The directory contains the effective YAML, `console0.log` and the calibration cache in `scale_bias/`.

Add `--eval-during-search` to log ImageNet accuracy for candidates and accepted updates. For the reported Top-1 accuracy use the **last** `test after bit selection @ hard mode` after `selected_combination`. The corresponding BOPs are logged as `selected_resource`. Divide by 1,000,000,000 to obtain GBOPs.

## Table 1(c) reference results

The table gives the Top-1 accuracy (%) reported in the paper. See [results and measurement stages](../../RESULTS.md) for the GPU rerun of DeiT-T `bops4-fl8` at 21.312174336 GBOPs.

| Suffix | DeiT-T | DeiT-S | DeiT-B |
|---|---:|---:|---:|
| `bops6-fl8` | 71.32 | 79.05 | 81.26 |
| `bops6` | 71.26 | 79.07 | 81.37 |
| `bops4-fl8` | 62.69 | 73.29 | 76.79 |
| `bops4` | 59.63 | 72.70 | 75.43 |
| `bops3-fl8` | 21.48 | 37.90 | 50.94 |

## Reproducibility

All Table 1(c) presets use dynamic-rough calibration. They use rough MSE search for weights and activations and update scales during bit selection. Each run uses seed 1 and 1,024 calibration images in 32 batches of 32. The presets retain the RepQ reparameterization and the positive nonuniform LSQ softmax quantizer. GPU operations can be nondeterministic.

Each run builds its own calibration cache for bits 2 through 8. Allow extra time for this step.

Keep the calibration size at 1,024 for the reference experiments. If uniform MSE initialization has no usable candidate, it uses the full observed range for affected channels. A constant channel uses the absolute value of its constant as the scale, or 1 for an all-zero channel.

For custom budgets, `best_epoch=-1` means the search kept the initial allocation. The log reports its actual cost in `selected_resource`. The initial 8-bit allocation exceeds the budget in every published preset.
