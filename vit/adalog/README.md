# I2LP with AdaLog on DeiT

This directory covers the six mixed-precision ImageNet-1K experiments in Table 2. Each experiment uses one CUDA GPU. Run the commands below from this directory. [Table 1(c)](../repq/README.md) uses its own DeiT implementation and BOPs budgets.

## Setup

The reference environment uses Linux, Python 3.9.25 and the CBC solver supplied with Python-MIP. In a fresh virtual environment, install the PyTorch builds for your GPU first. For CUDA 12.4, use

```bash
python3 -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python3 -m pip install -r requirements.txt
OMP_NUM_THREADS=1 python3 -B -m unittest discover -s tests -v
```

The offline tests cover the quantizers, calibration, target grouping, launcher and six configurations. They use synthetic inputs and require no pretrained weights or ImageNet images.

The presets share [the AdaLog settings](yaml_configs/exp_only_bit_selection_for_I2LP/adalog_global_common.yaml). The search uses LSQ for the uniform quantizers, AdaLog after softmax and GELU, and two MSE initializers. Both weight and activation initialization use `rough`. The per-layer output search uses FPCS. The full-precision teacher supplies the probabilities used to score candidates. There is no training or block reconstruction in these runs.

## Run the experiments

Prepare ImageNet-1K with class subdirectories under `train/` and `val/`. The default root is `data/imagenet`. Set `IMAGENET_ROOT` or pass `--data-root` to override it. The models use pretrained timm weights. For offline runs, populate the timm model cache in advance.

```bash
export IMAGENET_ROOT=/path/to/imagenet
bash scripts/run_i2lp.bash --list
bash scripts/run_i2lp.bash deit-tiny-pair --dry-run
bash scripts/run_i2lp.bash deit-tiny-pair
```

Replace `tiny` with `small` or `base` for DeiT-S or DeiT-B. Use `deit-tiny-avg3` or `deit-tiny-avg4` to run one budget on its own. A paired run executes the 3-bit search first, then reuses its calibrated 2–8-bit candidate banks for the 4-bit search. The second search starts from a uniform 4-bit allocation. Each launch creates a fresh directory under `runs/i2lp/<preset>/`. You can also pass `--output-dir` with a new path outside ImageNet. The candidate banks go in `scale_bias/` and the effective YAML and `console0.log` go in `avg3/` or `avg4/`.

## What the budgets mean

Each of the 12 transformer blocks contributes four decisions, covering the attention QKV and output projections and the two MLP linear layers. Q, K, V and softmax share the QKV choice. The resource limit is the total number of weights in those 48 linear layers times 3 or 4. Each layer costs its weight count times the selected bit width. Biases, the patch projection (W4A8) and the classifier (W4A4) are excluded from that sum. Both endpoints stay fixed.

Table 2 uses **static calibration during bit selection**. With `update_scale=False`, the search reuses the calibrated candidates for each bit width. The presets use seed 1, head-wise attention quantization and `adalog_raw` calibration on one batch of 32 images. The search evaluates candidate losses on 1,024 fixed images. Both use validation preprocessing on the training images. After selection, the trainer rebuilds the model with the selected bits and repeats raw calibration.

Read Top-1 from the last `test after AdaLog global bit selection @ hard mode` after `Finished final mixed-bit AdaLog raw calibration`. The log labels the two evaluation passes `soft` and `hard`. LSQ and AdaLog use the same rounding in both passes.

## Table 2 reference results

The table gives the Top-1 accuracy (%) reported in the paper. See [results and measurement stages](../../RESULTS.md) for the paired GPU rerun of DeiT-T.

| Model | Average 3 bits | Average 4 bits |
|---|---:|---:|
| DeiT-T | 42.09 | 66.22 |
| DeiT-S | 53.62 | 75.89 |
| DeiT-B | 69.07 | 79.64 |

Each launch builds new candidate banks. The presets use `deterministic=False`, so results can vary across runs.
