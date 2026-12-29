# I2LP and recI2LP for CNNs

This directory covers the ten I2LP and recI2LP experiments in Table 1(a) and 1(b) on ImageNet-1K. Each launcher uses a single CUDA GPU with one distributed process. Run the commands below from this directory.

The supported models are ResNet-18 and MobileNetV2. I2LP uses LSQ for both weights and activations. recI2LP uses AdaRound for weights and LSQ for activations. Both use the uniform MSE initializer. Use the supplied presets when migrating from earlier experiment configurations. Settings for other models and quantizers have been removed.

## Setup

The reference environment uses Linux, Python 3.9.25, PyTorch 2.6.0 with CUDA 12.4, torchvision 0.21.0, and the CBC solver supplied with Python-MIP. In a fresh virtual environment, install the PyTorch builds appropriate for your GPU first. For the CUDA 12.4 builds, use

```bash
python3 -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python3 -m pip install -r requirements.txt
python3 -B -m unittest discover -s tests -v
```

The CPU tests build both models with random weights, check all ten presets and verify the quantizers and initializers on all 21 ResNet-18 and 53 MobileNetV2 layers. They require no dataset, pretrained weights or GPU.

## Inputs

- Supply ImageNet-1K with one directory per class under both `train/` and `val/`. The default root is `data/imagenet`.
- MobileNetV2 uses pretrained `mobilenetv2_100.ra_in1k` weights from timm. The first run may download them. For offline runs, populate the model cache first.
- ResNet-18 uses the paper's TV-like checkpoint when available locally. Otherwise, timm automatically loads its pretrained `resnet18.tv_in1k` weights.

### ResNet-18 TV-like weights

We trained the ResNet-18 model for Table 1(a) from scratch on ImageNet-1K. The reference checkpoint is currently unavailable for public download. Both launchers use the following order for all five ResNet-18 presets.

1. Use `--checkpoint` if supplied. Otherwise, use `RESNET18_CHECKPOINT` if set. An invalid explicit path stops the run.
2. If neither is set, look for `model_zoo/res18_tv_like/resnet18_tv_like.safetensors` under `cnn/`. A local checkpoint skips the timm download.
3. If the default file is absent, load pretrained `resnet18.tv_in1k` weights from the timm cache or download them automatically. **These initial weights differ from the paper's.** The launcher logs a warning in the terminal and `console0.log`. The selected bit widths and accuracy may change.

If you have a copy of the reference `resnet18_tv_like.safetensors`, verify its SHA-256 before running. The file contains 122 model tensors and is 46,807,448 bytes.

```bash
export RESNET18_CHECKPOINT=/path/to/resnet18_tv_like.safetensors
echo "6a0d2172de4cb58b0fec7986d1ff3539e6e237d3ee88412197775c38b7a4f024  $RESNET18_CHECKPOINT" | sha256sum -c -
```

The digest applies only to the reference safetensors file. To use your own weights, pass a compatible full state dictionary in a `.safetensors` file or a trusted PyTorch checkpoint, optionally nested under `state_dict`. The loader checks keys and shapes. Custom weights can give different results from Table 1(a).

## Run an experiment

```bash
export IMAGENET_ROOT=/path/to/imagenet
bash scripts/run_i2lp.bash --list
bash scripts/run_reci2lp.bash --list
bash scripts/run_i2lp.bash mobilenetv2-bops4 --dry-run
bash scripts/run_i2lp.bash mobilenetv2-bops4
```

The same ResNet-18 commands work with either weight source. In the dry run, `model.init_from` shows the local path or `None` with `model.pre_trained True` for timm.

```bash
bash scripts/run_i2lp.bash resnet18-bops6 --dry-run
bash scripts/run_i2lp.bash resnet18-bops6
bash scripts/run_reci2lp.bash resnet18-bops4
```

Choose a method and preset from the table below. The launcher prints the full command with `--dry-run` and skips input checks and execution. By default, each experiment creates `runs/<method>/<preset>/<timestamp>/`. To choose another location, pass `--output-dir` with a **new directory** outside ImageNet. Each run writes the effective YAML, `console0.log`, and a fresh calibration cache under `scale_bias/`.

## Table 1 reference results

Use the last matching hard-mode test in `console0.log` for the selected method.

- **I2LP** uses `scripts/run_i2lp.bash`. Read `test after scale init @ hard mode` after bit selection.
- **recI2LP** uses `scripts/run_reci2lp.bash`. Read `test after PTQ @ hard mode` after final reconstruction.

| Table | Method | Preset | Budget | Paper Top-1 (%) |
|---|---|---|---:|---:|
| 1(a) | I2LP | `resnet18-bops6` | 6-bit equivalent | 71.75 |
| 1(a) | I2LP | `resnet18-bops4` | 4-bit equivalent | 55.50 |
| 1(a) | recI2LP | `resnet18-bops4` | 4-bit equivalent | 70.21 |
| 1(a) | recI2LP | `resnet18-mp4` | 5.5 MiB | 70.84 |
| 1(a) | recI2LP | `resnet18-mp8` | 4.0 MiB | 70.98 |
| 1(b) | I2LP | `mobilenetv2-bops4` | 4-bit equivalent | 53.53 |
| 1(b) | recI2LP | `mobilenetv2-bops4` | 4-bit equivalent | 68.41 |
| 1(b) | recI2LP | `mobilenetv2-bops4-fl8` | 4-bit, endpoints 8 | 69.61 |
| 1(b) | recI2LP | `mobilenetv2-mp8-1.5` | 1.5 MiB | 71.99 |
| 1(b) | recI2LP | `mobilenetv2-mp8-1.3` | 1.3 MiB | 71.02 |

For `bops` presets, the indicated precision defines the reference BOPs budget. The search can select 2 to 8 bits per layer. In `fl8`, the budget uses 8 bits for the first and last layers. These layers remain searchable.

For model-size presets, the search varies only weight precision, including the first and last layers. The `resnet18-mp4` preset uses 8-bit activations in the first and last layers and 4-bit activations elsewhere. All `mp8` presets use 8-bit activations throughout.

## ImageNet reruns

We reran six of the ten settings on GPU, each with a fresh calibration cache. See [results and measurement stages](../RESULTS.md) for the scores and the earlier dynamic-fine run of ResNet-18 I2LP at the 4-bit budget.

## Reproducibility notes

All presets use seed 1 and 1,024 calibration examples in 32 batches of 32. The search updates scales at each candidate allocation and runs for up to 10 iterations. ResNet-18 I2LP uses dynamic-rough calibration at both the 4-bit and 6-bit BOPs budgets. The other eight presets use dynamic-fine calibration. These modes apply to both weights and activations. GPU operations can be nondeterministic.

The following settings vary by preset.

- The search always computes candidate losses on calibration data. Add `--eval-during-search` to log intermediate ImageNet accuracy. ResNet-18 I2LP 4-bit then validates only accepted allocations. Other presets also validate individual candidates, and recI2LP checks accuracy before reconstruction.
- ResNet-18 I2LP 4-bit sets `model.init_num` to 50 to match the reference configuration. One pass through the calibration set limits initialization to 32 batches.
- This preset requests `joint_output_mse`. In this implementation the final linear layer falls back to input MSE and initializes its activation scale once per calibration batch. See [Table 1(a)](../RESULTS.md#table-1a--resnet-18) for the difference from the archived implementation.
- All seven recI2LP presets use 1,000 QDrop steps per block during search and 20,000 for final reconstruction. In the first iteration, the search estimates individual layer loss changes without reconstruction. It evaluates each complete candidate allocation after reconstruction in every iteration, including the first.
- MobileNet-V2 has separate limits of 12,582,912 bits and 10,905,192 bits for the two memory presets.
