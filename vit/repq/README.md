# I2LP with RepQViT+ on DeiT

[Table 1(c)](../../RESULTS.md#table-1c--deit-with-repqvit) covers DeiT-T, DeiT-S and DeiT-B. Presets ending in `-fl8` use 8 bits for the first and last layers when computing the BOPs budget. Both layers remain searchable.

## Setup

Run from `vit/repq/` with Python 3.9 and one CUDA GPU. The example uses CUDA 12.4 and pretrained timm weights. ImageNet-1K needs class folders under `train/` and `val/`.

```bash
python3 -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python3 -m pip install -r requirements.txt
export IMAGENET_ROOT=/path/to/imagenet
```

## Run

```bash
bash scripts/run_i2lp.bash --list
bash scripts/run_i2lp.bash deit-tiny-bops6
```

Append `--dry-run` to preview a command. Each run builds a fresh calibration cache.

In the run's `console0.log`, read Top-1 from the last `test after bit selection @ hard mode` after `selected_combination`. Divide `selected_resource` by 10⁹ for G BOPs.
