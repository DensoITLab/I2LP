# I2LP with AdaLog on DeiT

[Table 2](../../RESULTS.md#table-2--deit-with-adalog) covers DeiT-T, DeiT-S and DeiT-B at an average of 3 or 4 bits per weight.

## Setup

Run from `vit/adalog/` with Python 3.9 and one CUDA GPU. The example uses CUDA 12.4 and pretrained timm weights. ImageNet-1K needs class folders under `train/` and `val/`.

```bash
python3 -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python3 -m pip install -r requirements.txt
export IMAGENET_ROOT=/path/to/imagenet
```

## Run

```bash
bash scripts/run_i2lp.bash --list
bash scripts/run_i2lp.bash deit-tiny-pair
```

The paired run starts with 3 bits and reuses the calibrated candidates for 4 bits. For one budget, use `deit-tiny-avg3` or `deit-tiny-avg4`. Append `--dry-run` to preview a command.

In the output directory, read Top-1 from the last `test after AdaLog global bit selection @ hard mode` in `avg3/console0.log` or `avg4/console0.log`.
