# I2LP and recI2LP for CNNs

See [ResNet-18, Table 1(a)](../RESULTS.md#table-1a--resnet-18) and [MobileNetV2, Table 1(b)](../RESULTS.md#table-1b--mobilenetv2) for presets and results.

## Setup

Run from `cnn/` with Python 3.9 and one CUDA GPU. The example uses CUDA 12.4. Point `IMAGENET_ROOT` to ImageNet-1K with class folders under `train/` and `val/`.

```bash
python3 -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python3 -m pip install -r requirements.txt
export IMAGENET_ROOT=/path/to/imagenet
```

## ResNet-18 TV-like weights

The paper's checkpoint is currently unavailable for public download. If you have a copy, pass `--checkpoint PATH`, set `RESNET18_CHECKPOINT`, or place it at `model_zoo/res18_tv_like/resnet18_tv_like.safetensors`. The launcher checks these in order.

Without a local checkpoint, both launchers load `resnet18.tv_in1k` from timm and warn that the initial weights differ from the paper's. Bit widths and accuracy may change. MobileNetV2 uses `mobilenetv2_100.ra_in1k` from timm.

## Run

Choose one example. Use `--list` to see each launcher's presets or append `--dry-run` to preview a command.

```bash
bash scripts/run_i2lp.bash mobilenetv2-bops4
bash scripts/run_i2lp.bash resnet18-bops4
bash scripts/run_reci2lp.bash resnet18-bops4
```

Read the last matching Top-1 entry in `console0.log` under the printed output directory.

- **I2LP** — `test after scale init @ hard mode`
- **recI2LP** — `test after PTQ @ hard mode` after final QDrop
