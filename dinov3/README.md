# DINOv3 linear probes on ImageNet-1K

The [Table 4](../RESULTS.md#table-4--dinov3-linear-probes) examples below use Small. Replace `small` with `base`, `large` or `huge-plus` for the other sizes.

## Setup

Run from `dinov3/` with Python 3.11 or later and one CUDA GPU. Use CUDA builds of PyTorch and torchvision. ImageNet-1K needs class folders under `train/` and `val/`.

```bash
python3 -m pip install -r requirements.txt
export IMAGENET_ROOT=/path/to/imagenet
```

## Prepare the backbone

The probe preset loads the pretrained backbone from timm ([Small](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m/blob/main/model.safetensors), [Base](https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m/blob/main/model.safetensors), [Large](https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m/blob/main/model.safetensors), [Huge+](https://huggingface.co/timm/vit_huge_plus_patch16_dinov3.lvd1689m/blob/main/model.safetensors)). See the [DINOv3 license](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md).

Trained classifiers are not included. If you have a full checkpoint with both the backbone and classifier, skip to [evaluation](#run-u6-and-i2lp).

## Train the linear probe

Train a 1,000-class classifier on the frozen backbone for ten epochs. Choose a new output directory. The run saves 12 full checkpoints, requiring about 41 GB for Huge+.

```bash
bash scripts/run_i2lp.bash dinov3-small-probe --output-dir runs/small-probe
```

## Run U6 and I2LP

Use the same checkpoint for uniform 6-bit quantization (U6) and I2LP. The probe selects the best epoch on the same ImageNet validation set used for evaluation.

```bash
CKPT=runs/small-probe/linear_probe_best.pth
bash scripts/run_i2lp.bash dinov3-small-u6 --checkpoint "$CKPT"
bash scripts/run_i2lp.bash dinov3-small-i2lp --checkpoint "$CKPT"
```

Append `--dry-run` to preview a command. Read Top-1 in each run's `console0.log` under `runs/`.

- **U6** — `test after initialization @ hard mode`
- **I2LP** — `Selected allocation: test_top1`

Table 4 reports backbone costs at 224×224 and evaluates accuracy at 256×256.
