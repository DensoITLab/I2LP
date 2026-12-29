# DINOv3 linear probes on ImageNet-1K

Small, Base, Large and Huge+ share one [entry point](main.py) and [implementation](src/). The [launcher](scripts/launch.py) selects the [configuration files](yaml_configs/) for one model and one experiment on a single CUDA GPU.

Each model supports linear probe training, uniform 6-bit quantization (U6) and I2LP search. The quantization presets use LSQ with uniform MSE initialization. They quantize the patch projection, linear layers and Eva attention and leave the classification head in floating point.

## Setup

Run these commands from `dinov3/`. The [pinned dependencies](requirements.txt) require at least Python 3.11. We tested them in a separate environment on Linux with Python 3.13.2. Install the matching CUDA builds of PyTorch and torchvision for GPU runs.

```bash
python3 -m pip install -r requirements.txt
OMP_NUM_THREADS=1 python3 -B -m unittest discover -s tests -v
bash scripts/run_i2lp.bash --list
```

The offline tests check all 12 launch configurations. For each model size, they train and reload a probe on two synthetic images, then exercise U6 and I2LP on a one-block backbone. This CPU check uses random weights and a short search. ImageNet accuracy requires the full models and dataset.

Prepare [ImageNet-1K](https://www.image-net.org/download.php) with class folders under `train/` and `val/`. The repository includes [training presets](#train-the-linear-probe) for all four models. Trained classifier weights are not included.

## Prepare the backbone

If you already have a matching full checkpoint, skip to [Run U6 and I2LP](#run-u6-and-i2lp). Otherwise, review the [DINOv3 license](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) and select the timm backbone below. Only the `probe` preset fetches the pretrained backbone. Each link shows the source file and its SHA-256.

| Preset size | Hugging Face repository | Approx. disk space for 12 probe checkpoints |
|---|---|---:|
| `small` | [timm/vit_small_patch16_dinov3.lvd1689m](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m/blob/main/model.safetensors) | 1.1 GB |
| `base` | [timm/vit_base_patch16_dinov3.lvd1689m](https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m/blob/main/model.safetensors) | 4.3 GB |
| `large` | [timm/vit_large_patch16_dinov3.lvd1689m](https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m/blob/main/model.safetensors) | 14.7 GB |
| `huge-plus` | [timm/vit_huge_plus_patch16_dinov3.lvd1689m](https://huggingface.co/timm/vit_huge_plus_patch16_dinov3.lvd1689m/blob/main/model.safetensors) | 40.6 GB |

To prepare for offline training, set [`HF_HUB_CACHE`](https://huggingface.co/docs/huggingface_hub/en/package_reference/environment_variables) to a shared cache directory on both machines. Use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli) on a connected machine to populate it. For example, run the following for Small. For other sizes, substitute the repository ID from the table.

```bash
BACKBONE=$(hf download timm/vit_small_patch16_dinov3.lvd1689m model.safetensors)
sha256sum "$BACKBONE"
```

Compare the digest with the one for your backbone below. These are the SHA-256 values of the original `model.safetensors` files used for the Table 4 backbones.

```text
Small  2a1ec16ae28ffa07bc0ead0241ee7df9fc26451fe6f9f839b7b3afa0a906b040
Base   1f9ed8a2378d65e24bb710ba522ac9fa7be4e036d7aefb4384ce022833926332
Large  45172f209c9583c40538afc26b60a07033e6fcc2e8c30228338e6b2e932e7941
Huge+  0d54131c846c91a78ec7641482f32e45b27cb4895f83653c038f305f18c7e61c
```

For offline use, run `export HF_HUB_OFFLINE=1` on the training machine after caching the file. The Hub file contains the backbone alone. Passing it to `--checkpoint` would leave the classifier missing.

## Train the linear probe

The probe preset freezes the backbone and trains a 1,000-class linear classifier for ten epochs. Its input concatenates the class token and the mean of the patch tokens. Omit `--checkpoint` for this step.

```bash
export IMAGENET_ROOT=/path/to/imagenet
bash scripts/run_i2lp.bash dinov3-small-probe --output-dir runs/small-probe
```

The run writes ten per-epoch checkpoints, `linear_probe_last.pth`, `linear_probe_best.pth` and `linear_probe_summary.json`. Each checkpoint contains the full backbone and classifier. The best checkpoint comes from the epoch with the highest Top-1 accuracy on ImageNet-1K validation data (`val/`, labeled `test` in the logs). Table 4 evaluates U6 and I2LP on that same validation set. A new probe run may select a different epoch.

## Run U6 and I2LP

Use the same `linear_probe_best.pth` for both evaluations. You can also supply a trusted full PyTorch state dictionary (optionally under `state_dict`) or a full `.safetensors` file. The loader checks keys and shapes for both the backbone and the classifier. Neither evaluation needs a Hub download.

```bash
export IMAGENET_ROOT=/path/to/imagenet
CKPT=runs/small-probe/linear_probe_best.pth
bash scripts/run_i2lp.bash dinov3-small-u6 --checkpoint "$CKPT" --output-dir runs/small-u6
bash scripts/run_i2lp.bash dinov3-small-i2lp --checkpoint "$CKPT" --output-dir runs/small-i2lp
```

Replace `small` with `base`, `large` or `huge-plus` for the other models. Use a new output directory each time or omit `--output-dir` for a timestamped path. Pass `--dry-run` to inspect the command without launching it. Each search creates its own calibration cache.

| Model | U6 batch | I2LP batch | Test batch | Initializer objective | Search targets |
|---|---:|---:|---:|---|---:|
| Small | 256 | 256 | 128 | joint_output_mse | 37 |
| Base | 128 | 64 | 512 | input_mse | 37 |
| Large | 32 | 32 | 128 | input_mse | 73 |
| Huge+ | 256 | 256 | 256 | input_mse | 129 |

Both evaluations use seed 1, 1,024 calibration images, rough initialization and a floating-point classifier. U6 uses uniform 6-bit quantization. I2LP uses dynamic-rough calibration under a 6-bit BOPs budget. It starts at 8 bits and considers 2, 4, 6 and 8 bits. Table 4 reports U6 and I2LP backbone costs at **224×224**. Classification uses **256×256** inputs. The solver accounts for the fixed head separately. Attention costs change with sequence length, so a budget at 224×224 need not hold at 256×256.

During I2LP search, Small and Large use all cached calibration batches for each candidate bit width. Base and Huge+ cap this step at 32 and 16 batches, respectively. Each pass ends when the loader runs out of data. For example, Huge+ processes four batches of 256 images.

## Read the results

Each run saves its effective configuration and `console0.log` in the output directory. Small and Large run two evaluation passes labeled `soft` and `hard`. Both use the same LSQ rounding. Base and Huge+ run only the `hard` pass.

For U6, read `test after initialization @ hard mode`. For I2LP, read `Selected allocation: test_top1` for the hard-mode accuracy before scales are reapplied or reinitialized. By default, the trainer measures this score just after the search timer stops. The final `selected_resource` reports the cost of the retained assignment in BOPs. Divide by 10¹² to get T BOPs.

Use validation accuracy over all 50,000 images. The `train_noaug` accuracy covers the calibration subset. With `--eval-during-search`, I2LP evaluates accepted updates and reuses the last accepted score. Small, Base and Large also evaluate individual candidates. If no update is accepted, the trainer evaluates the initial allocation after the loop.

## Table 4 reference results

The table gives the backbone costs and ImageNet-1K Top-1 accuracies reported in the paper. See [results and measurement stages](../RESULTS.md) for the I2LP GPU reruns on Base and Huge+.

| Model | U6 (T BOPs) | I2LP (T BOPs) | U6 Top-1 (%) | I2LP Top-1 (%) |
|---|---:|---:|---:|---:|
| Small | 0.1691 | 0.1688 | 63.24 | 69.41 |
| Base | 0.6456 | 0.6443 | 64.56 | 77.15 |
| Large | 2.2622 | 2.2574 | 78.01 | 84.08 |
| Huge+ | 6.1961 | 6.1909 | 81.98 | 86.20 |
