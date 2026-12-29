# I2LP · NeurIPS 2026

**I2LP: Iterative ILP with Update-Size Control for Reducing Surrogate–Task Mismatch in Bit-Width Selection**

Shinya Gongyo<sup>1</sup>, Ryosuke Ogasawara<sup>1</sup>, Tatsuya Moe<sup>1</sup>, Masafumi Mori<sup>2</sup>, Yusuke Sekikawa<sup>1</sup>, and Mitsuru Ambai<sup>1</sup>

<sup>1</sup> DENSO IT Laboratory · <sup>2</sup> DENSO Corporation

[Project page](https://densoitlab.github.io/I2LP/) · [Paper](https://openreview.net/pdf?id=X9Qr7zejV9) · [Quick start](#quick-start-with-deit-t) · [Results and presets](RESULTS.md) · [Citation](#citation)

I2LP searches for a mixed-precision bit allocation under a compute or memory budget. At each iteration it limits how many layers can change, solves an integer linear program for each update size, and compares the candidates using the network's task loss. The recI2LP variant includes reconstruction in the search.

## Experiment guide

This repository includes 35 ImageNet-1K post-training quantization settings. Each directory has its own launcher, configuration files, dependencies and tests. Run its commands from that directory.

| Paper | Implementation | Settings | Weights |
|---|---|---:|---|
| Tables 1(a) and 1(b) | [CNN with I2LP and recI2LP](cnn/README.md) | 10 | [ResNet-18 TV-like checkpoint or timm weights](cnn/README.md#resnet-18-tv-like-weights), MobileNetV2 from timm |
| Table 1(c) | [DeiT with RepQViT+](vit/repq/README.md) | 15 | Pretrained timm models |
| Table 2 | [DeiT with AdaLog](vit/adalog/README.md) | 6 | Pretrained timm models |
| Table 4 | [DINOv3 linear probes](dinov3/README.md) | 4 | [Pretrained backbone and trained linear classifier](dinov3/README.md#prepare-the-backbone) |

The paper also reports DETR, quantization-aware training and Qwen3-8B experiments. These are outside the scope of the initial code release.

**ResNet-18 weights.** All five Table 1(a) presets use the paper's TV-like checkpoint when available locally. This checkpoint is currently unavailable for public download. Without it, the launchers automatically load `resnet18.tv_in1k` from timm, downloading it if needed. A warning in the terminal and `console0.log` explains that these initial weights differ from the paper's. The selected bit widths and accuracy may change.

For Table 4, use the supplied probe training presets to build the full DINOv3 checkpoints from the linked timm backbones. Obtain [ImageNet-1K](https://www.image-net.org/download.php) separately.

All 35 presets allow up to 10 bit-selection iterations, including the first pass. The search stops early when no candidate improves the selection loss.

## Quick start with DeiT-T

Start at the repository root in a fresh Python 3.9 environment on Linux. This example uses the CUDA 12.4 builds of PyTorch and torchvision. Use a separate Python 3.13 environment for DINOv3.

```bash
cd vit/adalog
python3 -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python3 -m pip install -r requirements.txt
OMP_NUM_THREADS=1 python3 -B -m unittest discover -s tests -v
bash scripts/run_i2lp.bash deit-tiny-pair --dry-run
```

The tests and dry run work offline after installation. The full experiment needs one CUDA GPU, access to the pretrained model and ImageNet-1K. Supply the dataset separately with matching class folders under `train/` and `val/`.

```bash
export IMAGENET_ROOT=/path/to/imagenet
bash scripts/run_i2lp.bash deit-tiny-pair --output-dir runs/deit-tiny-example
```

Choose a new output directory for each run. Read the final `test after AdaLog global bit selection @ hard mode` entry in `avg3/console0.log` and `avg4/console0.log`. Our paired GPU rerun reached 42.094% and 66.224% Top-1, respectively. See [the results table](RESULTS.md) for the measurement stages and the changes made since these runs.

## Reproducing the results

The [results table](RESULTS.md) compares the paper values with GPU reruns from earlier versions of the code for 11 settings in Tables 1, 2 and 4. It also lists the calibration modes, evaluation stages and [two ResNet-18 reruns for Table 6](RESULTS.md#table-6-after-refactoring). GPU operations, checkpoint versions, calibration caches and solver decisions can affect accuracy even with a fixed seed.

All 35 search presets use seed 1 and `deterministic=False`. The DINOv3 linear probe training presets use `deterministic=True`. This option controls cuDNN determinism and benchmarking. It leaves PyTorch's global deterministic-algorithms setting unchanged.

For CPU checks, run `python3 -B -m unittest discover -s tests -v` in each implementation directory with its dependencies installed. The same command at the repository root runs the shared configuration, MSE calibration, loss, checkpoint and timing tests.

### Bit selection time

Read `search_s` from the `Bit selection timing` line in `console0.log`. All four implementations start the timer just before the first search iteration and stop it when the loop exits, including the last check for improvement. They synchronize CUDA at each timing boundary.

`search_s = wall_s - val_test_s`, in seconds. `wall_s` covers the entire loop. `val_test_s` counts only time spent measuring accuracy on the validation and test splits inside that loop. `val_test_calls` counts each evaluation call once, even when it runs both soft and hard modes.

Search time includes calibration-set passes, candidate losses, ILP solving, scale updates and any reconstruction during search. It excludes initial setup and all work after the allocation is fixed. CNN runs with final QDrop report `final_qdrop_s` separately, excluding the surrounding accuracy checks.

## Citation

[Download BibTeX](docs/citation.bib)

```bibtex
@inproceedings{gongyo2026i2lp,
  title = {{I2LP}: Iterative {ILP} with Update-Size Control for Reducing Surrogate--Task Mismatch in Bit-Width Selection},
  author = {Gongyo, Shinya and Ogasawara, Ryosuke and Moe, Tatsuya and Mori, Masafumi and Sekikawa, Yusuke and Ambai, Mitsuru},
  booktitle = {Advances in Neural Information Processing Systems},
  year = {2026}
}
```

## License

The [project license](LICENSE) permits non-commercial use subject to its conditions. See [third-party notices](THIRD_PARTY_NOTICES.md) for code adapted from other projects. Datasets and pretrained models have their own terms.
