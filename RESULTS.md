# ImageNet-1K validation results

All scores are Top-1 accuracy in percent. Tables 1, 2 and 4 cover 35 I2LP and recI2LP presets. [Table 6](#table-6-after-refactoring) reports two additional ResNet-18 runs after refactoring.

- **Paper** gives the published accuracy and cost.
- **GPU rerun** gives one measurement per tested preset from an earlier version of the code. The rerun cost belongs to the allocation that produced that score. A dash (—) means no rerun is reported here.

The 11 reruns in Tables 1, 2 and 4 used the same calibration mode as the corresponding paper result. Eight were within 0.5 percentage points of the paper, including two that matched at the displayed precision. These comparisons use the published two-decimal scores. The solver, GPU operations, checkpoints and calibration cache can affect the selected bit widths and accuracy.

The ResNet-18 I2LP 4-bit BOPs rerun used the updated distillation loss, checkpoint validation and cost reporting. The other ten runs predate those changes. The ResNet-18 6-bit rerun stopped after three iterations under the earlier five-iteration limit. The two DINOv3 reruns predate the unified DINOv3 implementation. All GPU measurements on this page predate the fix for constant channels in uniform MSE initialization.

## Commands and measurement stages for Tables 1, 2 and 4

Set `IMAGENET_ROOT` and follow the setup instructions in each linked directory. Use `bash scripts/run_i2lp.bash PRESET` for I2LP or `bash scripts/run_reci2lp.bash PRESET` for recI2LP. Replace `PRESET` with the name in the table. Read the indicated validation measurement from `console0.log`.

All 35 search presets use seed 1 and `deterministic=False`. DINOv3 probe training uses `deterministic=True`.

| Table | Calibration during bit selection | Hard-mode validation score |
|---|---|---|
| 1(a), ResNet-18 | Dynamic-rough for I2LP at both BOPs budgets, dynamic-fine for recI2LP | I2LP after final scale initialization, recI2LP after final reconstruction |
| 1(b), MobileNetV2 | Dynamic-fine | I2LP after final scale initialization, recI2LP after final reconstruction |
| 1(c), RepQViT+ | Dynamic-rough | After applying the selected bits |
| 2, AdaLog | Static | After final mixed-bit AdaLog calibration |
| 4, DINOv3 | Dynamic-rough | `Selected allocation: test_top1` before reapplying scales |

For Tables 1(a) and 1(b), MiB denotes model size and G BOPs denotes billions of bit operations. The tables give the actual costs of the selected allocations. The preset names describe the budgets.

## Table 1(a) — ResNet-18

Run from [`cnn/`](cnn/README.md). The paper and the reruns below used the [TV-like checkpoint](cnn/README.md#resnet-18-tv-like-weights). If it is absent, the launchers use timm's `resnet18.tv_in1k` weights. This changes the starting point and may affect the selected bit widths and accuracy.

| Method | Preset | Paper Top-1 | GPU rerun Top-1 | Paper cost | Rerun cost |
|---|---|---:|---:|---:|---:|
| recI2LP | `resnet18-mp4` | 70.84 | 70.672 | 5.45 MiB | 5.483437 MiB |
| recI2LP | `resnet18-mp8` | 70.98 | — | 3.999 MiB | — |
| I2LP | `resnet18-bops6` | 71.75 | 71.668 | 65.30 G BOPs | 64.964526 G BOPs |
| I2LP | `resnet18-bops4` | 55.50 | 55.508 | 29.01 G BOPs | 29.005943 G BOPs |
| recI2LP | `resnet18-bops4` | 70.21 | 70.252 | 28.79 G BOPs | 28.789637 G BOPs |

The 4-bit I2LP rerun stopped at iteration 7. The reference run reached 55.496% at 29.013623 G BOPs. Only the final linear layer differed in the selected allocation, with 7 bits in the rerun and 8 in the reference.

The 4-bit I2LP reference run and rerun both specified `joint_output_mse`. In a CPU check of the final linear layer with these settings, neither implementation evaluated joint output MSE. The archived code called the input-MSE initializer for activations twice per calibration batch, and the current code called it once.

An earlier dynamic-fine run reached 55.876% and is excluded from the summary above.

## Table 1(b) — MobileNetV2

Run from [`cnn/`](cnn/README.md).

| Method | Preset | Paper Top-1 | GPU rerun Top-1 | Paper cost | Rerun cost |
|---|---|---:|---:|---:|---:|
| recI2LP | `mobilenetv2-mp8-1.5` | 71.99 | — | 1.4998 MiB | — |
| recI2LP | `mobilenetv2-mp8-1.3` | 71.02 | — | 1.29997 MiB | — |
| recI2LP | `mobilenetv2-bops4-fl8` | 69.61 | — | 5.37 G BOPs | — |
| recI2LP | `mobilenetv2-bops4` | 68.41 | 68.400 | 4.806 G BOPs | 4.811466 G BOPs |
| I2LP | `mobilenetv2-bops4` | 53.53 | 52.646 | 4.811 G BOPs | 4.811212 G BOPs |

## Table 1(c) — DeiT with RepQViT+

Run from [`vit/repq/`](vit/repq/README.md).

| Method | Preset | Paper Top-1 | GPU rerun Top-1 | Paper (G BOPs) | Rerun (G BOPs) |
|---|---|---:|---:|---:|---:|
| I2LP | `deit-tiny-bops6-fl8` | 71.32 | — | 45.93 | — |
| I2LP | `deit-small-bops6-fl8` | 79.05 | — | 167.16 | — |
| I2LP | `deit-base-bops6-fl8` | 81.26 | — | 634.3 | — |
| I2LP | `deit-tiny-bops6` | 71.26 | — | 45.06 | — |
| I2LP | `deit-small-bops6` | 79.07 | — | 165.25 | — |
| I2LP | `deit-base-bops6` | 81.37 | — | 632.25 | — |
| I2LP | `deit-tiny-bops4-fl8` | 62.69 | 62.372 | 21.31 | 21.312174 |
| I2LP | `deit-small-bops4-fl8` | 73.29 | — | 76.34 | — |
| I2LP | `deit-base-bops4-fl8` | 76.79 | — | 286.5 | — |
| I2LP | `deit-tiny-bops4` | 59.63 | — | 20.02 | — |
| I2LP | `deit-small-bops4` | 72.70 | — | 73.37 | — |
| I2LP | `deit-base-bops4` | 75.43 | — | 280.8 | — |
| I2LP | `deit-tiny-bops3-fl8` | 21.48 | — | 12.87 | — |
| I2LP | `deit-small-bops3-fl8` | 37.90 | — | 44.56 | — |
| I2LP | `deit-base-bops3-fl8` | 50.94 | — | 164.43 | — |

## Table 2 — DeiT with AdaLog

Run from [`vit/adalog/`](vit/adalog/README.md). The two DeiT-T reruns used `deit-tiny-pair`, which reuses the calibrated candidates from the 3-bit run for the 4-bit run. Across the 48 searchable layers, the selected weights used 15,925,248 bits at an average of 3 bits per weight and 21,233,664 bits at an average of 4.

| Method | Preset | Paper Top-1 | GPU rerun Top-1 |
|---|---|---:|---:|
| I2LP | `deit-tiny-avg4` | 66.22 | 66.224 |
| I2LP | `deit-small-avg4` | 75.89 | — |
| I2LP | `deit-base-avg4` | 79.64 | — |
| I2LP | `deit-tiny-avg3` | 42.09 | 42.094 |
| I2LP | `deit-small-avg3` | 53.62 | — |
| I2LP | `deit-base-avg3` | 69.07 | — |

## Table 4 — DINOv3 linear probes

Run from [`dinov3/`](dinov3/README.md).

| Method | Preset | Paper Top-1 | GPU rerun Top-1 | Paper (T BOPs) | Rerun (T BOPs) |
|---|---|---:|---:|---:|---:|
| I2LP | `dinov3-small-i2lp` | 69.41 | — | 0.1688 | — |
| I2LP | `dinov3-base-i2lp` | 77.15 | 78.670 | 0.6443 | 0.645079 |
| I2LP | `dinov3-large-i2lp` | 84.08 | — | 2.2574 | — |
| I2LP | `dinov3-huge-plus-i2lp` | 86.20 | 86.902 | 6.1909 | 6.180710 |

Table 4 uses a 224×224 reference resolution for both U6 and I2LP backbone costs and 256×256 inputs for validation. In the earlier Base and Huge+ rerun logs, the final `selected_resource` field contained the budget. The rerun costs above come from `best_resource` at the last accepted update and agree with the costs recomputed from the selected bits.

## Table 6 after refactoring

We reran each ResNet-18 search once with seed 1, dynamic-fine calibration and a 4-bit equivalent budget of 29.025174 G BOPs. I2LP used no reconstruction during search. recI2LP-200 used 200 QDrop steps per block during search. Both runs used 20,000 steps per block for final reconstruction. The 200-step entry in Table 6(b) uses the same post-reconstruction result as recI2LP-200 in Table 6(a).

| Search method | Paper after MSE init | Paper after QDrop | Rerun after MSE init | Rerun after QDrop | Rerun G BOPs |
|---|---:|---:|---:|---:|---:|
| I2LP | 55.30 | 69.97 | 56.062 | 69.650 | 29.020848 |
| recI2LP-200 | 51.26 | 70.10 | 51.546 | 70.126 | 28.879553 |

For each run, follow the [CNN setup](cnn/README.md) and run `bash scripts/run_reci2lp.bash resnet18-bops4 --dry-run` from `cnn/`. Use a fresh output directory for each run. Append the corresponding options below to the **printed command** and execute it.

- **I2LP** uses `bitselection.recloss_opt False bitselection.niter_in_recloss_opt 200`. Disabling reconstruction during search leaves final QDrop enabled.
- **recI2LP-200** uses `bitselection.recloss_opt True bitselection.niter_in_recloss_opt 200`.

Read `test after scale init @ hard mode` and `test after PTQ @ hard mode` from the same `console0.log` for each row.
