"""Run one Table 4 DINOv3 linear probe, uniform baseline or I2LP search."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
# Calibration batch sizes for U6 and I2LP, respectively.
BATCH_SIZES = {
    "small": (256, 256),
    "base": (128, 64),
    "large": (32, 32),
    "huge-plus": (256, 256),
}
PRESETS = {f"dinov3-{model}-{mode}": (model, mode)
           for model in BATCH_SIZES for mode in ("probe", "u6", "i2lp")}
EXPERIMENT = "bit_selection_MSEinit_linear_probe_lastFP"


def command(preset, data, output, checkpoint):
    model, mode = PRESETS[preset]
    uniform_batch, search_batch = BATCH_SIZES[model]
    size = model.replace("-", "_")
    name = f"vit_{size}_patch16_dinov3.lvd1689m"
    configs = ROOT / "yaml_configs"
    files = [configs / "dataset/imagenet.yaml"]
    opts = ["dataset.root", str(data), "path.save_path", str(output)]
    if mode == "probe":
        files.append(configs / "fp32_head" / f"{name}_linear_probe.yaml")
        opts.extend(["ddp", "True"])
    else:
        search = mode == "i2lp"
        files.extend([
            configs / "models/imagenet" / f"{name}.yaml",
            configs / "exp_only_bit_selection_for_I2LP" / name / "BOPs/w6_x6" / f"{EXPERIMENT}.yaml",
        ])
        opts.extend([
            "model.init_from", str(checkpoint),
            "model.init_format", "safetensors" if Path(checkpoint).suffix.lower() == ".safetensors" else "pth",
            "bit_selection", str(search),
            "bitselection.model_name", name,
            "bitselection.scale_bias_save_path", str(output / "scale_bias"),
            "bitselection.check_train_loss", "True",
            "bitselection.set_bit_comb", "None",
            "bitselection.custom_resource", "None",
            "bitselection.mu_momentum", "0.0",
            "bitselection.step_resource", "False",
            "bitselection.update_scale", "True",
            "bitselection.num_update_blocks", "21",
            "quant.log_path", EXPERIMENT,
            "reconst.seq_hard_mode", "True",
            "model.init_num", "32",
            "dataset.batch_size", str(search_batch if search else uniform_batch),
            "seed", "1", "path.train_id", "1",
        ])
    return [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=1",
            str(ROOT / "main.py"), "--config-files", *map(str, files), "--opts", *opts]


def main():
    parser = argparse.ArgumentParser(prog="scripts/run_i2lp.bash", description=__doc__)
    parser.add_argument("preset", nargs="?", choices=PRESETS)
    parser.add_argument("--list", action="store_true", help="List model and method combinations")
    parser.add_argument("--data-root", type=Path, default=os.getenv("IMAGENET_ROOT", ROOT / "data/imagenet"),
                        help="ImageNet-1K root with train/ and val/")
    parser.add_argument("--checkpoint", type=Path, help="Full backbone and head weights (.pth or .safetensors) for U6 and I2LP")
    parser.add_argument("--output-dir", type=Path, help="New directory for logs, results and calibration files")
    parser.add_argument("--eval-during-search", action="store_true",
                        help="Run the preset's intermediate validation checks during I2LP bit selection")
    parser.add_argument("--dry-run", action="store_true", help="Show the command without writing files")
    args = parser.parse_args()
    if args.list:
        print(*PRESETS, sep="\n")
        return 0
    if not args.preset:
        parser.error("Select a preset or pass --list.")
    _, mode = PRESETS[args.preset]
    if args.eval_during_search and mode != "i2lp":
        parser.error("--eval-during-search applies to I2LP only.")
    if mode == "probe" and args.checkpoint:
        parser.error("The probe preset starts from pretrained timm weights. Omit --checkpoint.")
    if mode != "probe" and not args.checkpoint:
        parser.error("Pass --checkpoint with the full linear probe model for this backbone.")
    data = args.data_root.expanduser().resolve()
    checkpoint = args.checkpoint.expanduser().resolve() if args.checkpoint else None
    default = ROOT / "runs" / args.preset / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = (args.output_dir or default).expanduser().resolve()
    cmd = command(args.preset, data, output, checkpoint)
    if args.eval_during_search:
        cmd.extend(["bitselection.eval_during_search", "True"])
    if args.dry_run:
        print(shlex.join(cmd))
        return 0
    for split in ("train", "val"):
        if not (data / split).is_dir():
            parser.error(f"Missing ImageNet directory {data / split}.")
    if checkpoint and not checkpoint.is_file():
        parser.error(f"Missing checkpoint {checkpoint}.")
    if output == data or data in output.parents:
        parser.error("Choose an output directory outside ImageNet.")
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Output already exists. Choose a new directory ({output}).")
    print(f"Writing results to {output}", flush=True)
    return subprocess.run(cmd, cwd=ROOT,
                          env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1")).returncode


if __name__ == "__main__":
    sys.exit(main())
