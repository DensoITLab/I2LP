"""Launch one Table 1(c) I2LP experiment with the January RepQViT+ implementation."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import shlex
import sys

ROOT = Path(__file__).resolve().parents[1]
PRESETS = {
    f"deit-{size}-bops{budget}": (f"deit_{size}_patch16_224.fb_in1k", budget)
    for size in ("tiny", "small", "base")
    for budget in ("6-fl8", "6", "4-fl8", "4", "3-fl8")
}


def command(preset, data, output):
    model, budget = PRESETS[preset]
    bits, _, endpoints = budget.partition("-")
    endpoint_bits = "8" if endpoints else bits
    configs = ROOT / "yaml_configs"
    return [
        sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=1",
        str(ROOT / "main.py"), "--config-files",
        str(configs / "dataset/imagenet.yaml"),
        str(configs / "models/imagenet" / (model + ".yaml")),
        "--opts",
        "bitselection.model_name", model,
        "bitselection.resource_bit", bits,
        "bitselection.first_layer_resource_bit", endpoint_bits,
        "bitselection.last_layer_resource_bit", endpoint_bits,
        "quant.w_num_bits", bits, "quant.x_num_bits", bits,
        "quant.first_w_bits", endpoint_bits, "quant.first_x_bits", endpoint_bits,
        "quant.last_w_bits", endpoint_bits, "quant.last_x_bits", endpoint_bits,
        "dataset.batch_size", "32",
        "dataset.root", str(data),
        "path.save_path", str(output),
        "bitselection.scale_bias_save_path", str(output / "scale_bias"),
    ]


def main():
    parser = argparse.ArgumentParser(prog="scripts/run_i2lp.bash", description=__doc__)
    parser.add_argument("preset", nargs="?", choices=PRESETS)
    parser.add_argument("--list", action="store_true", help="List all Table 1(c) presets")
    parser.add_argument("--data-root", type=Path, default=os.getenv("IMAGENET_ROOT", ROOT / "data/imagenet"),
                        help="ImageNet-1K root containing train/ and val/")
    parser.add_argument("--output-dir", type=Path, help="New directory for the run and its calibration cache")
    parser.add_argument("--eval-during-search", action="store_true",
                        help="Run intermediate validation checks during bit selection")
    parser.add_argument("--dry-run", action="store_true", help="Print the command without starting a run")
    args = parser.parse_args()
    if args.list:
        print(*PRESETS, sep="\n")
        return
    if not args.preset:
        parser.error("Select a preset or pass --list.")
    data = args.data_root.expanduser().resolve()
    default = ROOT / "runs/i2lp" / args.preset / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = (args.output_dir or default).expanduser().resolve()
    cmd = command(args.preset, data, output)
    if args.eval_during_search:
        cmd.extend(["bitselection.eval_during_search", "True"])
    if args.dry_run:
        print(shlex.join(cmd))
        return
    for split in ("train", "val"):
        if not (data / split).is_dir():
            parser.error(f"Missing ImageNet directory {data / split}. Set --data-root or IMAGENET_ROOT.")
    if output == data or data in output.parents:
        parser.error("Choose an output directory outside ImageNet.")
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Output already exists. Choose a new --output-dir ({output}).")
    print(f"Writing results to {output}", flush=True)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.execv(cmd[0], cmd)


if __name__ == "__main__":
    main()
