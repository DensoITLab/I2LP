"""Run the Table 2 AdaLog search for one DeiT model and one or both average-bit budgets."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PRESETS = {
    f"deit-{size}-{label}": (f"deit_{size}_patch16_224.fb_in1k", budgets)
    for size in ("tiny", "small", "base")
    for label, budgets in (("avg3", (3,)), ("avg4", (4,)), ("pair", (3, 4)))
}


def command(model, bits, data, output):
    configs = ROOT / "yaml_configs"
    experiment = configs / "exp_only_bit_selection_for_I2LP" / model / "Memory" / f"w{bits}_x{bits}_fl8"
    return [
        sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=1",
        str(ROOT / "main.py"), "--config-files",
        str(configs / "dataset/imagenet.yaml"),
        str(configs / "models/imagenet" / (model + ".yaml")),
        str(experiment / f"only_RepQreparm_AdaLog_global_layerwise_avgbit{bits}.yaml"),
        "--opts",
        "dataset.root", str(data),
        "path.save_path", str(output / f"avg{bits}"),
        "bitselection.scale_bias_save_path", str(output / "scale_bias"),
    ]


def main():
    parser = argparse.ArgumentParser(prog="scripts/run_i2lp.bash", description=__doc__)
    parser.add_argument("preset", nargs="?", choices=PRESETS)
    parser.add_argument("--list", action="store_true", help="List single runs and paired runs")
    parser.add_argument("--data-root", type=Path, default=os.getenv("IMAGENET_ROOT", ROOT / "data/imagenet"),
                        help="ImageNet-1K root containing train/ and val/")
    parser.add_argument("--output-dir", type=Path, help="New directory for results and candidate banks")
    parser.add_argument("--dry-run", action="store_true", help="Print the commands without starting a run")
    args = parser.parse_args()
    if args.list:
        print(*PRESETS, sep="\n")
        return
    if not args.preset:
        parser.error("Select a preset or pass --list.")
    data = args.data_root.expanduser().resolve()
    default = ROOT / "runs/i2lp" / args.preset / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = (args.output_dir or default).expanduser().resolve()
    model, budgets = PRESETS[args.preset]
    commands = [command(model, bits, data, output) for bits in budgets]
    if args.dry_run:
        for cmd in commands:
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
    # The two budgets share one set of calibrated candidates. Finish 3-bit before starting 4-bit.
    for cmd in commands:
        result = subprocess.run(cmd, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        if result.returncode:
            return result.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
