"""Single-GPU launchers for the CNN experiments in Table 1."""
import argparse
import os
from pathlib import Path
import shlex
import sys
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "model_zoo/res18_tv_like/resnet18_tv_like.safetensors"
RESNET = "resnet18_tv_like"
MOBILE = "mobilenetv2_100.ra"
PRESETS = {
    "i2lp": {
        "resnet18-bops6": (RESNET, "BOPs/w6_x6"),
        "resnet18-bops4": (RESNET, "BOPs/w4_x4"),
        "mobilenetv2-bops4": (MOBILE, "BOPs/w4_x4"),
    },
    "reci2lp": {
        "resnet18-bops4": (RESNET, "BOPs/w4_x4"),
        "resnet18-mp4": (RESNET, "Memory/w4_x4"),
        "resnet18-mp8": (RESNET, "Memory/w4_x8"),
        "mobilenetv2-bops4": (MOBILE, "BOPs/w4_x4"),
        "mobilenetv2-bops4-fl8": (MOBILE, "BOPs/w4_x4_fl8"),
        "mobilenetv2-mp8-1.5": (MOBILE, "Memory/w4_x8"),
        "mobilenetv2-mp8-1.3": (MOBILE, "Memory/w4_x8"),
    },
}


def resnet_checkpoint(override):
    """Use timm only when no path was requested and the default file is absent."""
    path = override or os.getenv("RESNET18_CHECKPOINT")
    if path:
        return Path(path).expanduser().resolve()
    if DEFAULT_CHECKPOINT.exists() or DEFAULT_CHECKPOINT.is_symlink():
        return DEFAULT_CHECKPOINT.resolve()
    return None


def command(method, preset, data, checkpoint, output):
    model, folder = PRESETS[method][preset]
    reconstruct = method == "reci2lp"
    group = "exp_bit_select+rec_for_I2LP" if reconstruct else "exp_only_bit_selection_for_I2LP"
    quantizer = "Qdrop_front_seq_hard_dev_recloss_opt_bs_sequence" if reconstruct else "bit_selection_MSEinit"
    config = "memory_1p3" if preset == "mobilenetv2-mp8-1.3" else quantizer
    configs = ROOT / "yaml_configs"
    options = [
        "bitselection.model_name", model,
        "bitselection.check_train_loss", "True",
        "bitselection.set_bit_comb", "None",
        "bitselection.custom_resource", "None",
        "bitselection.bit_list", "[2,3,4,5,6,7,8]",
        "bitselection.bit_list_for_last_layer", "[2,3,4,5,6,7,8]",
        "bitselection.mu_momentum", "0.0",
        "bitselection.step_resource", "False",
        "bitselection.update_scale", "True",
        "bitselection.num_update_blocks", "22" if reconstruct else "21",
        "quant.log_path", quantizer,
        "reconst.seq_hard_mode", "True",
        "model.init_num", "50" if method == "i2lp" and preset == "resnet18-bops4" else "32",
        "dataset.batch_size", "32",
        "seed", "1",
        "path.train_id", "1",
        "dataset.root", str(data),
        "path.save_path", str(output),
        "bitselection.scale_bias_save_path", str(output / "scale_bias"),
    ]
    if model == RESNET and checkpoint is None:
        # The ResNet-18 experiment YAMLs specify a local checkpoint by default.
        options.extend(["model.pre_trained", "True", "model.init_from", "None", "model.init_format", "None"])
    elif model == RESNET:
        fmt = "safetensors" if checkpoint.suffix.lower() == ".safetensors" else "pth"
        options.extend(["model.init_from", str(checkpoint), "model.init_format", fmt])
    return [
        sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=1",
        str(ROOT / "main.py"), "--config-files",
        str(configs / "dataset/imagenet.yaml"),
        str(configs / "models/imagenet" / (model + ".yaml")),
        str(configs / group / model / folder / (config + ".yaml")),
        "--opts", *options,
    ]


def main():
    method = sys.argv[1]
    parser = argparse.ArgumentParser(prog=f"scripts/run_{method}.bash", description=__doc__)
    parser.add_argument("preset", nargs="?", choices=PRESETS[method])
    parser.add_argument("--list", action="store_true", help="List available Table 1 experiments")
    parser.add_argument("--data-root", type=Path, default=os.getenv("IMAGENET_ROOT", ROOT / "data/imagenet"),
                        help="ImageNet directory containing train/ and val/")
    parser.add_argument("--checkpoint", type=Path,
                        help="ResNet-18 weights (.safetensors or .pth). Without a local checkpoint, "
                             "use timm resnet18.tv_in1k weights, which differ from the paper's weights.")
    parser.add_argument("--output-dir", type=Path, help="New directory for this run and its calibration cache")
    parser.add_argument("--eval-during-search", action="store_true",
                        help="Run the preset's intermediate validation checks during bit selection")
    parser.add_argument("--dry-run", action="store_true", help="Print command without reading data or launching")
    options = parser.parse_args(sys.argv[2:])
    if options.list:
        print("\n".join(PRESETS[method]))
        return
    if not options.preset:
        parser.error("Select a preset or pass --list.")
    model, _ = PRESETS[method][options.preset]
    if model != RESNET and options.checkpoint is not None:
        parser.error("--checkpoint applies to ResNet-18 only.")
    data = options.data_root.expanduser().resolve()
    checkpoint = resnet_checkpoint(options.checkpoint) if model == RESNET else None
    default = ROOT / "runs" / method / options.preset / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = (options.output_dir or default).expanduser().resolve()
    cmd = command(method, options.preset, data, checkpoint, output)
    if options.eval_during_search:
        cmd.extend(["bitselection.eval_during_search", "True"])
    if options.dry_run:
        print(shlex.join(cmd))
        return
    for split in ("train", "val"):
        if not (data / split).is_dir():
            parser.error(f"Missing ImageNet directory {data / split}. Set --data-root.")
    if checkpoint is not None and not checkpoint.is_file():
        parser.error(f"Missing ResNet-18 weights {checkpoint}. Check --checkpoint or RESNET18_CHECKPOINT.")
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
