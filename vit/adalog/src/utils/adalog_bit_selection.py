"""Layer-wise AdaLog candidate packages for mixed-precision search.

This module is intentionally independent of the legacy QModule bit-selection
helpers.  The legacy path treats an entire ``QAttention`` as one decision,
whereas LAMPQ-style search uses four decisions per transformer block:
``qkv``, ``proj``, ``fc1``, and ``fc2``.

Candidate packages are calibrated once from a uniform-bit FP model.  During
search, applying a package only copies tensors and changes integer bounds; it
never invokes an initializer.  A package also contains the LayerNorm/Linear
parameters modified by RepQ reparameterization, not just quantizer scales.
"""

from dataclasses import dataclass
import hashlib
import json
import os
import re
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from ..quantizer import module_quantization as Q
from . import load_model_state


_LAYER_ORDER = {
    "qkv": 0,
    "qk": 1,
    "vsoftmax": 2,
    "proj": 3,
    "fc1": 4,
    "fc2": 5,
}
_LAMPQ_KINDS = ("qkv", "proj", "fc1", "fc2")
_QK_VSOFTMAX_KINDS = ("qkv", "qk", "vsoftmax", "proj", "fc1", "fc2")
_ATTENTION_GROUPS = {
    "lampq": _LAMPQ_KINDS,
    "qk_vsoftmax": _QK_VSOFTMAX_KINDS,
}
_FORMAT_VERSION = 2


@dataclass
class AdaLogLayerTarget:
    """One independently selectable transformer layer."""

    key: str
    kind: str
    block_index: int
    linear: Optional[Q.QLinear] = None
    attention: Optional[Q.QAttention] = None
    norm: Optional[nn.LayerNorm] = None
    attention_quantizers: Tuple[str, ...] = ()
    candidate_key: Optional[str] = None

    @property
    def parameter_count(self) -> int:
        # Linear biases remain floating point in this repository.  Count only
        # the tensor whose precision is actually selected, matching the
        # existing memory-resource calculation.
        return 0 if self.linear is None else self.linear.weight.numel()

    @property
    def bank_key(self) -> str:
        """Canonical LAMPQ candidate-bank key backing this target."""
        return self.candidate_key or self.key


def _unwrap_model(model: nn.Module) -> nn.Module:
    """Return the wrapped model for DDP-like containers."""
    wrapped = getattr(model, "module", None)
    return wrapped if isinstance(wrapped, nn.Module) else model


def _block_index(name: str) -> Optional[int]:
    match = re.search(r"(?:^|\.)blocks\.(\d+)(?:\.|$)", name)
    return int(match.group(1)) if match else None


def build_layer_targets(
    model: nn.Module,
    attention_groups: str = "lampq",
) -> List[AdaLogLayerTarget]:
    """Build AdaLog targets in block-major order.

    Patch embedding, classifier head, and any non-transformer Linear layers
    are deliberately excluded.  Their precision therefore remains fixed by
    the ordinary quantization YAML.
    """
    if attention_groups not in _ATTENTION_GROUPS:
        raise ValueError(
            "attention_groups must be 'lampq' or 'qk_vsoftmax', "
            f"got {attention_groups!r}"
        )
    root = _unwrap_model(model)
    modules = dict(root.named_modules())
    targets = []

    for name, module in modules.items():
        if not isinstance(module, Q.QAttention):
            continue
        block_index = _block_index(name)
        if block_index is None:
            continue
        block_prefix = name.rsplit(".", 1)[0]
        norm = modules.get(f"{block_prefix}.norm1")
        if norm is not None and not isinstance(norm, nn.LayerNorm):
            raise TypeError(
                f"{block_prefix}.norm1 must be LayerNorm, got {type(norm)!r}"
            )
        qkv_key = f"{name}.qkv"
        qkv_quantizers = (
            ("q_quantizer", "k_quantizer", "v_quantizer",
             "softmax_quantizer")
            if attention_groups == "lampq"
            else ()
        )
        targets.append(
            AdaLogLayerTarget(
                key=qkv_key,
                kind="qkv",
                block_index=block_index,
                linear=module.qkv,
                attention=module,
                norm=norm,
                attention_quantizers=qkv_quantizers,
            )
        )
        if attention_groups == "qk_vsoftmax":
            targets.extend(
                (
                    AdaLogLayerTarget(
                        key=f"{name}.qk",
                        kind="qk",
                        block_index=block_index,
                        attention=module,
                        attention_quantizers=(
                            "q_quantizer",
                            "k_quantizer",
                        ),
                        candidate_key=qkv_key,
                    ),
                    AdaLogLayerTarget(
                        key=f"{name}.vsoftmax",
                        kind="vsoftmax",
                        block_index=block_index,
                        attention=module,
                        attention_quantizers=(
                            "v_quantizer",
                            "softmax_quantizer",
                        ),
                        candidate_key=qkv_key,
                    ),
                )
            )
        targets.append(
            AdaLogLayerTarget(
                key=f"{name}.proj",
                kind="proj",
                block_index=block_index,
                linear=module.proj,
                attention=module,
            )
        )

    for name, module in modules.items():
        if not isinstance(module, Q.QLinear):
            continue
        kind = None
        if name.endswith(".mlp.fc1"):
            kind = "fc1"
        elif name.endswith(".mlp.fc2"):
            kind = "fc2"
        if kind is None:
            continue
        block_index = _block_index(name)
        if block_index is None:
            continue
        block_prefix = name.split(".mlp.", 1)[0]
        norm = modules.get(f"{block_prefix}.norm2") if kind == "fc1" else None
        if norm is not None and not isinstance(norm, nn.LayerNorm):
            raise TypeError(
                f"{block_prefix}.norm2 must be LayerNorm, got {type(norm)!r}"
            )
        targets.append(
            AdaLogLayerTarget(
                key=name,
                kind=kind,
                block_index=block_index,
                linear=module,
                norm=norm,
            )
        )

    targets.sort(key=lambda target: (
        target.block_index,
        _LAYER_ORDER[target.kind],
    ))
    if not targets:
        raise RuntimeError(
            "No AdaLog layer-wise targets were found. Expected quantized "
            "transformer blocks with qkv/proj/fc1/fc2 layers."
        )

    expected_kinds = set(_ATTENTION_GROUPS[attention_groups])
    per_block = {}
    for target in targets:
        per_block.setdefault(target.block_index, set()).add(target.kind)
    incomplete = {
        block: sorted(expected_kinds - kinds)
        for block, kinds in per_block.items()
        if kinds != expected_kinds
    }
    if incomplete:
        raise RuntimeError(
            "Incomplete AdaLog layer-wise target set: "
            f"{incomplete}"
        )
    return targets


def _cpu_state_dict(module: nn.Module) -> Dict[str, torch.Tensor]:
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in module.state_dict().items()
    }


def _load_state_dict(module: nn.Module, state: Mapping[str, torch.Tensor]):
    module.load_state_dict(state, strict=True)


def _set_quantizer_bit(quantizer, bit: int):
    if quantizer is None:
        return
    quantizer.num_bits = int(bit)
    if bool(getattr(quantizer, "is_weight", False)) or bool(
        getattr(quantizer, "is_first_layer", False)
    ):
        quantizer.Qn = 2 ** (bit - 1)
        quantizer.Qp = 2 ** (bit - 1) - 1
    else:
        quantizer.Qn = 0
        quantizer.Qp = 2**bit - 1


def _set_linear_bit(module: Q.QLinear, bit: int):
    module.x_num_bits = int(bit)
    module.w_num_bits = int(bit)
    _set_quantizer_bit(module.x_quantizer, bit)
    _set_quantizer_bit(module.w_quantizer, bit)


def _set_qmodule_bits(module, x_bit: int, w_bit: int):
    module.x_num_bits = int(x_bit)
    module.w_num_bits = int(w_bit)
    _set_quantizer_bit(getattr(module, "x_quantizer", None), x_bit)
    _set_quantizer_bit(getattr(module, "w_quantizer", None), w_bit)


def set_target_bit(target: AdaLogLayerTarget, bit: int):
    """Set precision for one AdaLog mixed-precision decision."""
    if bit < 1:
        raise ValueError(f"bit must be positive, got {bit}")
    if target.linear is not None:
        _set_linear_bit(target.linear, bit)

    if target.attention_quantizers:
        attention = target.attention
        if attention is None:
            raise RuntimeError(
                f"Attention target {target.key} has no attention owner"
            )
        # Preserve the original QAttention metadata in LAMPQ-compatible mode.
        # In split mode there is no single activation bit that can represent
        # both MatMuls, so the individual quantizers are authoritative.
        if target.kind == "qkv":
            attention.x_num_bits = int(bit)
            attention.w_num_bits = int(bit)
        for name in target.attention_quantizers:
            _set_quantizer_bit(getattr(attention, name), bit)


def _grouped_quantizer_bit(target: AdaLogLayerTarget) -> int:
    values = {
        int(getattr(target.attention, name).num_bits)
        for name in target.attention_quantizers
    }
    if len(values) != 1:
        raise ValueError(
            f"Target {target.key} has inconsistent grouped bits: "
            f"{sorted(values)}"
        )
    if not values:
        raise ValueError(f"Target {target.key} has no bit-bearing component")
    return values.pop()


def get_target_bit(target: AdaLogLayerTarget) -> int:
    if target.linear is not None:
        return int(target.linear.x_num_bits)
    return _grouped_quantizer_bit(target)


def _target_bit_values(target: AdaLogLayerTarget) -> Dict[str, int]:
    values = {}
    if target.linear is not None:
        values.update({
            "linear_x": int(target.linear.x_num_bits),
            "linear_w": int(target.linear.w_num_bits),
            "linear_x_quantizer": int(
                target.linear.x_quantizer.num_bits
            ),
            "linear_w_quantizer": int(
                target.linear.w_quantizer.num_bits
            ),
        })
    if target.attention_quantizers:
        values.update({
            name: int(getattr(target.attention, name).num_bits)
            for name in target.attention_quantizers
        })
    return values


def snapshot_target(target: AdaLogLayerTarget) -> Dict[str, object]:
    """Capture every bit-dependent tensor owned by one target."""
    package = {
        "kind": target.kind,
        "bit": get_target_bit(target),
    }
    if target.linear is not None:
        package["linear"] = _cpu_state_dict(target.linear)
        package["linear_forward_mode"] = target.linear.forward_mode
    if target.norm is not None:
        package["norm"] = _cpu_state_dict(target.norm)

    if target.attention_quantizers:
        attention = target.attention
        package["attention_quantizers"] = {
            name: _cpu_state_dict(getattr(attention, name))
            for name in target.attention_quantizers
        }
        package["attention_x_init_state"] = (
            attention.x_init_state.detach().cpu().clone()
        )
        package["attention_w_init_state"] = (
            attention.w_init_state.detach().cpu().clone()
        )
        package["attention_forward_mode"] = attention.forward_mode
    return package


def candidate_package_for_target(
    target: AdaLogLayerTarget,
    bank: Mapping[str, object],
) -> Dict[str, object]:
    """Extract one target package from a canonical uniform candidate bank.

    Candidate banks deliberately remain in the original four-target LAMPQ
    format.  Split Q/K and V/Softmax searches can therefore reuse the already
    calibrated uniform-bit banks without recalibrating every bit.
    """
    source = bank["targets"][target.bank_key]
    package = {
        "kind": target.kind,
        "bit": int(bank["bit"]),
    }
    if target.linear is not None:
        package["linear"] = source["linear"]
        package["linear_forward_mode"] = source.get(
            "linear_forward_mode", "quant_forward"
        )
    if target.norm is not None:
        package["norm"] = source["norm"]
    if target.attention_quantizers:
        source_quantizers = source["attention_quantizers"]
        package["attention_quantizers"] = {
            name: source_quantizers[name]
            for name in target.attention_quantizers
        }
        for name in (
            "attention_x_init_state",
            "attention_w_init_state",
            "attention_forward_mode",
        ):
            package[name] = source[name]
    return package


@torch.no_grad()
def apply_target_package(
    target: AdaLogLayerTarget,
    package: Mapping[str, object],
):
    """Apply a pre-calibrated package without running initialization."""
    if package["kind"] != target.kind:
        raise ValueError(
            f"Package kind {package['kind']!r} does not match "
            f"target {target.key} ({target.kind!r})"
        )
    bit = int(package["bit"])
    set_target_bit(target, bit)

    if target.linear is not None:
        _load_state_dict(target.linear, package["linear"])
        # Integer bounds are ordinary attributes and are not in state_dict.
        set_target_bit(target, bit)
        target.linear.set_forward_mode(
            package.get("linear_forward_mode", "quant_forward")
        )

    if target.norm is not None:
        _load_state_dict(target.norm, package["norm"])

    if target.attention_quantizers:
        attention = target.attention
        for name, state in package["attention_quantizers"].items():
            _load_state_dict(getattr(attention, name), state)
        set_target_bit(target, bit)
        attention.x_init_state.copy_(
            package["attention_x_init_state"].to(
                device=attention.x_init_state.device
            )
        )
        attention.w_init_state.copy_(
            package["attention_w_init_state"].to(
                device=attention.w_init_state.device
            )
        )
        attention.set_forward_mode(
            package.get("attention_forward_mode", "quant_forward")
        )


def _fixed_qmodules(model, targets):
    root = _unwrap_model(model)
    target_linears = {id(target.linear) for target in targets}
    for name, module in root.named_modules():
        if isinstance(module, Q.QAttention):
            continue
        if not isinstance(module, (Q.QLinear, Q.QConv2d)):
            continue
        if id(module) in target_linears:
            continue
        yield name, module


def _snapshot_fixed_qmodules(model, targets):
    return {
        name: {
            "module_type": module.__class__.__name__,
            "x_bit": int(module.x_num_bits),
            "w_bit": int(module.w_num_bits),
            "state": _cpu_state_dict(module),
            "forward_mode": module.forward_mode,
        }
        for name, module in _fixed_qmodules(model, targets)
    }


def make_candidate_bank(model: nn.Module, bit: int) -> Dict[str, object]:
    targets = build_layer_targets(model)
    mismatched = {}
    for target in targets:
        values = _target_bit_values(target)
        if any(value != bit for value in values.values()):
            mismatched[target.key] = values
    if mismatched:
        raise ValueError(
            f"Candidate model is not uniformly {bit}-bit: {mismatched}"
        )
    return {
        "format_version": _FORMAT_VERSION,
        "bit": int(bit),
        "targets": {
            target.key: snapshot_target(target)
            for target in targets
        },
        # These modules are not selectable, but their calibrated quantizers
        # are needed to reconstruct the initial uniform model from this bank
        # without running raw calibration a second time.
        "fixed_modules": _snapshot_fixed_qmodules(model, targets),
    }


def _safe_token(value) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value))


def candidate_config_signature(cfg) -> str:
    """Fingerprint settings that can change calibrated candidate tensors."""
    quant_fields = (
        "calibration_mode",
        "reparametrization",
        "w_quantizer",
        "x_quantizer",
        "w_initializer",
        "x_initializer",
        "w_initializer_search_mode",
        "x_initializer_search_mode",
        "w_initializer_candidate_selection",
        "x_initializer_candidate_selection",
        "w_qmode",
        "x_qmode",
        "attention_qkv_qmode",
        "softmax_quantizer",
        "softmax_initializer",
        "specific_w_quantizer",
        "specific_x_quantizer",
        "specific_w_initializer",
        "specific_x_initializer",
        "specific_w_qmode",
        "specific_x_qmode",
        "w_first_last_quantizer",
        "x_first_last_quantizer",
        "w_first_last_initializer",
        "x_first_last_initializer",
        "w_first_last_qmode",
        "x_first_last_qmode",
        "first_w_bits",
        "first_x_bits",
        "last_w_bits",
        "last_x_bits",
        "w_bias",
        "x_bias",
        "specific_w_bias",
        "specific_x_bias",
        "w_first_bias",
        "x_first_bias",
        "w_last_bias",
        "x_last_bias",
        "x_initializer_act",
        "adalog_eq_n",
        "adalog_search_rounds",
        "adalog_fpcs_steps",
        "adalog_fpcs_width",
        "adalog_parallel_candidates",
        "adalog_calibration_batch_size",
        "adalog_post_gelu_base_candidates",
        "adalog_post_gelu_scale_candidates",
        "adalog_post_gelu_fpcs_width",
    )
    payload = {
        "format_version": _FORMAT_VERSION,
        "seed": cfg.seed,
        "model_name": cfg.model.name,
        "model_init_from": cfg.model.init_from,
        "model_init_format": cfg.model.init_format,
        "model_init_num": cfg.model.init_num,
        "model_bn_foldings": cfg.model.bn_foldings,
        "model_ln_foldings": cfg.model.ln_foldings,
        "model_specific_layer": cfg.model.specific_layer,
        "model_specific_module": cfg.model.specific_module,
        "dataset_calib_size": cfg.dataset.calib_size,
        "dataset_batch_size": cfg.dataset.batch_size,
        "dataset_augmentation": cfg.bitselection.dataset_augmentation,
        "quant": {
            field: getattr(cfg.quant, field)
            for field in quant_fields
        },
    }
    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]


def candidate_bank_file_name(bit: int, cfg) -> str:
    """Return a cache path isolated from legacy scale/bias pickle files."""
    legacy_path = load_model_state.make_file_name(bit, cfg)
    directory = os.path.dirname(legacy_path)
    tokens = (
        f"adalog_layer_candidates_v{_FORMAT_VERSION}",
        f"{bit}bit",
        f"seed{cfg.seed}",
        _safe_token(cfg.quant.calibration_mode),
        _safe_token(cfg.quant.attention_qkv_qmode),
        _safe_token(cfg.quant.x_initializer_candidate_selection),
        _safe_token(cfg.quant.specific_x_quantizer),
        f"cfg{candidate_config_signature(cfg)}",
    )
    return os.path.join(directory, "_".join(tokens) + ".pt")


def save_candidate_bank(bank: Mapping[str, object], bit: int, cfg):
    filename = candidate_bank_file_name(bit, cfg)
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    torch.save(dict(bank), filename)
    return filename


def load_candidate_bank(bit: int, cfg) -> Dict[str, object]:
    filename = candidate_bank_file_name(bit, cfg)
    try:
        bank = torch.load(filename, map_location="cpu", weights_only=True)
    except TypeError:
        bank = torch.load(filename, map_location="cpu")
    if bank.get("format_version") != _FORMAT_VERSION:
        raise ValueError(
            f"Unsupported candidate bank format in {filename}: "
            f"{bank.get('format_version')}"
        )
    if int(bank.get("bit", -1)) != int(bit):
        raise ValueError(
            f"Candidate bank bit mismatch in {filename}: "
            f"{bank.get('bit')} != {bit}"
        )
    expected_signature = candidate_config_signature(cfg)
    if bank.get("config_signature") != expected_signature:
        raise ValueError(
            f"Candidate bank configuration mismatch in {filename}: "
            f"{bank.get('config_signature')} != {expected_signature}"
        )
    return bank


def validate_candidate_banks(
    targets: Sequence[AdaLogLayerTarget],
    banks: Mapping[int, Mapping[str, object]],
    bits: Iterable[int],
):
    # Uniform candidate banks always use the canonical four LAMPQ keys.
    # Split activation targets map back to their owning qkv bank entry.
    expected = {target.bank_key for target in targets}
    bits = list(bits)
    expected_fixed = (
        set(banks[bits[0]].get("fixed_modules", {})) if bits else set()
    )
    for bit in bits:
        if bit not in banks:
            raise KeyError(f"Missing {bit}-bit AdaLog candidate bank")
        actual = set(banks[bit]["targets"])
        if actual != expected:
            raise ValueError(
                f"{bit}-bit candidate targets do not match the model. "
                f"missing={sorted(expected - actual)}, "
                f"unexpected={sorted(actual - expected)}"
            )
        for target in targets:
            package = banks[bit]["targets"][target.bank_key]
            if int(package.get("bit", -1)) != int(bit):
                raise ValueError(
                    f"{bit}-bit bank contains a mismatched package for "
                    f"{target.key}: {package.get('bit')}"
                )
            expected_kind = (
                "qkv"
                if target.kind in ("qk", "vsoftmax")
                else target.kind
            )
            if package.get("kind") != expected_kind:
                raise ValueError(
                    f"{bit}-bit bank contains kind "
                    f"{package.get('kind')!r} for {target.key}, expected "
                    f"{expected_kind!r}"
                )
        actual_fixed = set(banks[bit].get("fixed_modules", {}))
        if actual_fixed != expected_fixed:
            raise ValueError(
                f"{bit}-bit fixed candidate modules do not match the model. "
                f"missing={sorted(expected_fixed - actual_fixed)}, "
                f"unexpected={sorted(actual_fixed - expected_fixed)}"
            )


@torch.no_grad()
def apply_candidate_bank(model: nn.Module, bank: Mapping[str, object]):
    """Restore all selectable and fixed calibrated modules from one bank."""
    targets = build_layer_targets(model)
    target_keys = {target.key for target in targets}
    bank_target_keys = set(bank["targets"])
    if target_keys != bank_target_keys:
        raise ValueError(
            "Candidate bank targets do not match the model: "
            f"missing={sorted(target_keys - bank_target_keys)}, "
            f"unexpected={sorted(bank_target_keys - target_keys)}"
        )
    for target in targets:
        apply_target_package(target, bank["targets"][target.key])

    root = _unwrap_model(model)
    modules = dict(root.named_modules())
    expected_fixed = {
        name for name, _ in _fixed_qmodules(root, targets)
    }
    bank_fixed = set(bank.get("fixed_modules", {}))
    if expected_fixed != bank_fixed:
        raise ValueError(
            "Candidate bank fixed modules do not match the model: "
            f"missing={sorted(expected_fixed - bank_fixed)}, "
            f"unexpected={sorted(bank_fixed - expected_fixed)}"
        )
    for name, package in bank["fixed_modules"].items():
        module = modules[name]
        if module.__class__.__name__ != package["module_type"]:
            raise TypeError(
                f"Fixed module {name} has type "
                f"{module.__class__.__name__}, expected "
                f"{package['module_type']}"
            )
        _set_qmodule_bits(
            module,
            int(package["x_bit"]),
            int(package["w_bit"]),
        )
        _load_state_dict(module, package["state"])
        _set_qmodule_bits(
            module,
            int(package["x_bit"]),
            int(package["w_bit"]),
        )
        module.set_forward_mode(
            package.get("forward_mode", "quant_forward")
        )


@torch.no_grad()
def apply_allocation(
    targets: Sequence[AdaLogLayerTarget],
    allocation: Sequence[int],
    banks: Mapping[int, Mapping[str, object]],
):
    if len(targets) != len(allocation):
        raise ValueError(
            f"Allocation length {len(allocation)} does not match "
            f"{len(targets)} targets"
        )
    for target, bit in zip(targets, allocation):
        package = candidate_package_for_target(
            target, banks[int(bit)]
        )
        apply_target_package(target, package)


@torch.no_grad()
def restore_packages(
    targets: Sequence[AdaLogLayerTarget],
    packages: Mapping[str, Mapping[str, object]],
):
    for target in targets:
        apply_target_package(target, packages[target.key])


@torch.no_grad()
def profile_target_macs(
    model: nn.Module,
    targets: Sequence[AdaLogLayerTarget],
    sample_inputs: torch.Tensor,
) -> Dict[str, int]:
    """Measure per-sample MACs owned by each selectable target.

    Linear targets own their Linear MACs. In ``lampq`` mode the qkv target
    additionally owns both Attention MatMuls. In ``qk_vsoftmax`` mode those
    MatMuls are assigned separately to qk and vsoftmax.
    """
    if not torch.is_tensor(sample_inputs):
        raise TypeError(
            "profile_target_macs expects tensor model inputs, got "
            f"{type(sample_inputs)!r}"
        )

    linear_macs = {}
    attention_macs = {}
    hooks = []
    unique_linears = {
        id(target.linear): target.linear
        for target in targets
        if target.linear is not None
    }
    unique_attentions = {
        id(target.attention): target.attention
        for target in targets
        if target.attention is not None
        and (
            target.kind in ("qk", "vsoftmax")
            or (
                target.kind == "qkv"
                and bool(target.attention_quantizers)
            )
        )
    }

    def linear_hook(module, inputs, output):
        input_tensor = inputs[0]
        batch_size = int(input_tensor.shape[0])
        output_values_per_sample = output.numel() // batch_size
        linear_macs[id(module)] = int(
            output_values_per_sample * module.in_features
        )

    def attention_hook(module, inputs, _output):
        input_tensor = inputs[0]
        if input_tensor.ndim != 3:
            raise ValueError(
                "AdaLog Attention BOP profiling expects [B, N, C], "
                f"got {tuple(input_tensor.shape)}"
            )
        _, num_tokens, embed_dim = input_tensor.shape
        # MACs for one of QK^T or post-Softmax @ V, per sample.
        attention_macs[id(module)] = int(
            num_tokens * num_tokens * embed_dim
        )

    for linear in unique_linears.values():
        hooks.append(linear.register_forward_hook(linear_hook))
    for attention in unique_attentions.values():
        hooks.append(attention.register_forward_hook(attention_hook))

    was_training = model.training
    try:
        model.eval()
        model(sample_inputs)
    finally:
        for hook in hooks:
            hook.remove()
        model.train(was_training)

    result = {}
    for target in targets:
        macs = (
            linear_macs.get(id(target.linear), 0)
            if target.linear is not None
            else 0
        )
        one_matmul_macs = (
            attention_macs.get(id(target.attention), 0)
            if target.attention is not None
            else 0
        )
        if target.kind == "qkv" and target.attention_quantizers:
            macs += 2 * one_matmul_macs
        elif target.kind in ("qk", "vsoftmax"):
            macs += one_matmul_macs
        if macs <= 0:
            raise RuntimeError(
                f"Failed to profile positive MACs for {target.key}"
            )
        result[target.key] = int(macs)
    return result


def _normalize_resource_method(resource_method: str) -> str:
    method = str(resource_method).lower()
    if method == "bops":
        return "bops"
    if method == "memory":
        return "memory"
    raise ValueError(
        "AdaLog resource_method must be 'BOPs' or 'memory', "
        f"got {resource_method!r}"
    )


def target_resource(
    target: AdaLogLayerTarget,
    bit: int,
    resource_method: str,
    target_macs: Optional[Mapping[str, int]] = None,
) -> int:
    method = _normalize_resource_method(resource_method)
    if method == "memory":
        if target.linear is None:
            raise ValueError(
                "Activation-only qk/vsoftmax targets require "
                "bitselection.resource_method='BOPs'."
            )
        return int(target.parameter_count * bit)
    if target_macs is None or target.key not in target_macs:
        raise ValueError(
            f"Missing profiled MACs for BOP target {target.key}"
        )
    return int(target_macs[target.key] * bit * bit)


def uniform_resource_constraint(
    targets: Sequence[AdaLogLayerTarget],
    bit: int,
    resource_method: str,
    target_macs: Optional[Mapping[str, int]] = None,
) -> int:
    return sum(
        target_resource(
            target,
            int(bit),
            resource_method,
            target_macs,
        )
        for target in targets
    )


def allocation_resource(
    targets: Sequence[AdaLogLayerTarget],
    allocation: Sequence[int],
    resource_method: str,
    target_macs: Optional[Mapping[str, int]] = None,
) -> int:
    if len(targets) != len(allocation):
        raise ValueError(
            f"Allocation length {len(allocation)} does not match "
            f"{len(targets)} targets"
        )
    return sum(
        target_resource(
            target,
            int(bit),
            resource_method,
            target_macs,
        )
        for target, bit in zip(targets, allocation)
    )


def make_problem(
    targets: Sequence[AdaLogLayerTarget],
    bits: Sequence[int],
    deltas: Mapping[str, Mapping[int, float]],
    resource_method: str = "memory",
    target_macs: Optional[Mapping[str, int]] = None,
):
    """Build the resource-constrained ILP problem used by the solver."""
    return [
        {
            "name": target.key,
            "original_num_bits": get_target_bit(target),
            "param": list(bits),
            "resource": [
                target_resource(
                    target,
                    int(bit),
                    resource_method,
                    target_macs,
                )
                for bit in bits
            ],
            "value": [
                float(deltas[target.key][int(bit)])
                for bit in bits
            ],
        }
        for target in targets
    ]
