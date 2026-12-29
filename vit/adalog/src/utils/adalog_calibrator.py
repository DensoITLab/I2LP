"""Raw, module-wise calibration flow used by the official AdaLog code.

The candidate objective is selectable between the existing tensor-MSE
initializers and official-style output-aware FPCS.  This module controls
*when* calibration runs and which floating-point tensors it observes:

1. keep the entire quantized model in raw floating-point mode;
2. cache one target module's raw input/output over the calibration set;
3. initialize only that target module;
4. immediately reparameterize post-LayerNorm Linear modules, then reinitialize
   their layer-wise activation and changed weight quantizers;
5. switch the whole model to quantized forward only after all targets finish.
"""

import logging

import torch

from ..quantizer import module_quantization as Q
from . import ptq_utils
from .adalog_output_search import OutputAwareSearchConfig


logger = logging.getLogger("I2LP.AdaLogCalibrator")


_QMODULE_TYPES = (Q.QLinear, Q.QConv2d, Q.QAttention)
_LEAF_TYPES = (Q.QLinear, Q.QConv2d)


class AdaLogRawCalibrator:
    """Calibrate QModules from cached raw activations, one module at a time."""

    def __init__(
        self,
        model,
        dataloader,
        device,
        num_batches=1,
        reparameterize=True,
        output_search=None,
    ):
        if num_batches < 1:
            raise ValueError(f"num_batches must be positive, got {num_batches}")
        self.model = model
        self.dataloader = dataloader
        self.device = torch.device(device)
        self.num_batches = num_batches
        self.reparameterize = reparameterize
        self.output_search = OutputAwareSearchConfig.from_mapping(
            output_search
        )
        self.calibration_inputs = []

    def _iter_qmodules(self):
        for name, module in self.model.named_modules():
            if isinstance(module, _QMODULE_TYPES):
                yield name, module

    def _cache_calibration_inputs(self):
        cached = []
        for batch_index, batch in enumerate(self.dataloader):
            if isinstance(batch, (tuple, list)):
                inputs = batch[0]
            else:
                inputs = batch
            if not torch.is_tensor(inputs):
                raise TypeError(
                    "AdaLog raw calibration currently expects tensor model "
                    f"inputs, got {type(inputs)!r}"
                )
            cached.append(inputs.detach().cpu())
            if batch_index + 1 >= self.num_batches:
                break
        if not cached:
            raise RuntimeError("Calibration dataloader produced no inputs.")
        self.calibration_inputs = cached
        logger.info(
            "Cached %d calibration batch(es), %d sample(s), for raw replay",
            len(cached),
            sum(inputs.shape[0] for inputs in cached),
        )

    def _set_all_forward_modes(self, mode):
        for _, module in self._iter_qmodules():
            module.set_forward_mode(mode)

    def _reset_initialization_state(self):
        for _, module in self._iter_qmodules():
            module.x_init_state.fill_(False)
            module.w_init_state.fill_(False)
        for module in self.model.modules():
            if isinstance(module, Q._BaseQuantizer):
                module.init_scale = None
                module.init_Qbias = None
                if hasattr(module, "reset_adaptive_state"):
                    module.reset_adaptive_state()

    @torch.no_grad()
    def _replay_model(self):
        for inputs in self.calibration_inputs:
            self.model(inputs.to(self.device, non_blocking=True))

    @torch.no_grad()
    def _capture_raw_io(self, module, capture_output=True):
        raw_inputs = []
        raw_outputs = []

        def capture_hook(_module, inputs, output):
            if not inputs or not torch.is_tensor(inputs[0]):
                raise TypeError(
                    "AdaLog raw calibration supports single-tensor QModule "
                    "inputs."
                )
            raw_inputs.append(inputs[0].detach().cpu())
            if capture_output:
                if not torch.is_tensor(output):
                    raise TypeError(
                        "AdaLog raw calibration supports tensor QModule outputs."
                    )
                raw_outputs.append(output.detach().cpu())

        hook = module.register_forward_hook(capture_hook)
        try:
            self._replay_model()
        finally:
            hook.remove()

        if not raw_inputs:
            raise RuntimeError(
                f"Target module {module.__class__.__name__} was not executed "
                "during calibration replay."
            )
        raw_input = torch.cat(raw_inputs, dim=0)
        raw_output = (
            torch.cat(raw_outputs, dim=0) if capture_output else None
        )
        return raw_input, raw_output

    @staticmethod
    def _reset_quantizer_search(quantizer):
        if quantizer is None:
            return
        quantizer.init_scale = None
        quantizer.init_Qbias = None
        if hasattr(quantizer, "reset_adaptive_state"):
            quantizer.reset_adaptive_state()

    @torch.no_grad()
    def _initialize_activation(self, module, raw_input, raw_output):
        quantizer = getattr(module, "x_quantizer", None)
        initializer = getattr(module, "x_initializer", None)
        if quantizer is None or initializer is None:
            return
        activation = (
            raw_input
            if module.act_quant_place == "front"
            else raw_output
        )
        if activation is None:
            raise RuntimeError(
                "Raw output is required for back-placed activation calibration."
            )
        module.initialize_x(activation.to(self.device, non_blocking=True))

    @torch.no_grad()
    def _initialize_weight(self, module):
        quantizer = getattr(module, "w_quantizer", None)
        initializer = getattr(module, "w_initializer", None)
        if quantizer is None or initializer is None:
            return
        if module.weight_norm:
            weight, _, _ = module.get_normalized_weight()
        else:
            weight = module.weight
        module.initialize_w(weight)

    @torch.no_grad()
    def _calibrate_leaf(self, name, module, reparam_layer_norm):
        raw_input, raw_output = self._capture_raw_io(module)

        if reparam_layer_norm is None:
            if self.output_search.enabled:
                module.calibrate_output_aware(
                    raw_input,
                    raw_output,
                    self.output_search,
                )
            else:
                self._initialize_activation(module, raw_input, raw_output)
                self._initialize_weight(module)
            logger.info("Calibrated raw module: %s", name)
            return

        if module.act_quant_place != "front":
            raise RuntimeError(
                "RepQ reparameterization requires front activation "
                f"quantization, but {name} uses {module.act_quant_place!r}."
            )

        # Official AdaLog first searches the channel-wise post-LN activation,
        # immediately folds it into LN/Linear, then searches the resulting
        # layer-wise activation and the changed weight.
        if self.output_search.enabled:
            module.calibrate_output_aware(
                raw_input,
                raw_output,
                self.output_search,
                activation_only=True,
            )
        else:
            self._initialize_activation(module, raw_input, raw_output)
        r, b = ptq_utils._RepQreparams_set(module, reparam_layer_norm)
        transformed_raw_input = (
            raw_input.to(self.device, non_blocking=True) / r - b
        )

        self._reset_quantizer_search(module.x_quantizer)
        self._reset_quantizer_search(module.w_quantizer)
        if self.output_search.enabled:
            module.calibrate_output_aware(
                transformed_raw_input,
                raw_output,
                self.output_search,
            )
        else:
            module.initialize_x(transformed_raw_input)
            self._initialize_weight(module)
        logger.info(
            "Calibrated and reparameterized raw module: %s", name
        )

    @torch.no_grad()
    def _calibrate_attention(self, name, module):
        raw_input, _ = self._capture_raw_io(
            module,
            capture_output=False,
        )
        raw_input = raw_input.to(self.device, non_blocking=True)
        if self.output_search.enabled:
            module.calibrate_attention_output_aware(
                raw_input,
                self.output_search,
            )
        else:
            module.initialize_attention_quantizers_from_raw(raw_input)
        logger.info("Calibrated raw attention MatMul activations: %s", name)

    def _finish_calibration(self):
        for _, module in self._iter_qmodules():
            module.w_init_state.fill_(True)
            module.x_init_state.fill_(True)
            module.set_forward_mode("quant_forward")

    @torch.no_grad()
    def calibrate(self):
        """Run raw module-wise calibration and return a small run summary."""
        self.model.eval()
        self._cache_calibration_inputs()

        if self.reparameterize:
            official_reparam_modules = {
                module
                for name, module in self.model.named_modules()
                if isinstance(module, Q.QLinear)
                and name.rsplit(".", 1)[-1] in ("qkv", "fc1", "reduction")
            }
            leftover, reparam_pairs = ptq_utils.set_channel_wise_after_ln(
                self.model,
                return_pairs=True,
                absorber_modules=official_reparam_modules,
            )
            if leftover is not None:
                logger.warning(
                    "A LayerNorm was left without a RepQ absorber: %s",
                    leftover,
                )
        else:
            reparam_pairs = []
        reparam_by_module = {
            module: layer_norm for module, layer_norm in reparam_pairs
        }

        self._reset_initialization_state()
        self._set_all_forward_modes("raw")

        leaf_targets = [
            (name, module)
            for name, module in self.model.named_modules()
            if isinstance(module, _LEAF_TYPES)
        ]
        attention_targets = [
            (name, module)
            for name, module in self.model.named_modules()
            if isinstance(module, Q.QAttention)
        ]

        try:
            for name, module in leaf_targets:
                self._calibrate_leaf(
                    name,
                    module,
                    reparam_by_module.get(module),
                )
            # Q/K/V and post-Softmax quantizers live in QAttention rather than
            # standalone MatMul wrappers, so calibrate them after the leaf
            # Linear modules have completed their immediate reparameterization.
            for name, module in attention_targets:
                self._calibrate_attention(name, module)
        except Exception:
            # Keep the graph in raw mode after a failure; this prevents a
            # partially initialized model from silently fake-quantizing.
            logger.exception("AdaLog raw module-wise calibration failed")
            raise

        self._finish_calibration()
        return {
            "samples": sum(x.shape[0] for x in self.calibration_inputs),
            "leaf_modules": len(leaf_targets),
            "attention_modules": len(attention_targets),
            "reparameterized_modules": len(reparam_pairs),
            "output_aware_fpcs": self.output_search.enabled,
        }
