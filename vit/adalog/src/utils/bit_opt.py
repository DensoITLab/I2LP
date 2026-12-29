"""Compatibility helpers for AdaLog quantizer state."""


def _load_adalog_state(quantizer, state, prefix):
    key = f"{prefix}_adalog_q"
    if not hasattr(quantizer, "q"):
        return
    if key in state:
        quantizer.q.copy_(state[key])
    else:
        # Old scale caches do not contain q.  Use the AdaLog reference base
        # instead of accidentally carrying q over from a different bit width.
        quantizer.q.fill_(getattr(quantizer, "default_q", 37))
    if hasattr(quantizer, "q_initialized"):
        quantizer.q_initialized.fill_(True)

def _save_adalog_state(quantizer, state, prefix):
    if hasattr(quantizer, "q"):
        state[f"{prefix}_adalog_q"] = quantizer.q.detach().clone()

def _copy_current_quantizer_to_init(quantizer):
    if hasattr(quantizer, "set_init_from_current"):
        quantizer.set_init_from_current()
        if hasattr(quantizer, "reset_adaptive_state"):
            quantizer.reset_adaptive_state()
        return

    scale = quantizer.scale.detach()
    bias = quantizer.Qbias.detach()
    if quantizer.init_scale is None or quantizer.init_scale.shape != scale.shape:
        quantizer.init_scale = scale.clone()
    else:
        quantizer.init_scale.copy_(scale)
    if quantizer.init_Qbias is None or quantizer.init_Qbias.shape != bias.shape:
        quantizer.init_Qbias = bias.clone()
    else:
        quantizer.init_Qbias.copy_(bias)
