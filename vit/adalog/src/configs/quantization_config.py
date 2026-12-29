from fvcore.common.config import CfgNode as CN

_quant_cfg = CN()
_quant_cfg.act_quant_place: str = 'front' # quantization place for act: front/back
_quant_cfg.calibration_mode: str = 'adalog_raw'
_quant_cfg.reparametrization: str = 'RepQtrick'
_quant_cfg.w_grad_scale_mode: str = 'LSQ_grad_scale' # gradient scaling for weight
_quant_cfg.x_grad_scale_mode: str = 'LSQ_grad_scale' # gradient scaling for act
_quant_cfg.w_qmode: str = 'layer_wise' # layerwise/channelwise
_quant_cfg.x_qmode: str = 'layer_wise'# layerwise/channelwise
# Optional granularity override used only for Q/K/V tensors shaped
# [B, num_heads, N, C]. None preserves the legacy x_qmode behavior.
_quant_cfg.attention_qkv_qmode: str = None # None/layer_wise/head_wise
_quant_cfg.w_quantizer: str = 'LSQ_quantizer'
_quant_cfg.x_quantizer: str = 'LSQ_quantizer'
_quant_cfg.softmax_quantizer: str = None # quantizer for softmax in Attention
_quant_cfg.w_bias: bool = False
_quant_cfg.x_bias: bool = False
_quant_cfg.w_initializer: str = None
_quant_cfg.x_initializer: str = None
_quant_cfg.softmax_initializer: str = None # output initializer for softmax in Attention
_quant_cfg.x_initializer_act: str = None
_quant_cfg.w_initializer_search_mode: str = 'rough' # search mode for weight initializer: rough/fine
_quant_cfg.x_initializer_search_mode: str = 'rough' # search mode for act initializer: rough/fine
# Candidate selection objective for raw, module-wise AdaLog calibration.
# ``input_mse`` preserves the existing initializer-only path.
# ``output_mse_fpcs`` reconstructs each Linear/Attention MatMul output using
# the official AdaLog-style Fast Progressive Combining Search.
_quant_cfg.w_initializer_candidate_selection: str = 'input_mse'
_quant_cfg.x_initializer_candidate_selection: str = 'input_mse'
_quant_cfg.adalog_eq_n: int = 128
_quant_cfg.adalog_search_rounds: int = 3
_quant_cfg.adalog_fpcs_steps: int = 6
_quant_cfg.adalog_fpcs_width: int = 16
_quant_cfg.adalog_parallel_candidates: int = 8
_quant_cfg.adalog_calibration_batch_size: int = 32
_quant_cfg.adalog_post_gelu_base_candidates: int = 8
_quant_cfg.adalog_post_gelu_scale_candidates: int = 16
_quant_cfg.adalog_post_gelu_fpcs_width: int = 32
_quant_cfg.w_first_last_quantizer: str = 'LSQ_quantizer'
_quant_cfg.x_first_last_quantizer: str = None
_quant_cfg.w_first_last_initializer: str = None
_quant_cfg.x_first_last_initializer: str = None
_quant_cfg.w_first_last_grad_scale_mode: str = 'LSQ_grad_scale'
_quant_cfg.x_first_last_grad_scale_mode: str = 'LSQ_grad_scale'
_quant_cfg.w_first_last_qmode: str = 'layer_wise' # layerwise/channelwise
_quant_cfg.x_first_last_qmode: str = 'layer_wise'# layerwise/channelwise
_quant_cfg.first_x_bits: int = 8
_quant_cfg.first_w_bits: int = 8
_quant_cfg.last_x_bits: int = 8
_quant_cfg.last_w_bits: int = 8
_quant_cfg.w_first_bias: bool = False
_quant_cfg.x_first_bias: bool = False
_quant_cfg.w_last_bias: bool = False
_quant_cfg.x_last_bias: bool = False
_quant_cfg.weight_norm: str = None # standarization of weight: WN/LWN/None
_quant_cfg.specific_w_quantizer: str = None
_quant_cfg.specific_x_quantizer: str = None
_quant_cfg.specific_w_qmode: str = 'layer_wise'
_quant_cfg.specific_x_qmode: str = 'layer_wise'
_quant_cfg.specific_w_grad_scale_mode: str = None
_quant_cfg.specific_x_grad_scale_mode: str = None
_quant_cfg.specific_w_initializer: str = None
_quant_cfg.specific_x_initializer: str = None
_quant_cfg.specific_w_bias: bool = False
_quant_cfg.specific_x_bias: bool = False
