from fvcore.common.config import CfgNode as CN

_bitselection_cfg = CN()
_bitselection_cfg.strategy = "adalog_global"
_bitselection_cfg.model_name = None
_bitselection_cfg.scale_bias_save_path = "./scale_bias_files"
_bitselection_cfg.dataset_augmentation = False
_bitselection_cfg.adalog_attention_groups = "lampq"
_bitselection_cfg.adalog_final_raw_calibration = True

_bitselection_cfg.resource_method = "memory"
_bitselection_cfg.resource_bit = 4
_bitselection_cfg.resource_constraint = None
_bitselection_cfg.init_bit = 4
_bitselection_cfg.bit_list = [2, 3, 4, 5, 6, 7, 8]
_bitselection_cfg.sweep_list = [2, 4, 8, 16, 32]
_bitselection_cfg.max_epochs_for_bit_selection = 10
_bitselection_cfg.eps = 0
_bitselection_cfg.update_scale = False

_bitselection_cfg.var_x = True
_bitselection_cfg.var_w = True
_bitselection_cfg.w_fix_first_last_layer = True
_bitselection_cfg.x_fix_first_last_layer = True
