import os


def make_file_name(bit, cfg):
    """Keep the original cache layout for joint W/A search with fixed endpoints."""
    bs, q = cfg.bitselection, cfg.quant
    return os.path.join(
        bs.scale_bias_save_path, bs.model_name,
        f"softmax_quantizer_{q.softmax_quantizer}", "var_wx", "fix_wx_fl_layer",
        f"calib{cfg.dataset.calib_size}_batch{cfg.dataset.batch_size}"
        f"_init{cfg.model.init_num}_augmentation_{bs.dataset_augmentation}"
        f"_x_initializer_{q.x_initializer_search_mode}_w_initializer_{q.w_initializer_search_mode}",
        f"scale_bias_{bit}bit_seed{cfg.seed}.pkl",
    )
