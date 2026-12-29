def write_experiment_params(cfg, file_path):
    with open(file_path, 'w') as f:
        f.write(cfg.dump())


def make_ex_name(cfg):
    return f"{cfg.model.name}_repq_bops{cfg.bitselection.resource_bit}_fl{cfg.bitselection.first_layer_resource_bit}_seed{cfg.seed}"
