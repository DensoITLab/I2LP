def write_experiment_params(cfg, file_path):
    with open(file_path, 'w') as f:
        f.write(cfg.dump())


def make_ex_name(cfg):
    return f"{cfg.model.name}_adalog_avg{cfg.bitselection.resource_bit}_seed{cfg.seed}"
