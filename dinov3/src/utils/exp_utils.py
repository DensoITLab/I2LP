def write_experiment_params(cfg, file_path):
    with open(file_path, 'w') as f:
        f.write(cfg.dump())
