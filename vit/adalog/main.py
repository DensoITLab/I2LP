#========================================================================
# import modules
#========================================================================

import os
import logging
logger = logging.getLogger('I2LP.main_for_PTQ')

from src.utils import (ddp_utils,
                       exp_utils,
                       engine)
from src.trainer import Trainer
from src import QUANTIZER_REGISTRY, INITIALISER_REGISTRY
from src import configs


if __name__ == '__main__':
    args = engine.default_args().parse_args()
    cfg = configs.get_config()
    if args.config_files is not None:
        configs.parse_yaml(cfg, args.config_files)
    if args.opts is not None:
        cfg.merge_from_list(args.opts)

    if cfg.path.save_path is None:
        ex_name = exp_utils.make_ex_name(cfg)
        cfg.path.save_path = os.path.join('log', cfg.dataset.name, ex_name)

    configs.validate_experiment(cfg)
    cfg.freeze()
    os.makedirs(cfg.path.save_path, exist_ok=True)
    # save this experiment's config
    exp_utils.write_experiment_params(cfg, os.path.join(cfg.path.save_path, cfg.model.name + '.yaml'))

    global_rank, local_rank = ddp_utils.setup_ddp() if cfg.ddp else (0, 0)

    engine.setup_logger(cfg.path.save_path, global_rank)
    engine.set_seed(cfg.seed, cfg.deterministic)

    logger.info("config:")
    logger.info(cfg)

    trainer = Trainer(cfg, local_rank, global_rank, QUANTIZER_REGISTRY, INITIALISER_REGISTRY)
    trainer.setup_dataloader()
    trainer.setup_adalog_candidate_banks()
    trainer.initialize()
    search_s = trainer.run_adalog_global_bit_selection()

    if cfg.ddp:
        ddp_utils.cleanup_process_group()

    logger.info('finished')
    if search_s is not None:
        logger.info("Bit selection time: %.6f s", search_s)
