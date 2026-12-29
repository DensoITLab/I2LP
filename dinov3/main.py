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


def validate_preset(cfg):
    if not cfg.path.save_path:
        raise ValueError("Use scripts/run_i2lp.bash to set the output directory.")
    if not cfg.ddp or cfg.dataset.name != "imagenet":
        raise ValueError("The Table 4 launcher requires ImageNet and torch.distributed.run.")
    if (cfg.reconstruction or cfg.pre_experiment or cfg.only_eval_FP32 or cfg.only_reestimate_BN
            or cfg.bitselection.recloss_opt or cfg.bitselection.recloss_opt_first_epoch
            or cfg.bitselection.selection_metric != "loss" or cfg.eval.protocol != "classification"):
        raise ValueError("Select a Table 4 linear probe, U6 or I2LP preset.")


if __name__ == '__main__':
    args = engine.default_args().parse_args()
    cfg = configs.get_config()
    if args.config_files is not None:
        configs.parse_yaml(cfg, args.config_files)
    if args.opts is not None:
        cfg.merge_from_list(args.opts)

    validate_preset(cfg)
    cfg.freeze() # to immutable
    os.makedirs(cfg.path.save_path, exist_ok=True)
    # save this experiment's config
    exp_utils.write_experiment_params(cfg, os.path.join(cfg.path.save_path, cfg.model.name + '.yaml'))

    global_rank, local_rank = ddp_utils.setup_ddp()

    engine.setup_logger(cfg.path.save_path, global_rank)
    engine.set_seed(cfg.seed, cfg.deterministic)

    logger.info("config:")
    logger.info(cfg)

    trainer = Trainer(cfg, local_rank, global_rank, QUANTIZER_REGISTRY, INITIALISER_REGISTRY)
    trainer.setup_dataloader()
    search_s = None
    if cfg.fp32_head.enabled:
        trainer.run_train_fp32_head_only()
    else:
        if cfg.bit_selection:
            trainer.setup_scale_bias_dict()
        trainer.initialize()
        if cfg.bit_selection:
            trainer.switching_bitselection_mode(True)
            search_s = trainer.run_bit_selection(first_time=True)

    ddp_utils.cleanup_process_group()
    logger.info('finished')
    if search_s is not None:
        logger.info("Bit selection time: %.6f s", search_s)
