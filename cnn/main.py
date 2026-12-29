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


def warn_if_timm_resnet(model):
    if model.name == "resnet18.tv_in1k" and model.pre_trained and model.init_from is None:
        logger.warning(
            "Using timm pretrained weights for resnet18.tv_in1k. These initial weights differ "
            "from the TV-like checkpoint used in the paper. Selected bit widths and accuracy may differ."
        )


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

    cfg.freeze() # to immutable
    os.makedirs(cfg.path.save_path, exist_ok=True)
    # save this experiment's config
    exp_utils.write_experiment_params(cfg, os.path.join(cfg.path.save_path, cfg.model.name + '.yaml'))

    global_rank, local_rank = ddp_utils.setup_ddp() if cfg.ddp else 0

    engine.setup_logger(cfg.path.save_path, global_rank)
    warn_if_timm_resnet(cfg.model)
    engine.set_seed(cfg.seed, cfg.deterministic)

    logger.info("config:")
    logger.info(cfg)

    trainer = Trainer(cfg, local_rank, global_rank, QUANTIZER_REGISTRY, INITIALISER_REGISTRY)
    search_s = None
    if cfg.only_eval_FP32:
        trainer.run_test_fp32()
    else:
        trainer.setup_dataloader()
        if cfg.bit_selection:
            trainer.setup_scale_bias_dict()
        trainer.initialize()
        if cfg.quant.reparametrization == 'flextrick':
            trainer.multi_run_PTQ(mode=cfg.quant.reparametrization)
        if cfg.only_reestimate_BN == False:
            if cfg.bit_selection:
                trainer.switching_soft_mode(False)
                trainer.switching_bitselection_mode(True)
                if cfg.pre_experiment:
                    trainer.run_pre_experiment_for_bit_selection()
                else:
                    search_s = trainer.run_bit_selection(first_time=True)
                    trainer.switching_soft_mode(True)
            if cfg.reconstruction:
                trainer.multi_run_PTQ(mode='normal')
        if cfg.reconstruction and not cfg.model.bn_foldings:
            trainer.run_reestimate_BN(init_eval=cfg.only_reestimate_BN)

    if cfg.ddp:
        ddp_utils.cleanup_process_group()

    logger.info('finished')
    if search_s is not None:
        logger.info("Bit selection time: %.6f s", search_s)
