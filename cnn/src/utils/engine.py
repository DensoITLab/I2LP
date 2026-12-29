import os
import sys
import random
import logging
logger = logging.getLogger('I2LP.utils.engine')
import argparse

import numpy.random
import torch


def set_seed(seed, deterministic=True):
    """Seed the RNGs and configure cuDNN without changing PyTorch's global determinism policy."""
    if seed < 0:
        return -1
    logger.info(f"Random Seed: {seed}")
    random.seed(seed)
    numpy.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def setup_logger(log_dir=None, rank=0, name="I2LP"):
    plain_formatter = logging.Formatter(
        '[%(asctime)s] %(name)s %(levelname)s: %(message)s', datefmt='%m/%d %H:%M:%S'
    )
    logger = logging.getLogger(name)
    logger.propagate = False
    logger.setLevel(logging.INFO)
    if rank == 0:
        s_handler = logging.StreamHandler(stream=sys.stdout)
        s_handler.setFormatter(plain_formatter)
        s_handler.setLevel(logging.INFO)
        logger.addHandler(s_handler)
    if log_dir is not None:
        os.makedirs(log_dir, exist_ok=True)
        f_handler = logging.FileHandler(os.path.join(log_dir, f'console{rank}.log'))
        f_handler.setFormatter(plain_formatter)
        f_handler.setLevel(logging.DEBUG)
        logger.addHandler(f_handler)


def default_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config-files', '-cf', nargs='*', default=None, type=str)
    parser.add_argument('--opts', nargs='*', default=None, type=str)
    return parser
