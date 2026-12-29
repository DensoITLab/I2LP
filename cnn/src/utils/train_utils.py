from contextlib import contextmanager
from time import perf_counter
from typing import Optional, Any, Tuple, Dict, List, Iterable
import logging
logger = logging.getLogger('I2LP.trainer')
import itertools

import tqdm
import torch
import torch.nn as nn

from fvcore.nn.precise_bn import get_bn_modules, _PopulationVarianceEstimator

from ..quantizer.uniform import Adaround_quantizer


def synchronized_time(device):
    # Charge queued CUDA work to the phase that launched it.
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


class BitSelectionTimer:
    """Measure the search loop, excluding only held-out accuracy checks."""

    def __init__(self, device):
        self.device = torch.device(device)
        self.val_test_s = 0.0
        self.val_test_calls = 0
        self.started = synchronized_time(self.device)

    @contextmanager
    def exclude_evaluation(self):
        start = synchronized_time(self.device)
        try:
            # Creating a validation loader iterator consumes a CPU seed. Keep
            # optional checks from changing later sampling (including QDrop).
            with torch.random.fork_rng(devices=[]):
                yield
        finally:
            self.val_test_s += synchronized_time(self.device) - start
            self.val_test_calls += 1

    def log(self, logger):
        wall_s = synchronized_time(self.device) - self.started
        search_s = wall_s - self.val_test_s
        logger.info(
            "Bit selection timing: wall_s=%.6f val_test_s=%.6f search_s=%.6f val_test_calls=%d",
            wall_s, self.val_test_s, search_s, self.val_test_calls,
        )
        return search_s


def load_ckp(checkpoint_fpath, model, optimizer = None, scheduler = None):
    checkpoint = torch.load(checkpoint_fpath)
    epoch = checkpoint['epoch']
    model.load_state_dict(checkpoint['state_dict'])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer'])
    if scheduler is not None:
        scheduler.load_state_dict(checkpoint['scheduler'])

    return epoch, model, optimizer, scheduler


def save_ckp(net, lr_scheduler, optimizer, epoch, ddp, filename='ckpt_best.pth'):
    if ddp:
        saved_net = net.module
    else:
        saved_net = net
    state = {'epoch': epoch + 1,
             'state_dict': saved_net.state_dict(),
             'optimizer': optimizer.state_dict() if optimizer is not None else None,
             'scheduler' : lr_scheduler.state_dict() if lr_scheduler is not None else None}
    torch.save(state, filename)


def correct(output: torch.Tensor, target: torch.Tensor, topk: Tuple[int]=(1,)) -> List[float]:
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).sum(0)
            res.append(correct_k.item())
        return res


def reset_BN_statistics(model):
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d) or isinstance(m, torch.nn.modules.batchnorm.SyncBatchNorm):
            logger.info(f"Resetting BN statistics for {m}")
            m.running_mean.zero_()
            m.running_var.fill_(1)


def set_bn_reestimate_mode(model):
    for m in model.modules():
        if isinstance(m, Adaround_quantizer):
            m.soft_mode = False


@torch.no_grad()
def update_bn_stats(
    model: nn.Module,
    data_loader: Iterable[Any],
    num_iters: int = 200,
    progress: Optional[str] = None,
) -> None:
    """
    Recompute and update the batch norm stats to make them more precise. During
    training both BN stats and the weight are changing after every iteration, so
    the running average can not precisely reflect the actual stats of the
    current model.
    In this function, the BN stats are recomputed with fixed weights, to make
    the running average more precise. Specifically, it computes the true average
    of per-batch mean/variance instead of the running average.
    See Sec. 3 of the paper "Rethinking Batch in BatchNorm" for details.

    Args:
        model (nn.Module): the model whose bn stats will be recomputed.

            Note that:

            1. This function will not alter the training mode of the given model.
               Users are responsible for setting the layers that needs
               precise-BN to training mode, prior to calling this function.

            2. Be careful if your models contain other stateful layers in
               addition to BN, i.e. layers whose state can change in forward
               iterations.  This function will alter their state. If you wish
               them unchanged, you need to either pass in a submodule without
               those layers, or backup the states.
        data_loader (iterator): an iterator. Produce data as inputs to the model.
        num_iters (int): number of iterations to compute the stats.
        progress: None or "tqdm". If set, use tqdm to report the progress.
    """
    bn_layers = get_bn_modules(model)

    if len(bn_layers) == 0:
        return
    logger.info(f"Computing precise BN statistics for {len(bn_layers)} BN layers ...")

    # In order to make the running stats only reflect the current batch, the
    # momentum is disabled.
    # bn.running_mean = (1 - momentum) * bn.running_mean + momentum * batch_mean
    # Setting the momentum to 1.0 to compute the stats without momentum.
    momentum_actual = [bn.momentum for bn in bn_layers]
    for bn in bn_layers:
        bn.momentum = 1.0

    batch_size_per_bn_layer: Dict[nn.Module, int] = {}

    def get_bn_batch_size_hook(
        module: nn.Module, input: Tuple[torch.Tensor]
    ) -> Tuple[torch.Tensor]:
        assert (
            module not in batch_size_per_bn_layer
        ), "Some BN layers are reused. This is not supported and probably not desired."
        x = input[0]
        assert isinstance(
            x, torch.Tensor
        ), f"BN layer should take tensor as input. Got {input}"
        # consider spatial dimensions as batch as well
        batch_size = x.numel() // x.shape[1]
        batch_size_per_bn_layer[module] = batch_size
        return (x,)

    hooks_to_remove = [
        bn.register_forward_pre_hook(get_bn_batch_size_hook) for bn in bn_layers
    ]

    estimators = [
        _PopulationVarianceEstimator(bn.running_mean, bn.running_var)
        for bn in bn_layers
    ]

    ind = -1
    for inputs, labels in tqdm.tqdm(
        itertools.islice(data_loader, num_iters),
        total=num_iters,
        disable=progress != "tqdm",
    ):
        ind += 1
        batch_size_per_bn_layer.clear()
        model(inputs.cuda())

        for i, bn in enumerate(bn_layers):
            # Accumulates the bn stats.
            batch_size = batch_size_per_bn_layer.get(bn, None)
            if batch_size is None:
                continue  # the layer was unused in this forward
            estimators[i].update(bn.running_mean, bn.running_var, batch_size)
    assert ind == num_iters - 1, (
        "update_bn_stats is meant to run for {} iterations, "
        "but the dataloader stops at {} iterations.".format(num_iters, ind)
    )

    for i, bn in enumerate(bn_layers):
        # Sets the precise bn stats.
        bn.running_mean = estimators[i].pop_mean
        bn.running_var = estimators[i].pop_var
        bn.momentum = momentum_actual[i]
    for hook in hooks_to_remove:
        hook.remove()


class AvgMeter:
    def __init__(self, ema_coef: float=0.9) -> None:
        self.ema_coef = ema_coef
        self.reset()

    def add(self, params: Dict[str, Any], ignores: List[str]=(), num_batch: int=1, prefix: str = '') -> None:
        for k, v in params.items():
            if k in ignores:
                continue
            if isinstance(v, dict):
                self.add(v, ignores, prefix+k+'/')
                continue
            if isinstance(v, torch.Tensor):
                v = v.item()
            if k in self.ema_params.keys():
                self.ema_params[prefix+k] -= (1 - self.ema_coef) * (self.ema_params[prefix+k] - v)
                self.counter[prefix+k] += num_batch
            else:
                self.ema_params[prefix+k] = v
                self.counter[prefix+k] = num_batch
            if k in self.sum_params.keys():
                self.sum_params[prefix+k] += v * num_batch
            else:
                self.sum_params[prefix+k] = v * num_batch

    def state(self,
             keys: Optional[List[str]]=None,
             ignore_keys: List[str]=[]) -> Dict[str, float]:
        state = {}
        if keys is None:
            keys = self.ema_params.keys()
        for k, v in self.ema_params.items():
            if k in ignore_keys:
                continue
            if k in keys:
                state[k] = v
        return state

    def avg_state(self,
                  keys: Optional[List[str]]=None,
                  ignore_keys: List[str]=[],
                  reset_state: bool=True) -> Dict[str, float]:
        state = {}
        if keys is None:
            keys = self.sum_params.keys()
        for k, v in self.sum_params.items():
            if k in ignore_keys or self.counter[k] == 0:
                continue
            if k in keys:
                state[k] = v/self.counter[k]
                if reset_state:
                    self.counter[k] = 0
                    self.sum_params[k] = 0
        return state

    def state_txt(self,
                  header: str="",
                  footer: str="",
                  keys: List[str]=None,
                  ignore_keys: Optional[List[str]]=[]) -> str:
        state_dict = self.state(keys, ignore_keys)
        return self.state_to_txt(state_dict, header, footer)

    def avg_state_txt(self,
                      header: str="",
                      footer: str="",
                      keys: List[str]=None,
                      ignore_keys: Optional[List[str]]=[],
                      reset_state: bool=True) -> str:
        self.state_dict = self.avg_state(keys, ignore_keys, reset_state)
        return self.state_to_txt(self.state_dict, header, footer, prefix='avg. ')

    def state_to_txt(self, state_dict, header: str="", footer: str="", prefix: str=""):
        state = header
        for k, v in state_dict.items():
            state += f" {prefix}{k} {v} |"
        state += " " + footer
        return state

    def reset(self) -> None:
        self.ema_params = {}
        self.sum_params = {}
        self.counter = {}
