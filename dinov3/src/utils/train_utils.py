from contextlib import contextmanager
from time import perf_counter
from typing import Optional, Any, Tuple, Dict, List
import logging
logger = logging.getLogger('I2LP.trainer')

import torch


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
