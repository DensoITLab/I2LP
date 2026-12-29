import os

import torch


def setup_ddp():
    global_rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.distributed.init_process_group(backend='nccl')
    torch.cuda.set_device(local_rank)
    return global_rank, local_rank


def parallel_reduce(*argv):
    tensor = torch.FloatTensor(argv).cuda()
    torch.distributed.all_reduce(tensor)
    ret = tensor
    return ret

def cleanup_process_group():
    torch.distributed.destroy_process_group()

def parallel_reduce_for_dict(loss_dict):
    for loss_name in loss_dict.keys():
        loss = loss_dict[loss_name]
        torch.distributed.all_reduce(loss)
        loss_dict[loss_name] = loss
    return loss_dict


def all_gather(x):
    world_size = int(os.environ['WORLD_SIZE'])
    x = x.contiguous()
    tensors = torch.cat([torch.zeros_like(x) for _ in range(world_size)])
    torch.distributed.all_gather_into_tensor(tensors, x)
    return tensors
