import torch
import torch.nn as nn

from .. import QUANTIZER_REGISTRY
from ..module_quantization import _BaseQuantizer


#----------------------------------------------------------
# nuLSQ (fastest version)
#----------------------------------------------------------
@QUANTIZER_REGISTRY.register()
class Positive_nuLSQ_quantizer(_BaseQuantizer):
    def activation_params_set(self, num_bits, is_first_layer, bias, qmode, **kwargs):
        self.Qn = 0
        self.Qp = 2 ** (num_bits) - 1
        self.scale = nn.Parameter(torch.tensor([0.0] * self.Qp))
        self.Qtype = "Asymmetric"
        self.is_weight = False

    def forward(self, x, num_elements, init_state, box_size=1024*256, counting_num = False):
        shape = x.size()
        y = _Positive_nuLSQ_fastest_quantizer.apply(x, self.scale, self.Qbias, self.Qn, self.Qp, num_elements, self.grad_scale_mode,  box_size, counting_num)
        return y

    def set_init_scale_bias_to_Qparms(self):
        assert hasattr(self, 'init_scale')
        assert hasattr(self, 'init_Qbias')
        if self.qmode == "channel_wise":
            assert self.init_scale.size() == self.scale.size(), f"init_scale_size: {self.init_scale.size()}, scale_size: {self.scale.size()}"
        if self.init_scale.size() == self.scale.size():
            self.scale.data = self.init_scale.clone().detach()
        else:
            self.scale.data = torch.full(self.scale.size(), self.init_scale.clone().detach(), device=self.scale.device)
        if self.init_Qbias.size() == self.Qbias.size():
            self.Qbias.data = self.init_Qbias.clone().detach()
        else:
            self.Qbias.data = torch.full(self.Qbias.size(), self.init_Qbias.clone().detach(), device=self.scale.device)


class _Positive_nuLSQ_fastest_quantizer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, Qbias, Qn, Qp, num_elements,  x_grad_scale_mode =None,  box_size=1024*256, counting_num = False):
        device = x.device
        Qn_on_device = torch.tensor([Qn], dtype=torch.float).to(x.device)
        Qp_on_device = torch.tensor([Qp], dtype=torch.float).to(x.device)
        num_levels = Qp + 1
        for s in scale:
            assert torch.min(s) >= 0, 'scale = {}, num_levels={}, num_elements={}, box_size={}, gradscale_mode ={}'\
            .format(scale, num_levels, num_elements, box_size, x_grad_scale_mode)


        if num_elements > 0:
            if x_grad_scale_mode == "LSQ_grad_scale" or x_grad_scale_mode == "nuLSQ_grad_scale":
                grad_scale = 1.0 / torch.sqrt(torch.tensor(num_elements * (num_levels - 1), dtype=torch.float))
            elif x_grad_scale_mode == "10fac_LSQ_grad_scale" or x_grad_scale_mode == "nuLSQ_grad_scale":
                grad_scale = 1.0 / (10 * torch.sqrt(torch.tensor(num_elements * (num_levels - 1), dtype=torch.float)))
            else:
                grad_scale = torch.tensor(1.0).to(x.device)

        cumsum_scale = torch.cumsum(scale, dim=0)

        idx1 = torch.searchsorted(cumsum_scale - scale / 2, x-Qbias)

        y = torch.cat([torch.tensor([0]).to(device), cumsum_scale])[idx1] + Qbias

        ctx.save_for_backward(x, scale, Qbias, grad_scale, cumsum_scale,  torch.tensor(box_size))

        return y

    @staticmethod
    def backward(ctx, dLdy):
        x, scale, Qbias, grad_scale, cumsum_scale, box_size = ctx.saved_tensors
        idx = torch.searchsorted(cumsum_scale        , x-Qbias)

        device = x.device

        flag_high = x > (scale.sum() + Qbias)
        flag_low = x < Qbias
        flag_outside = flag_high | flag_low
        dLdx = torch.where(flag_outside, torch.tensor(0, dtype=x.dtype, device=device), dLdy)

        shift_x = x - torch.cat([torch.tensor([0]).to(device), cumsum_scale])[idx] - Qbias
        dev_scale = (torch.cat([-1 / scale, torch.tensor([0]).to(device)])) [idx]
        d = shift_x * dev_scale

        rounded_d = d - torch.round(d)

        dyds_body = torch.where(flag_outside, torch.tensor(0, dtype=x.dtype, device=device), rounded_d)

        box_size = int(box_size) # magic parameter for parallelize scatter_add_

        num_levels = scale.numel() + 1
        N = int(box_size / num_levels)
        M_residual = int(x.numel() % box_size)
        M_parallel = x.numel() - M_residual

        idx1, idx2 = torch.split(idx.reshape(-1), (M_parallel, M_residual))
        val1, val2 = torch.split((dLdy * dyds_body).reshape(-1), (M_parallel, M_residual))

        dLds1 = torch.zeros((num_levels, N)).to(device)
        idx1 = idx1.view(-1, N)
        val1 = val1.view(-1, N)
        dLds1.scatter_add_(0, idx1, val1)
        dLds1 = dLds1.sum(1).view(-1)
        dLds1 = dLds1[:-1]

        dLds2 = torch.zeros(num_levels).to(device)
        if M_residual > 0:
            dLds2.scatter_add_(0, idx2, val2)
        dLds2 = dLds2[:-1]

        dLds = (dLds1 + dLds2) * grad_scale
        dLds += torch.where(flag_high, dLdy, torch.tensor(0, dtype=x.dtype, device = device)).sum().view(-1)*grad_scale

        if Qbias.requires_grad:
            dydQbias = flag_outside
            dLdQbias = torch.zeros_like(Qbias)
            dLdQbias = (dLdy * dydQbias).sum().view(-1) * grad_scale
        else:
            dLdQbias = None

        return dLdx, dLds, dLdQbias, None, None, None, None, None, None
