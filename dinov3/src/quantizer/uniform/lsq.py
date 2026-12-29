import torch
import torch.nn as nn

from .. import QUANTIZER_REGISTRY
from ..module_quantization import _BaseQuantizer
import logging
logger = logging.getLogger('I2LP.Quantizer.LSQ')


#----------------------------------------------------------
# LSQ
#----------------------------------------------------------
@QUANTIZER_REGISTRY.register()
class LSQ_quantizer(_BaseQuantizer):
    def activation_params_set(self, num_bits, is_first_layer, bias,  qmode, **kwargs):
        if is_first_layer:
            self.Qn = 2 ** (num_bits - 1)
            self.Qp = 2 ** (num_bits - 1) - 1
            self.Qtype = "Symmetric"
        else:
            self.Qn = 0
            self.Qp = 2 ** (num_bits) - 1
            self.Qtype = "Asymmetric"
        self.scale = nn.Parameter(torch.tensor([0.0]*self.num_Qparms))
        self.is_weight = False

    def weight_params_set(self, num_bits, is_first_layer, bias, qmode, **kwargs):
        self.Qtype = "Symmetric"
        self.Qn = 2 ** (num_bits - 1)
        self.Qp = 2 ** (num_bits - 1) - 1
        self.scale = nn.Parameter(torch.tensor([0.0]*self.num_Qparms))
        self.is_weight = True

    def forward(self, x, num_elements, init_state=False):
        shape = x.size()
        scale = self.reshape_Qparams(self.scale, shape)
        Qbias = self.reshape_Qparams(self.Qbias, shape)

        y = LSQ_quantizer_diret_implementation.apply(x, scale, Qbias, self.Qn, self.Qp, num_elements, self.grad_scale_mode)
        assert not torch.isnan(y).any(), f"LSQ_quantizer: y has nan: ymin: {torch.min(y)}, ymax: {torch.max(y)}, xmin: {torch.min(x)}, xmax: {torch.max(x)}, scale: {torch.min(scale)}, {torch.max(scale)}, Qbias: {torch.min(Qbias)}, {torch.max(Qbias)}, size: {y.size()}, scale_size: {scale.size()}, Qbias_size: {Qbias.size()}"
        return y

    def set_init_scale_bias_to_Qparms(self):
        assert hasattr(self, 'init_scale')
        assert hasattr(self, 'init_Qbias')
        if self.qmode == "channel_wise":
            assert self.init_scale.size() == self.scale.size(), f"init_scale_size: {self.init_scale.size()}, scale_size: {self.scale.size()}"
        self.scale.data = self.init_scale.clone().detach()
        self.Qbias.data = self.init_Qbias.clone().detach()


class LSQ_quantizer_diret_implementation(torch.autograd.Function):
    @staticmethod
    def forward(self, x, scale, Qbias, Qn, Qp, num_elements, grad_scale_mode):
        Qn_on_device = torch.tensor([Qn], dtype=torch.float).to(x.device)
        Qp_on_device = torch.tensor([Qp], dtype=torch.float).to(x.device)
        assert torch.min(scale) > 0, f'size scale = {scale.size()}, size Qbias = {Qbias.size()}, scale = {torch.min(scale)}, Qbias={torch.min(Qbias)} {Qn_on_device}, {Qp_on_device}, x_size: {x.size()}, x_min: {torch.min(x)}, x_max: {torch.max(x)}'

        # gradient scaling
        if num_elements > 0:
            if grad_scale_mode == "10_fac":
                grad_scale = torch.tensor(10.0).to(x.device)
            elif grad_scale_mode == "LSQ_grad_scale":
                grad_scale = 1.0 / torch.sqrt(num_elements * Qp_on_device)
            else:
                grad_scale = torch.tensor(1.0).to(x.device)

        y  = (x - Qbias) / scale
        y  = torch.min(torch.max(y, -Qn_on_device), Qp_on_device)
        y = torch.round(y) * scale + Qbias

        self.save_for_backward(x, scale, Qbias, Qn_on_device, Qp_on_device, grad_scale)
        return y

    @staticmethod
    def backward(self, dLdy) :
        x, scale, Qbias, Qn_on_device, Qp_on_device, grad_scale = self.saved_tensors
        dim_list = [i for i, dim in enumerate(scale.size()) if dim == 1]

        flag_high = x > (Qp_on_device * scale + Qbias)
        flag_low = x < -(Qn_on_device * scale - Qbias)
        flag_middle = (~flag_high) & (~flag_low)

        dydx = torch.ones_like(x) * flag_middle

        d2  = - (x - Qbias) / scale * flag_middle
        d1 = torch.round(-d2)
        d = d1 + d2

        dyds_body = flag_middle * d
        dyds_upper = flag_high * Qp_on_device
        dyds_lower = flag_low *  (- Qn_on_device)
        dyds = dyds_body + dyds_upper + dyds_lower

        dLds = torch.zeros_like(scale)
        dLds = (dLdy * dyds).sum(dim=dim_list, keepdim=True) * grad_scale

        if Qbias.requires_grad:
            dydQbias = flag_high + flag_low
            dLdQbias = torch.zeros_like(Qbias)
            dLdQbias = (dLdy * dydQbias).sum(dim= dim_list, keepdim=True) * grad_scale
        else:
            dLdQbias = None

        assert not torch.isnan(dLdy).any(), f"dLdy has nan: {torch.min(dLdy)}, {torch.max(dLdy)}, size: {dLdy.size()}"
        assert not torch.isnan(dydx).any(), f"dydx has nan: {torch.min(dydx)}, {torch.max(dydx)}, dydx_size: {dydx.size()}"
        assert not torch.isnan(dyds).any(), f"dyds has nan: {torch.min(dyds)}, dyds_body: {torch.min(dyds_body)}, dyds_upper: {torch.min(dyds_upper)}, dyds_lower: {torch.min(dyds_lower)}, dyds_size: {dyds.size()}, s_size: {scale.size()}, dim_list: {dim_list}, scale: {torch.min(scale)}, {torch.max(scale)}, x: {torch.min(x)}, {torch.max(x)}, Qn: {Qn_on_device}, Qp: {Qp_on_device}"

        return dLdy * dydx, dLds, dLdQbias, None, None, None, None
