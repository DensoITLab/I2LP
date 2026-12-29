import torch
import torch.nn as nn

from .. import QUANTIZER_REGISTRY
from ..module_quantization import _BaseQuantizer
import logging
logger = logging.getLogger('I2LP.Quantizer.Adaround')


#----------------------------------------------------------
#
#----------------------------------------------------------
@QUANTIZER_REGISTRY.register()
class Adaround_quantizer(_BaseQuantizer):
    def activation_params_set(self, num_bits, is_first_layer, bias,  qmode, **kwargs):
        if is_first_layer:
            self.Qn = 2 ** (num_bits - 1)
            self.Qp = 2 ** (num_bits - 1) - 1
            self.Qtype = "Symmetric"
        else:
            self.Qn = 0
            self.Qp = 2 ** (num_bits) - 1
            self.Qtype = "Asymmetric"
        self.register_buffer('scale', torch.tensor([0.0]*self.num_Qparms, dtype=torch.float))
        if bias:
            del self.Qbias
            self.register_buffer('Qbias', torch.tensor([0.0]*self.num_Qparms, dtype=torch.float))
        self.gamma, self.zeta = -0.1, 1.1
        self.is_weight = False
        self.soft_mode = True
        self.v = None
        self.num_bits = num_bits
        self.bitselection_mode = False
        self.idx_list = None

    def weight_params_set(self, num_bits, is_first_layer, bias, qmode, **kwargs):
        self.Qtype = "Symmetric"
        self.Qn = 2 ** (num_bits - 1)
        self.Qp = 2 ** (num_bits - 1) - 1
        self.register_buffer('scale', torch.tensor([0.0]*self.num_Qparms, dtype=torch.float))
        if bias:
            del self.Qbias
            self.register_buffer('Qbias', torch.tensor([0.0]*self.num_Qparms, dtype=torch.float))
        self.gamma, self.zeta = -0.1, 1.1
        self.is_weight = True
        self.soft_mode = True
        self.v = None
        self.num_bits = num_bits
        self.bitselection_mode = False
        self.idx_list = None

    def get_sigmoid(self):
        return _rectified_sigmoid(self.v, self.zeta, self.gamma)

    def forward(self, x, num_elements, init_state=False):
        shape = x.size()
        scale = self.reshape_Qparams(self.scale, shape)
        Qbias = self.reshape_Qparams(self.Qbias, shape)
        if not init_state or self.bitselection_mode:
            rest = (x - Qbias)/scale -  torch.floor((x-Qbias) / scale)
            self.v = nn.Parameter(-(torch.log((self.zeta - self.gamma) / (rest - self.gamma) - 1)).clone().detach())

        y = _Adaround_quantizer(x, self.v, scale, Qbias, self.Qn, self.Qp, self.zeta, self.gamma, num_elements, init_state, self.soft_mode)

        assert not torch.isnan(y).any(), f"Adaround_quantizer: y has nan: ymin: {torch.min(y)}, ymax: {torch.max(y)}, xmin: {torch.min(x)}, xmax: {torch.max(x)}, scale: {torch.min(scale)}, {torch.max(scale)}, Qbias: {torch.min(Qbias)}, {torch.max(Qbias)}, size: {y.size()}, scale_size: {scale.size()}, Qbias_size: {Qbias.size()}"
        return y

    def set_init_scale_bias_to_Qparms(self):
        assert hasattr(self, 'init_scale')
        assert hasattr(self, 'init_Qbias')
        if self.qmode == "channel_wise":
            assert self.init_scale.size() == self.scale.size(), f"init_scale_size: {self.init_scale.size()}, scale_size: {self.scale.size()}"
        self.scale.data = self.init_scale.clone().detach()
        self.Qbias.data = self.init_Qbias.clone().detach()

def _Adaround_quantizer(x, v, scale, Qbias, Qn, Qp, zeta, gamma, num_elements, init_state, soft_mode=True, after_update_weight_mode=False):
    Qn_on_device = torch.tensor([Qn], dtype=torch.float).to(x.device)
    Qp_on_device = torch.tensor([Qp], dtype=torch.float).to(x.device)
    assert torch.min(scale) > 0, f'scale = {torch.min(scale)}, {Qn_on_device}, {Qp_on_device}, x_min: {torch.min(x)}, x_max: {torch.max(x)}'

    x_floor  = torch.floor((x-Qbias) / scale)
    if soft_mode:
        x_floor += _rectified_sigmoid(v, zeta, gamma)
    else:
        x_floor += (v >= 0).float()
        x  = (x-Qbias) / scale
        x  = torch.min(torch.max(x, -Qn_on_device), Qp_on_device)
        x_floor = (x_floor - x).detach() + x
    y = torch.min(torch.max(x_floor, -Qn_on_device), Qp_on_device)*scale + Qbias

    return  y

def _rectified_sigmoid(v, zeta, gamma):
    return ((zeta - gamma) * torch.sigmoid(v) + gamma).clamp(0, 1)