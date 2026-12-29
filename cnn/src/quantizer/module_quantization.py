
##########################################################################
# * Implementation of Quantization module
# * Denso IT Laboratory, Inc.
##########################################################################
from abc import ABCMeta, abstractmethod
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
logger = logging.getLogger('I2LP.Quantizer')

from fvcore.common.registry import Registry

QUANTIZER_REGISTRY = Registry('Quantizer')


class _BaseQuantizer(nn.Module):
    def __init__(self, num_bits, mode, grad_scale_mode=None, is_first_layer=False, bias = False, qmode='layer_wise', **kwargs):
        super().__init__()
        self.mode = mode
        self.grad_scale_mode = grad_scale_mode
        self.is_first_layer = is_first_layer
        self.init_scale = None
        self.init_Qbias = None
        self.bias = bias
        self.qmode = qmode
        self.num_bits = num_bits
        self.params_set(num_bits, mode, is_first_layer, bias, qmode, **kwargs)

    @property
    def _is_ddp(self):
        return 'WORLD_SIZE' in os.environ and int(os.environ['WORLD_SIZE']) > 1

    def forward(self, x, num_elements, init_state=False):
        pass

    def set_init_scale(self, value):
        self.init_scale = value

    def set_init_Qbias(self, value):
        self.init_Qbias = value

    def activation_params_set(self, num_bits, is_first_layer, bias, qmode, **kwargs):
        raise NotImplementedError('Not applicable for activation')

    def weight_params_set(self, num_bits, is_first_layer, bias, qmode, **kwargs):
        raise NotImplementedError('Not applicable for weight')

    def params_set(self, num_bits, mode, is_first_layer, bias, qmode, **kwargs):
        self.is_weight = None
        self.bias = bias
        if 'layer_type' in kwargs:
            self.layer_type = kwargs['layer_type']
        else:
            self.layer_type = None
        if qmode == 'layer_wise':
            self.num_Qparms = 1
        elif qmode == 'channel_wise':
            self.num_Qparms = kwargs['num_features']
            assert self.num_Qparms is not None
        if bias:
            self.Qbias = nn.Parameter(torch.tensor([0.0]*self.num_Qparms))
        else:
            self.register_buffer('Qbias', torch.tensor([0.0]*self.num_Qparms))
        if mode == 'activation':
            self.activation_params_set(num_bits, is_first_layer, bias,  qmode, **kwargs)
        elif mode == 'weight':
            self.weight_params_set(num_bits, is_first_layer, bias,  qmode, **kwargs)
        else:
            raise ValueError

    def reshape_Qparams(self, Qparm, shape):
        if self.qmode == 'layer_wise':
            return Qparm
        elif self.qmode == 'channel_wise':
            if self.is_weight:
                for i in range(len(shape)-1):
                    Qparm = Qparm.unsqueeze(-1)
            elif self.is_weight is False:
                if self.layer_type == 'Linear':
                    for i in range(len(shape)-1):
                        Qparm = Qparm.unsqueeze(0)
                elif self.layer_type == 'Conv2d':
                    Qparm = Qparm.unsqueeze(-1).unsqueeze(-1).unsqueeze(0)
            return Qparm

    def set_dim(self, shape):
        dim_list = list(range(len(shape)))
        if self.qmode == 'channel_wise':
            if self.is_weight is False:
                if self.layer_type == 'Linear':
                    dim_list = dim_list[:-1]
                elif self.layer_type == 'Conv2d':
                    dim_list.pop(1)
            elif self.is_weight:
                dim_list = dim_list[1:]
            else:
                raise ValueError
        return dim_list

    def set_init_scale_bias_to_Qparms(self):
        assert self.init_scale is not None
        assert self.init_Qbias is not None
        dev = self.init_scale.device
        Qp_on_device = torch.tensor([self.Qp], dtype=torch.float).to(dev)
        self.threshold.data = self.init_scale.clone().detach() * Qp_on_device
        self.Qbias.data = self.init_Qbias.clone().detach()

    def __repr__(self):
            return (f"{self.__class__.__name__}(num_bits={self.num_bits}, Qn={self.Qn}, "
                    f"Qp={self.Qp}, grad_scale_mode={self.grad_scale_mode}, "
                    f"qmode={self.qmode}, Qtype={self.Qtype}, bias={self.bias})")

class QModule(metaclass=ABCMeta):
    def __init__(self,
                 x_num_bits,
                 w_num_bits,
                 x_grad_scale_mode,
                 w_grad_scale_mode,
                 weight_norm,
                 first_layer,
                 w_quantizer,
                 x_quantizer,
                 w_initializer,
                 x_initializer,
                 x_initializer_act,
                 w_initializer_search_mode,
                 x_initializer_search_mode,
                 w_bias,
                 x_bias,
                 w_qmode,
                 x_qmode,
                 act_quant_place,
                 reparm_trick) -> None:
        self.x_num_bits = x_num_bits
        self.w_num_bits = w_num_bits
        self.x_bias = x_bias
        self.w_bias = w_bias
        self.weight_norm = weight_norm
        self.first_layer = first_layer
        self.reparm_trick = reparm_trick
        if w_qmode == 'layer_wise':
            self.w_quantizer = w_quantizer(w_num_bits, "weight", w_grad_scale_mode, first_layer, w_bias, w_qmode) if w_quantizer != None else None
        if x_qmode == 'layer_wise':
            self.x_quantizer = x_quantizer(x_num_bits, "activation", x_grad_scale_mode, first_layer, x_bias, x_qmode) if x_quantizer != None else None
        if act_quant_place not in ['front', 'back']:
            raise ValueError(f"act_quant_place must be 'front' or 'back', but got {act_quant_place}")
        self.act_quant_place = act_quant_place
        self.w_initializer = w_initializer
        self.x_initializer = x_initializer
        self.x_initializer_act = x_initializer_act
        self.w_initializer_search_mode = w_initializer_search_mode
        self.x_initializer_search_mode = x_initializer_search_mode
        self.register_buffer('x_init_state', torch.tensor(False))
        self.register_buffer('w_init_state', torch.tensor(False))

    @abstractmethod
    def _forward(self, input, weight, bias):
        pass

    @property
    def _is_ddp(self):
        return 'WORLD_SIZE' in os.environ and int(os.environ['WORLD_SIZE']) > 1

    def get_normalized_weight(self):
        if self.weight_norm in [ "LWNplus_c", "LWN_c"]:
            shape = self.weight.size()
            dim_list = list(range(len(shape)))[1:]
            std = self.weight.std(dim=dim_list, keepdim=True)
            mean = self.weight.mean(dim=dim_list, keepdim=True)
        elif self.weight_norm in [ "LWN_cstd"]:
            shape = self.weight.size()
            dim_list = list(range(len(shape)))[1:]
            std = self.weight.std(dim=dim_list, keepdim=True)
            mean = self.weight.mean()
        else:
            std = self.weight.std()
            mean = self.weight.mean()
        weight = self.weight.add(-mean).div(std)


        return weight, mean, std

    def initialize_x(self, input, weight=None, bias=None):
        x_candidate_selection = getattr(self, "x_initializer_candidate_selection", "input_mse")
        w_candidate_selection = getattr(self, "w_initializer_candidate_selection", "input_mse")
        can_use_fp_output_mse = (
            x_candidate_selection == "fp_output_mse"
            and self.act_quant_place == 'front'
            and getattr(self, "layer_type", None) == "Linear"
            and weight is not None
            and self.x_quantizer is not None
            and self.x_initializer is not None
            and getattr(self, "weight_norm", None) is None
            and getattr(self.x_initializer, "__name__", "") == "uniMSE_initializer"
            and getattr(self, "fp_init_input_cache", None) is not None
            and getattr(self, "fp_init_output_cache", None) is not None
        )
        can_use_joint_output_mse = (
            x_candidate_selection == "joint_output_mse"
            and w_candidate_selection == "joint_output_mse"
            and self.act_quant_place == 'front'
            and getattr(self, "layer_type", None) == "Linear"
            and weight is not None
            and self.x_quantizer is not None
            and self.w_quantizer is not None
            and self.x_initializer is not None
            and self.w_initializer is not None
            and getattr(self, "weight_norm", None) is None
            and getattr(self.x_initializer, "__name__", "") == "uniMSE_initializer"
            and getattr(self.w_initializer, "__name__", "") == "uniMSE_initializer"
        )

        if can_use_fp_output_mse:
            self.x_initializer(
                input,
                self.x_quantizer,
                self._is_ddp,
                self.x_bias,
                activation=self.x_initializer_act,
                mode=self.x_initializer_search_mode,
                candidate_selection=x_candidate_selection,
                linear_weight=weight,
                linear_bias=bias,
                fp_input_cache=self.fp_init_input_cache,
                fp_output_cache=self.fp_init_output_cache,
            )
            self.x_quantizer.set_init_scale_bias_to_Qparms()
            return False

        if can_use_joint_output_mse:
            result = self.x_initializer(
                input,
                self.x_quantizer,
                self._is_ddp,
                self.x_bias,
                activation=self.x_initializer_act,
                mode=self.x_initializer_search_mode,
                candidate_selection=x_candidate_selection,
                paired_tensor=weight,
                paired_quantizer=self.w_quantizer,
                paired_bias=self.w_bias,
                paired_mode=self.w_initializer_search_mode,
                paired_init_state=bool(self.w_init_state.item()),
                linear_bias=bias,
            )
            self.x_quantizer.set_init_scale_bias_to_Qparms()
            paired_initialized = isinstance(result, dict) and result.get("paired_quantizer_initialized", False)
            paired_updated = isinstance(result, dict) and result.get("paired_quantizer_updated", paired_initialized)
            if paired_initialized:
                if paired_updated:
                    self.w_quantizer.set_init_scale_bias_to_Qparms()
                return True

        self.x_initializer(input, self.x_quantizer, self._is_ddp, self.x_bias, activation=self.x_initializer_act, mode=self.x_initializer_search_mode)
        self.x_quantizer.set_init_scale_bias_to_Qparms()
        return False

    def initialize_w(self, weight):
        self.w_initializer(weight, self.w_quantizer, self._is_ddp,  self.w_bias, mode=self.w_initializer_search_mode)
        self.w_quantizer.set_init_scale_bias_to_Qparms()

    def quantize_x(self, input):
        return self.x_quantizer(input, input.shape[1], self.x_init_state)

    def quantize_w(self, weight):
        return self.w_quantizer(weight, weight.numel(), self.w_init_state)

    def _forward_common(self, input):
        if self.weight_norm in ["WN", "LWN", "LWNplus", "LWNplus_c", "LWN_c", "LWN_cstd"]:
            weight, mu, std = self.get_normalized_weight()
        else:
            weight = self.weight
        bias = self.bias if self.bias is not None else None
        if self.reparm_trick == 'flextrick':
            weight = weight * self.alpha_reparam
            bias = self.bias - weight @ self.beta_reparam
            input = (input + self.beta_reparam) / self.alpha_reparam
        joint_w_init_done = False
        if self.act_quant_place == 'front':
            if not self.x_init_state:
                if self.x_quantizer is not None and self.x_initializer is not None:
                    joint_w_init_done = self.initialize_x(input, weight=weight, bias=bias)
            if self.x_quantizer is not None:
                input = self.quantize_x(input)

        if not self.w_init_state:
                if self.w_quantizer is not None and self.w_initializer is not None:
                    if not joint_w_init_done:
                        self.initialize_w(weight)
        if self.w_quantizer is not None:
            weight = self.quantize_w(weight)

        if self.weight_norm in ["LWN","LWN_c", "LWN_cstd"]:
            weight = weight.mul(std)
        if self.weight_norm in ["LWNplus", "LWNplus_c"]:
            weight = weight.mul(std).add(mu)

        out = self._forward(input, weight, bias)
        if self.act_quant_place == 'back':
            if not self.x_init_state:
                if self.x_quantizer is not None and self.x_initializer is not None:
                    self.initialize_x(out)
            if self.x_quantizer is not None:
                out = self.quantize_x(out)
        return out

    def forward(self, input):
        return self._forward_common(input)

#----------------------------------------------------------
# Fully connected layer
#----------------------------------------------------------
class QLinear(QModule, nn.Linear):
    def __init__(self,
                 module,
                 w_num_bits=None,
                 x_num_bits=None,
                 w_grad_scale_mode="LSQ_grad_scale",
                 x_grad_scale_mode="LSQ_grad_scale",
                 weight_norm=False,
                 w_quantizer=None,
                 x_quantizer=None,
                 w_initializer=None,
                 x_initializer=None,
                 x_initializer_act=None,
                 w_initializer_search_mode="rough",
                 x_initializer_search_mode="rough",
                 first_layer=False,
                 w_bias=False,
                 x_bias=False,
                 w_qmode='layer_wise',
                 x_qmode='layer_wise',
                 act_quant_place='front',
                 reparm_trick=None):
        # call nn.Linear.__init__
        super(QModule, self).__init__(in_features=module.in_features,
                                      out_features=module.out_features,
                                      bias=module.bias is not None)
        # call QModule.__init__
        super().__init__(x_num_bits,
                         w_num_bits,
                         x_grad_scale_mode,
                         w_grad_scale_mode,
                         weight_norm,
                         first_layer,
                         w_quantizer,
                         x_quantizer,
                         w_initializer,
                         x_initializer,
                         x_initializer_act,
                         w_initializer_search_mode,
                         x_initializer_search_mode,
                         w_bias,
                         x_bias,
                         w_qmode,
                         x_qmode,
                         act_quant_place,
                         reparm_trick)
        if reparm_trick == 'flextrick':
            self.alpha_reparam = nn.Parameter(torch.ones(module.in_features))
            self.beta_reparam = nn.Parameter(torch.zeros(module.in_features))
        layer_type = 'Linear'
        self.layer_type = layer_type
        if w_qmode == 'channel_wise':
            self.w_quantizer = w_quantizer(w_num_bits, "weight", w_grad_scale_mode, first_layer, w_bias, w_qmode, num_features=module.out_features, layer_type=layer_type) if w_quantizer != None else None
        if x_qmode == 'channel_wise':
            self.x_quantizer = x_quantizer(x_num_bits, "activation", x_grad_scale_mode, first_layer, x_bias, x_qmode, num_features=module.in_features, layer_type=layer_type) if x_quantizer != None else None

        self.weight.data = module.weight.data
        if self.bias is not None:
            self.bias.data = module.bias.data

    def _forward(self, input, weight, bias):
        return F.linear(input, weight, bias)


    def extra_repr(self):
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}, weight_norm={self.weight_norm}, reparam_trick={self.reparm_trick}"

#----------------------------------------------------------
# convolutional layer
#----------------------------------------------------------
class QConv2d(QModule, nn.Conv2d):
    def __init__(self,
                 module,
                 w_num_bits=None,
                 x_num_bits=None,
                 w_grad_scale_mode="LSQ_grad_scale",
                 x_grad_scale_mode="LSQ_grad_scale",
                 weight_norm=None,
                 w_quantizer=None,
                 x_quantizer=None,
                 w_initializer=None,
                 x_initializer=None,
                 x_initializer_act=None,
                 w_initializer_search_mode="rough",
                 x_initializer_search_mode="rough",
                 first_layer=False,
                 w_bias=False,
                 x_bias=False,
                 w_qmode='layer_wise',
                 x_qmode='layer_wise',
                 act_quant_place='front',
                 reparm_trick=None):
        # call nn.Conv2d.__init__
        super(QModule, self).__init__(in_channels=module.in_channels,
                                      out_channels=module.out_channels,
                                      kernel_size=module.kernel_size,
                                      stride=module.stride,
                                      padding=module.padding,
                                      dilation=module.dilation,
                                      groups=module.groups,
                                      bias=module.bias is not None)
        # call QModule.__init__
        super().__init__(x_num_bits,
                         w_num_bits,
                         x_grad_scale_mode,
                         w_grad_scale_mode,
                         weight_norm,
                         first_layer,
                         w_quantizer,
                         x_quantizer,
                         w_initializer,
                         x_initializer,
                         x_initializer_act,
                         w_initializer_search_mode,
                         x_initializer_search_mode,
                         w_bias,
                         x_bias,
                         w_qmode,
                         x_qmode,
                         act_quant_place,
                         reparm_trick)
        layer_type = 'Conv2d'
        self.layer_type = layer_type
        if w_qmode == 'channel_wise':
            self.w_quantizer = w_quantizer(w_num_bits, "weight", w_grad_scale_mode, first_layer, w_bias, w_qmode, num_features=module.out_channels, layer_type = layer_type) if w_quantizer != None else None
        if x_qmode == 'channel_wise':
            self.x_quantizer = x_quantizer(x_num_bits, "activation", x_grad_scale_mode, first_layer, x_bias, x_qmode, num_features=module.in_channels, layer_type = layer_type) if x_quantizer != None else None

        self.weight.data = module.weight.data
        if self.bias is not None:
            self.bias.data = module.bias.data

    def _forward(self, input, weight, bias):
        return super()._conv_forward(input, weight, bias)
