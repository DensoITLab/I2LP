##########################################################################
# * Implementation of Quantization module
# * Denso IT Laboratory, Inc.
##########################################################################
from abc import ABCMeta, abstractmethod
from typing import Optional
import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from fvcore.common.registry import Registry
from  ..utils import ptq_utils
Attention = ptq_utils.resolve_timm_attention()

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
                elif self.layer_type == 'Attention':
                    if len(shape) == 4:
                        Qparm = Qparm.unsqueeze(-1).unsqueeze(-1).unsqueeze(0)
                    elif len(shape) == 3:
                        for i in range(len(shape)-1):
                            Qparm = Qparm.unsqueeze(0)
                    else:
                        raise ValueError
            return Qparm

    def set_dim(self, shape):
        dim_list = list(range(len(shape)))
        if self.qmode == 'channel_wise':
            if self.is_weight is False:
                if self.layer_type == 'Linear':
                    dim_list = dim_list[:-1]
                elif self.layer_type == 'Conv2d':
                    dim_list.pop(1)
                elif self.layer_type == 'Attention':
                    if len(shape) == 4:
                        dim_list.pop(1)
                    elif len(shape) == 3:
                        dim_list = dim_list[:-1]
                    else:
                        raise ValueError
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
        # ``quant_forward`` preserves the legacy behavior: an uninitialized
        # quantizer is initialized and immediately fake-quantizes its tensor.
        # AdaLog calibration temporarily switches every QModule to ``raw`` so
        # that hooks observe the floating-point graph while each target module
        # is initialized offline.
        self.forward_mode = 'quant_forward'

    def set_forward_mode(self, mode):
        if mode not in ('raw', 'quant_forward'):
            raise ValueError(
                f"forward mode must be 'raw' or 'quant_forward', got {mode}"
            )
        self.forward_mode = mode

    @property
    def raw_forward_enabled(self):
        return self.forward_mode == 'raw'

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

    def initialize_x(self, input):
        self.x_initializer(input, self.x_quantizer, self._is_ddp, self.x_bias, activation=self.x_initializer_act, mode=self.x_initializer_search_mode)
        self.x_quantizer.set_init_scale_bias_to_Qparms()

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
        if self.raw_forward_enabled:
            return self._forward(input, weight, bias)
        if self.act_quant_place == 'front':
            if not self.x_init_state:
                if self.x_quantizer is not None and self.x_initializer is not None:
                    self.initialize_x(input)
            if self.x_quantizer is not None:
                input = self.quantize_x(input)

        if not self.w_init_state:
                if self.w_quantizer is not None and self.w_initializer is not None:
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

    @torch.no_grad()
    def calibrate_output_aware(
        self,
        raw_input,
        raw_output,
        search_config,
        activation_only=False,
    ):
        """Calibrate this Linear against its cached floating-point output."""
        from ..utils.adalog_output_search import (
            calibrate_qlinear_output_aware,
        )

        return calibrate_qlinear_output_aware(
            self,
            raw_input,
            raw_output,
            search_config,
            activation_only=activation_only,
        )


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

    @torch.no_grad()
    def calibrate_output_aware(
        self,
        raw_input,
        raw_output,
        search_config,
    ):
        """Calibrate this Conv2d against its cached floating-point output."""
        from ..utils.adalog_output_search import (
            calibrate_qconv_output_aware,
        )

        return calibrate_qconv_output_aware(
            self,
            raw_input,
            raw_output,
            search_config,
        )

    def _forward(self, input, weight, bias):
        return super()._conv_forward(input, weight, bias)

#----------------------------------------------------------
# Attention layer
#----------------------------------------------------------
class QAttention(QModule, Attention):
    def __init__(self,
                 module,
                 w_num_bits=None,
                 x_num_bits=None,
                 w_grad_scale_mode="LSQ_grad_scale",
                 x_grad_scale_mode="LSQ_grad_scale",
                 weight_norm=None,
                 w_quantizer=None,
                 x_quantizer=None,
                 softmax_quantizer=None,
                 w_initializer=None,
                 x_initializer=None,
                 softmax_initializer=None,
                 x_initializer_act=None,
                 w_initializer_search_mode="rough",
                 x_initializer_search_mode="rough",
                 first_layer=False,
                 w_bias=False,
                 x_bias=False,
                 w_qmode='layer_wise',
                 x_qmode='layer_wise',
                 attention_qkv_qmode=None,
                 act_quant_place='front',
                 reparm_trick=None):
        # call Attention.__init__
        super(QModule, self).__init__(dim=module.qkv.in_features,
                                      num_heads=module.num_heads,)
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
        layer_type = 'Attention'
        self.layer_type = layer_type
        if attention_qkv_qmode is None:
            # Preserve the pre-existing behavior when the new YAML option is
            # omitted. For a 4-D Attention tensor, channel-wise means head-wise.
            attention_qkv_qmode = (
                'head_wise' if x_qmode == 'channel_wise' else x_qmode
            )
        if attention_qkv_qmode not in ('layer_wise', 'head_wise'):
            raise ValueError(
                "attention_qkv_qmode must be 'layer_wise' or 'head_wise', "
                f"but got {attention_qkv_qmode}"
            )
        self.attention_qkv_qmode = attention_qkv_qmode
        qkv_qmode = (
            'channel_wise'
            if attention_qkv_qmode == 'head_wise'
            else 'layer_wise'
        )
        qkv_quantizer_kwargs = {
            'bias': self.x_bias,
            'qmode': qkv_qmode,
            'layer_type': layer_type,
        }
        if qkv_qmode == 'channel_wise':
            # Q/K/V are [batch, head, token, head_dim].  The existing
            # channel-wise Attention path broadcasts these parameters as
            # [1, num_heads, 1, 1], which is head-wise quantization.
            qkv_quantizer_kwargs['num_features'] = self.num_heads
        self.q_quantizer = x_quantizer(
            x_num_bits,
            "activation",
            x_grad_scale_mode,
            first_layer,
            **qkv_quantizer_kwargs,
        ) if x_quantizer is not None else None
        self.k_quantizer = x_quantizer(
            x_num_bits,
            "activation",
            x_grad_scale_mode,
            first_layer,
            **qkv_quantizer_kwargs,
        ) if x_quantizer is not None else None
        self.v_quantizer = x_quantizer(
            x_num_bits,
            "activation",
            x_grad_scale_mode,
            first_layer,
            **qkv_quantizer_kwargs,
        ) if x_quantizer is not None else None
        # Softmax keeps the ordinary activation granularity.  In particular,
        # AdaLog post-Softmax remains layer-wise when Q/K/V are head-wise.
        self.softmax_quantizer = softmax_quantizer(x_num_bits, "activation", x_grad_scale_mode, first_layer, bias=False, qmode=x_qmode, layer_type=layer_type) if softmax_quantizer != None else None
        self.softmax_initializer = softmax_initializer if softmax_initializer != None else None
        if w_qmode == 'layer_wise':
            del self.w_quantizer
        if x_qmode == 'layer_wise':
            del self.x_quantizer
        child_linear_kwargs = {
            "w_num_bits": w_num_bits,
            "x_num_bits": x_num_bits,
            "w_grad_scale_mode": w_grad_scale_mode,
            "x_grad_scale_mode": x_grad_scale_mode,
            "weight_norm": weight_norm,
            "w_quantizer": w_quantizer,
            "x_quantizer": x_quantizer,
            "w_initializer": w_initializer,
            "x_initializer": x_initializer,
            "x_initializer_act": x_initializer_act,
            "w_initializer_search_mode": w_initializer_search_mode,
            "x_initializer_search_mode": x_initializer_search_mode,
            "first_layer": first_layer,
            "w_bias": w_bias,
            "x_bias": x_bias,
            "w_qmode": w_qmode,
            "x_qmode": x_qmode,
            "reparm_trick": self.reparm_trick,
        }
        self.qkv = QLinear(module.qkv, **child_linear_kwargs)
        self.proj = QLinear(module.proj, **child_linear_kwargs)
        self.qkv.weight.data = module.qkv.weight.data
        if self.qkv.bias is not None:
            self.qkv.bias.data = module.qkv.bias.data
        self.proj.weight.data = module.proj.weight.data
        if self.proj.bias is not None:
            self.proj.bias.data = module.proj.bias.data

    def scaled_dot_product_attention(self, query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None) -> torch.Tensor:
        L, S = query.size(-2), key.size(-2)
        scale_factor = 1 / math.sqrt(query.size(-1)) if scale is None else scale
        attn_bias = torch.zeros(L, S, dtype=query.dtype, device=query.device)
        if is_causal:
            assert attn_mask is None
            temp_mask = torch.ones(L, S, dtype=torch.bool).tril(diagonal=0)
            attn_bias.masked_fill_(temp_mask.logical_not(), float("-inf"))
            attn_bias.to(query.dtype)

        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                attn_bias.masked_fill_(attn_mask.logical_not(), float("-inf"))
            else:
                attn_bias += attn_mask
        attn_weight = query @ key.transpose(-2, -1) * scale_factor
        attn_weight += attn_bias
        attn_weight = torch.softmax(attn_weight, dim=-1)
        if not self.raw_forward_enabled and not self.x_init_state:
            if self.softmax_quantizer is not None and self.softmax_initializer is not None:
                self.initialize_x(attn_weight, self.softmax_initializer, self.softmax_quantizer, False, "straight_through")
        if not self.raw_forward_enabled and self.softmax_quantizer is not None:
            attn_weight = self.quantize_x(attn_weight, self.softmax_quantizer)

        attn_weight = torch.dropout(attn_weight, dropout_p, train=True)
        return attn_weight @ value

    def initialize_x(self, input, x_initializer, x_quantizer, bias, activation):
        x_initializer(input, x_quantizer, self._is_ddp, bias, activation=activation, mode=self.x_initializer_search_mode)
        x_quantizer.set_init_scale_bias_to_Qparms()

    def initialize_w(self, weight, w_quantizer, bias):
        self.w_initializer(weight, w_quantizer, self._is_ddp, bias, mode=self.w_initializer_search_mode)
        w_quantizer.set_init_scale_bias_to_Qparms()

    def quantize_x(self, input, x_quantizer):
        return x_quantizer(input, input.shape[1], self.x_init_state)

    def quantize_w(self, weight, w_quantizer):
        return w_quantizer(weight, weight.numel(), self.w_init_state)

    def _forward(self, input):
        return input

    def _forward_common(self, input, attn_mask):
        """
        Args:
            input: input features with shape of (num_windows*B, N, C)
            mask: (0/-inf) mask with shape of (num_windows, Wh*Ww, Wh*Ww) or None
        """
        B_, N, C = input.shape
        qkv = self.qkv(input).reshape(B_, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        # quantize q, k, v
        if not self.raw_forward_enabled and not self.x_init_state:
            if self.q_quantizer is not None and self.x_initializer is not None:
                self.initialize_x(q, self.x_initializer, self.q_quantizer, self.x_bias, self.x_initializer_act)
            if self.k_quantizer is not None and self.x_initializer is not None:
                self.initialize_x(k, self.x_initializer, self.k_quantizer, self.x_bias, self.x_initializer_act)
            if self.v_quantizer is not None and self.x_initializer is not None:
                self.initialize_x(v, self.x_initializer, self.v_quantizer, self.x_bias, self.x_initializer_act)
        if not self.raw_forward_enabled and self.q_quantizer is not None:
            q = self.quantize_x(q, self.q_quantizer)
        if not self.raw_forward_enabled and self.k_quantizer is not None:
            k = self.quantize_x(k, self.k_quantizer)
        if not self.raw_forward_enabled and self.v_quantizer is not None:
            v = self.quantize_x(v, self.v_quantizer)

        if self.fused_attn:
            x = self.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attn_mask,
                dropout_p=self.attn_drop.p if self.training else 0.,
            )
        else:
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            attn = maybe_add_mask(attn, attn_mask)
            attn = attn.softmax(dim=-1)
            if not self.raw_forward_enabled and not self.x_init_state:
                if self.softmax_quantizer is not None and self.softmax_initializer is not None:
                    self.initialize_x(attn, self.softmax_initializer, self.softmax_quantizer, False, "straight_through")
            if not self.raw_forward_enabled and self.softmax_quantizer is not None:
                attn = self.quantize_x(attn, self.softmax_quantizer)

            attn = self.attn_drop(attn)
            x = attn @ v

        x = x.transpose(1, 2).reshape(B_, N, -1)
        x = self.proj(x)
        x = self.proj_drop(x)
        return self._forward(x)

    @torch.no_grad()
    def initialize_attention_quantizers_from_raw(self, input, attn_mask=None):
        """Initialize Q/K/V and post-Softmax quantizers from raw activations.

        This is the QAttention equivalent of AdaLog's two MatMul calibration
        units.  The repository keeps those quantizers inside QAttention, so the
        raw attention input is replayed locally instead of introducing separate
        MatMul wrapper modules.
        """
        B_, N, C = input.shape
        qkv = self.qkv(input).reshape(
            B_, N, 3, self.num_heads, -1
        ).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)

        if self.x_initializer is not None:
            for tensor, quantizer in (
                (q, self.q_quantizer),
                (k, self.k_quantizer),
                (v, self.v_quantizer),
            ):
                if quantizer is not None:
                    self.initialize_x(
                        tensor,
                        self.x_initializer,
                        quantizer,
                        self.x_bias,
                        self.x_initializer_act,
                    )

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = maybe_add_mask(attn, attn_mask)
        attn = attn.softmax(dim=-1)
        if self.softmax_quantizer is not None and self.softmax_initializer is not None:
            self.initialize_x(
                attn,
                self.softmax_initializer,
                self.softmax_quantizer,
                False,
                "straight_through",
            )

    @torch.no_grad()
    def calibrate_attention_output_aware(self, raw_input, search_config):
        """Calibrate both Attention MatMuls by output reconstruction."""
        from ..utils.adalog_output_search import (
            calibrate_qattention_output_aware,
        )

        return calibrate_qattention_output_aware(
            self,
            raw_input,
            search_config,
        )

    def forward(self, input, attn_mask: Optional[torch.Tensor] = None,):
        return self._forward_common(input, attn_mask)


def maybe_add_mask(scores: torch.Tensor, attn_mask: Optional[torch.Tensor] = None):
    return scores if attn_mask is None else scores + attn_mask

class MatMul(nn.Module):
    def forward(self, A, B):
        return A @ B
