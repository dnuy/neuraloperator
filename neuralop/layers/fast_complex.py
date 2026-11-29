"""
Faster pointwise complex-valued operations, computing the same as the defaults (opt-in, same parameters):

  fast_cgelu(x)            = CGELU(x) = gelu(Re x) + i gelu(Im x), as one gelu on the real view of x
                             (instead of two gelu calls on strided views, two casts, a complex multiplication by
                             i and an addition); identical values.
  FastComplexValued        = ComplexValued for *linear* 1x1 maps (Conv1d with kernel 1, a one-layer ChannelMLP,
                             Flattened1dConv): apply_complex computes fr(Re x) - fi(Im x) + i (fr(Im x) + fi(Re x))
                             with 4 real convolutions; for a linear fr = W_r . + b_r, fi = W_i . + b_i that is
                             (W_r + i W_i) x + (b_r - b_i) + i (b_r + b_i): one complex matmul. Other modules are
                             passed on to ComplexValued.forward.
  use_fast_complex(model)  switches a model in place (module classes and FNOBlocks' activation); the parameters
                             and the state_dict are unchanged.
"""
import torch
import torch.nn.functional as F
from torch import nn

from .complex import CGELU, ComplexValued


def fast_cgelu(x: torch.Tensor):
    if not x.is_complex():
        return F.gelu(x)
    return torch.view_as_complex(F.gelu(torch.view_as_real(x)))


def _linear_parts(module):
    """(weight (out, in), bias (out,) or None) of a linear 1x1 map, or None if the module is not one."""
    conv = None
    if isinstance(module, nn.Conv1d):
        conv = module
    elif hasattr(module, "conv") and isinstance(module.conv, nn.Conv1d):          # Flattened1dConv
        conv = module.conv
    elif hasattr(module, "fcs") and len(module.fcs) == 1 and isinstance(module.fcs[0], nn.Conv1d) \
            and getattr(module, "n_layers", 1) == 1:                                # one-layer ChannelMLP
        conv = module.fcs[0]
    if conv is None or conv.kernel_size != (1,) or conv.groups != 1 or conv.stride != (1,) or \
            conv.padding not in ((0,), "valid") or conv.dilation != (1,):
        return None
    return conv.weight[:, :, 0], conv.bias


class FastComplexValued(ComplexValued):
    def forward(self, x):
        pr, pi = _linear_parts(self.fr), _linear_parts(self.fi)
        if pr is None or pi is None or not x.is_complex():
            return super().forward(x)
        (wr, br), (wi, bi) = pr, pi
        w = torch.complex(wr, wi)                                     # (out, in)
        size = x.shape
        y = torch.matmul(w, x.reshape(size[0], size[1], -1))         # (b, out, N): one complex matmul
        if br is not None or bi is not None:
            br = br if br is not None else torch.zeros_like(bi)
            bi = bi if bi is not None else torch.zeros_like(br)
            y = y + torch.complex(br - bi, br + bi)[:, None]
        return y.reshape(size[0], w.shape[0], *size[2:])


def use_fast_complex(model):
    """Switch the pointwise complex operations of `model` to the fast versions, in place (same parameters)."""
    for m in model.modules():
        if type(m) is ComplexValued:
            m.__class__ = FastComplexValued
        if getattr(m, "non_linearity", None) is CGELU:
            m.non_linearity = fast_cgelu
    return model
