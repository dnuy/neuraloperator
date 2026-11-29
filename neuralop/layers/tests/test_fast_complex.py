"""The fast pointwise complex operations compute the same as the defaults (values and gradients)."""
import pytest
import torch

from neuralop.layers.complex import CGELU, ComplexValued
from neuralop.layers.fast_complex import fast_cgelu, FastComplexValued, use_fast_complex
from neuralop.layers.channel_mlp import ChannelMLP
from neuralop.layers.skip_connections import Flattened1dConv
from neuralop.layers.indexed_spectral_convolution import IndexedSpectralConv
from neuralop.layers.tests.test_indexed_spectral_conv import _setup, _compare
from neuralop.models import FNO


def test_fast_cgelu_is_the_same():
    torch.manual_seed(0)
    x = torch.randn(3, 4, 50, dtype=torch.cfloat, requires_grad=True)
    y = x.detach().clone().requires_grad_(True)
    a, b = CGELU(x), fast_cgelu(y)
    assert (a - b).abs().max() <= 1e-6 * a.abs().max()      # same formula; vectorised paths may differ in ulps
    g = torch.randn_like(a)
    (a * g.conj()).real.sum().backward(); (b * g.conj()).real.sum().backward()
    assert torch.allclose(x.grad, y.grad, rtol=0, atol=1e-6)


@pytest.mark.parametrize("make", [lambda: torch.nn.Conv1d(5, 3, 1), lambda: torch.nn.Conv1d(5, 3, 1, bias=False),
                                  lambda: Flattened1dConv(5, 3, 1), lambda: ChannelMLP(5, 3, n_layers=1)])
@pytest.mark.parametrize("shape", [(2, 5, 40), (2, 5, 8, 8)])
def test_fast_complex_linear_is_the_same(make, shape):
    torch.manual_seed(0)
    ref = ComplexValued(make())
    torch.manual_seed(1)
    with torch.no_grad():                       # different real and imaginary parts (deepcopy makes them equal)
        for p in ref.fi.parameters():
            p.add_(torch.randn_like(p))
    new = ComplexValued(make()); new.load_state_dict(ref.state_dict()); new.__class__ = FastComplexValued
    x = torch.randn(*shape, dtype=torch.cfloat)
    if isinstance(ref.fr, torch.nn.Conv1d) and len(shape) > 3:
        pytest.skip("a plain Conv1d needs 3D input")
    _compare(ref, new, x, tol=1e-5)


@pytest.mark.parametrize("kind,M", [("hc-lat", 9), ("box-grid", 9), ("hc-grid", 9)])
def test_fast_complex_fno_is_the_same(kind, M):
    index_set, transform, n_modes, shape = _setup(kind, M)
    kw = dict(n_modes=n_modes, in_channels=1, out_channels=1, hidden_channels=8, n_layers=2, fno_skip="linear",
              use_channel_mlp=False, projection_channel_ratio=0, lifting_channel_ratio=0, complex_data=True,
              index_set=index_set, spectral_transform=transform, positional_embedding=None)
    torch.manual_seed(0); ref = FNO(**kw)
    new = FNO(conv_module=IndexedSpectralConv, **kw); new.load_state_dict(ref.state_dict())
    use_fast_complex(new)
    assert any(type(m) is FastComplexValued for m in new.modules())
    assert new.fno_blocks.non_linearity is fast_cgelu
    assert new.state_dict().keys() == ref.state_dict().keys()
    torch.manual_seed(3)
    _compare(ref, new, torch.randn(2, 1, *shape, dtype=torch.cfloat), tol=1e-4)
