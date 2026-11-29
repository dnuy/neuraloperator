"""IndexedSpectralConv must compute exactly what SpectralConv computes (outputs and all gradients), for the
configurations of the lattice/hyperbolic-cross FNOs, in a single layer and inside an FNO."""
import pytest
import torch

from neuralop.layers.spectral_convolution import SpectralConv
from neuralop.layers.indexed_spectral_convolution import IndexedSpectralConv
from neuralop.layers.index_sets import HyperbolicCrossIndexSet, HyperRectangleIndexSet
from neuralop.layers.spectral_transforms import RegularGridFFT, Rank1LatticeFFT
from neuralop.models import FNO

Z = (1, 721)


def _setup(kind, M, n=1024, m=32):
    """index set, transform, n_modes and input shape as in the lattice-FNO experiments (complex data)"""
    if kind.startswith("hc"):
        index_set = HyperbolicCrossIndexSet(M, 2, beta=2.0)
        n_modes = [M ** 0.5 * 2 + 1] * 2
    else:
        index_set = HyperRectangleIndexSet(M + (M % 2) / 2, 2)
        n_modes = [M * 2 + 1] * 2
    if kind.endswith("lat"):
        transform = Rank1LatticeFFT(n=n, z=torch.as_tensor(Z), complex_data=True)
        shape = (n,)
    else:
        transform = RegularGridFFT(order=2, complex_data=True)
        shape = (m, m)
    return index_set, transform, n_modes, shape


CONFIGS = [("hc-grid", 9), ("hc-grid", 81), ("box-lat", 9), ("box-lat", 13), ("hc-lat", 9), ("hc-lat", 225),
           ("box-grid", 9)]   # the last one: slice selection, passed through


def _pair(kind, M, c_in=6, c_out=5):
    index_set, transform, n_modes, shape = _setup(kind, M)
    torch.manual_seed(0)
    ref = SpectralConv(c_in, c_out, n_modes, complex_data=True, index_set=index_set, spectral_transform=transform)
    new = IndexedSpectralConv(c_in, c_out, n_modes, complex_data=True, index_set=index_set,
                              spectral_transform=transform)
    new.load_state_dict(ref.state_dict())
    return ref, new, shape


def _compare(ref, new, x, output_shape=None, tol=1e-5):
    xa = x.clone().requires_grad_(True); xb = x.clone().requires_grad_(True)
    ya = ref(xa, output_shape=output_shape); yb = new(xb, output_shape=output_shape)
    assert ya.shape == yb.shape
    scale = ya.abs().max()
    assert (ya - yb).abs().max() <= tol * scale
    g = torch.randn_like(ya)
    (ya * g.conj()).real.sum().backward(); (yb * g.conj()).real.sum().backward()
    assert (xa.grad - xb.grad).abs().max() <= tol * xa.grad.abs().max()
    pa, pb = dict(ref.named_parameters()), dict(new.named_parameters())
    assert pa.keys() == pb.keys()
    for k in pa:
        assert (pa[k].grad - pb[k].grad).abs().max() <= tol * pa[k].grad.abs().max(), k


@pytest.mark.parametrize("kind,M", CONFIGS)
def test_same_output_and_gradients_as_spectralconv(kind, M):
    ref, new, shape = _pair(kind, M)
    torch.manual_seed(1)
    _compare(ref, new, torch.randn(3, 6, *shape, dtype=torch.cfloat))


@pytest.mark.parametrize("kind,M", [("hc-grid", 9), ("hc-lat", 9), ("box-lat", 9)])
def test_same_output_on_finer_points(kind, M):
    ref, new, shape = _pair(kind, M)
    fine = (4096,) if kind.endswith("lat") else (64, 64)
    torch.manual_seed(2)
    _compare(ref, new, torch.randn(2, 6, *shape, dtype=torch.cfloat), output_shape=fine)


@pytest.mark.parametrize("kind,M", [("hc-lat", 9), ("box-lat", 13), ("hc-grid", 81)])
def test_same_fno(kind, M):
    """the whole FNO of the experiments (lifting, 2 layers with linear skip, projection, positional embedding)"""
    index_set, transform, n_modes, shape = _setup(kind, M)
    kw = dict(n_modes=n_modes, in_channels=1, out_channels=1, hidden_channels=8, n_layers=2, fno_skip="linear",
              use_channel_mlp=False, projection_channel_ratio=0, lifting_channel_ratio=0, complex_data=True,
              index_set=index_set, spectral_transform=transform, positional_embedding=None)
    torch.manual_seed(0); ref = FNO(**kw)
    torch.manual_seed(0); new = FNO(conv_module=IndexedSpectralConv, **kw)
    new.load_state_dict(ref.state_dict())
    assert all(isinstance(c, IndexedSpectralConv) for c in new.fno_blocks.convs)
    torch.manual_seed(3)
    _compare(ref, new, torch.randn(2, 1, *shape, dtype=torch.cfloat), tol=1e-4)
