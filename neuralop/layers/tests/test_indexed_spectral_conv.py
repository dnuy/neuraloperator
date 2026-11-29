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
    kw = {} if output_shape is None else {"output_shape": output_shape}
    ya = ref(xa, **kw); yb = new(xb, **kw)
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


@pytest.mark.parametrize("kind,M,fine", [("hc-grid", 9, (64, 64)), ("hc-lat", 9, (4096,)), ("box-lat", 9, (4096,)),
                                         ("box-grid", 9, (64, 64)), ("box-grid", 9, (48, 40)), ("hc-grid", 81, (64, 48)),
                                         ("box-grid", 15, (24, 24)), ("hc-lat", 225, (2048,))])
def test_same_output_on_other_points(kind, M, fine):
    """finer and coarser outputs (a coarser grid crops modes, as SpectralConv does), through the fast path"""
    ref, new, shape = _pair(kind, M)
    torch.manual_seed(2)
    x = torch.randn(2, 6, *shape, dtype=torch.cfloat)
    assert new._fast_path(x, fine)
    _compare(ref, new, x, output_shape=fine)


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


@pytest.mark.parametrize("kind,M", [("hc-lat", 9), ("hc-grid", 9), ("box-lat", 9)])
def test_resolution_change_in_the_middle_of_the_network(kind, M):
    """layer 1 maps to the fine points, layer 2 works there; both classes agree, and the result at the coarse
    points equals the all-coarse network's spectral part only up to the skip interpolation (not tested here)"""
    index_set, transform, n_modes, shape = _setup(kind, M)
    fine = [4096] if kind.endswith("lat") else [64, 64]
    kw = dict(n_modes=n_modes, in_channels=1, out_channels=1, hidden_channels=8, n_layers=2, fno_skip="linear",
              use_channel_mlp=False, projection_channel_ratio=0, lifting_channel_ratio=0, complex_data=True,
              index_set=index_set, spectral_transform=transform, positional_embedding=None)
    torch.manual_seed(0); ref = FNO(**kw)
    new = FNO(conv_module=IndexedSpectralConv, **kw); new.load_state_dict(ref.state_dict())
    torch.manual_seed(4)
    x = torch.randn(2, 1, *shape, dtype=torch.cfloat)
    with torch.no_grad():
        ya = ref(x, output_shape=[fine, None]); yb = new(x, output_shape=[fine, None])
    assert ya.shape[2:] == tuple(fine)
    assert (ya - yb).abs().max() <= 1e-4 * ya.abs().max()


@pytest.mark.parametrize("transform_kind", ["lat", "grid"])
def test_different_index_sets_per_layer(transform_kind):
    """FNOBlocks takes one index set for all layers, but a layer can be replaced by one with another index set"""
    idx0, transform, n0, shape = _setup(f"hc-{transform_kind}", 9)
    idx1, _, n1, _ = _setup(f"hc-{transform_kind}", 81)
    kw = dict(n_modes=n0, in_channels=1, out_channels=1, hidden_channels=8, n_layers=2, fno_skip="linear",
              use_channel_mlp=False, projection_channel_ratio=0, lifting_channel_ratio=0, complex_data=True,
              index_set=idx0, spectral_transform=transform, positional_embedding=None)
    models = []
    for cls in (SpectralConv, IndexedSpectralConv):
        torch.manual_seed(0)
        m = FNO(conv_module=cls, **kw)
        torch.manual_seed(1)
        m.fno_blocks.convs[1] = cls(8, 8, n1, complex_data=True, index_set=idx1, spectral_transform=transform)
        models.append(m)
    models[1].load_state_dict(models[0].state_dict())
    assert models[0].fno_blocks.convs[1].weight.tensor.shape[-1] == idx1.n_modes != idx0.n_modes
    torch.manual_seed(5)
    _compare(models[0], models[1], torch.randn(2, 1, *shape, dtype=torch.cfloat), tol=1e-4)


# ----------------------------------------------------------------------------- LowerSet: positions from the set itself
from neuralop.layers.index_sets import LowerSet, PODRadius, TotalDegreeRadius


def _lower_pair(r, R, transform, shape, c_in=6, c_out=5):
    index_set = LowerSet(r, 2, R)
    n_modes = [17, 17]                       # not used by a non-radial index set
    torch.manual_seed(0)
    ref = SpectralConv(c_in, c_out, n_modes, complex_data=True, index_set=index_set, spectral_transform=transform)
    new = IndexedSpectralConv(c_in, c_out, n_modes, complex_data=True, index_set=index_set,
                              spectral_transform=transform)
    new.load_state_dict(ref.state_dict())
    return ref, new


@pytest.mark.parametrize("r,R,kind,fine", [
    (PODRadius(2.0), 81, "lat", None), (PODRadius(2.0), 81, "lat", (4096,)),
    (PODRadius(2.0, lambda j: [1.0, 0.5][j]), 49, "grid", None), (PODRadius(2.0), 81, "grid", (64, 48)),
    (TotalDegreeRadius(1.0), 8, "grid", None), (TotalDegreeRadius(1.0), 8, "lat", (2048,))])
def test_lower_set_positions_same_as_spectralconv(r, R, kind, fine):
    transform = (Rank1LatticeFFT(n=1024, z=torch.as_tensor(Z), complex_data=True) if kind == "lat"
                 else RegularGridFFT(order=2, complex_data=True))
    shape = (1024,) if kind == "lat" else (32, 32)
    ref, new = _lower_pair(r, R, transform, shape)
    out = shape if fine is None else tuple(fine)
    assert new._positions_plan(shape, out, torch.device("cpu")) is not None          # the positions path is used
    torch.manual_seed(1)
    _compare(ref, new, torch.randn(3, 6, *shape, dtype=torch.cfloat), output_shape=fine)


def test_lower_set_not_fitting_the_grid_falls_back():
    """|h_j| <= 9 does not fit a 16 x 16 grid: SpectralConv drops those modes, so does the generic path"""
    ref, new = _lower_pair(PODRadius(2.0), 81, RegularGridFFT(order=2, complex_data=True), (16, 16))
    assert new._positions_plan((16, 16), (16, 16), torch.device("cpu")) is None
    torch.manual_seed(1)
    _compare(ref, new, torch.randn(3, 6, 16, 16, dtype=torch.cfloat))
