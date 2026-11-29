"""A lattice spectral conv applied at another (embedded) lattice size must compute the same function:
positions h.z mod n must use the input's n, not the n given at construction."""
import numpy as np
import pytest
import torch

from neuralop.layers.spectral_convolution import SpectralConv
from neuralop.layers.index_sets import HyperbolicCrossIndexSet, HyperRectangleIndexSet
from neuralop.layers.spectral_transforms import Rank1LatticeFFT

Z = (1, 721)


def _lattice_values(c, n):
    j = torch.arange(n, dtype=torch.float64)
    x1, x2 = (j * Z[0]) % n / n, (j * Z[1]) % n / n
    return sum(v * torch.exp(2j * np.pi * (h1 * x1 + h2 * x2)) for (h1, h2), v in c.items())


@pytest.mark.parametrize("index_set,n_modes", [(HyperbolicCrossIndexSet(9, 2, beta=2.0), [7, 7]),
                                               (HyperRectangleIndexSet(9.5, 2), [19, 19])])
def test_lattice_conv_is_independent_of_the_lattice_size(index_set, n_modes):
    rng = np.random.default_rng(0)
    c = {(h1, h2): complex(rng.normal(), rng.normal()) for h1 in range(-3, 4) for h2 in range(-3, 4)}
    torch.manual_seed(0)
    conv = SpectralConv(1, 2, n_modes, complex_data=True, index_set=index_set,
                        spectral_transform=Rank1LatticeFFT(n=1024, z=torch.as_tensor(Z), complex_data=True))
    with torch.no_grad():
        y1 = conv(_lattice_values(c, 1024).reshape(1, 1, -1).cfloat())
        y4 = conv(_lattice_values(c, 4096).reshape(1, 1, -1).cfloat())      # the 1024 points are every 4th
    assert (y4[..., ::4] - y1).abs().max() <= 1e-5 * y1.abs().max()


def test_real_data_at_another_lattice_size_raises():
    conv = SpectralConv(1, 1, [7, 7], complex_data=False, index_set=HyperbolicCrossIndexSet(9, 2, beta=2.0),
                        spectral_transform=Rank1LatticeFFT(n=1024, z=torch.as_tensor(Z), complex_data=False))
    conv(torch.randn(1, 1, 1024))
    with pytest.raises(ValueError, match="only n=1024"):
        conv(torch.randn(1, 1, 4096))
