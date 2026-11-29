"""weighted_index_set: {h : r(h) <= R}, r(h) = (combine_{j in supp h} cost(|h_j|)/gamma_j) / Gamma_{|supp h|},
against a brute-force reference, for product / sum / max with product, order-dependent and POD weights."""
from math import ceil

import pytest
import torch

from neuralop.layers.index_sets import HyperbolicCrossIndexSet, weighted_index_set, ExplicitIndexSet


def brute(radius, n_dim, combine, beta, weights, order_weights, k_max):
    r1 = torch.arange(-k_max, k_max + 1)
    k = torch.stack(torch.meshgrid(*[r1] * n_dim, indexing="ij"), -1).reshape(-1, n_dim)
    a = k.abs().to(torch.float64)
    c = a ** beta / torch.as_tensor(weights, dtype=torch.float64)
    neutral = 1.0 if combine == "prod" else 0.0
    f = torch.where(a == 0, torch.full_like(a, neutral), c)
    r = {"prod": f.prod(1), "sum": f.sum(1), "max": f.amax(1)}[combine]
    if order_weights is not None:
        g = torch.as_tensor([1.0] + list(order_weights) + [0.0] * n_dim, dtype=torch.float64)[(k != 0).sum(1)]
        r = torch.where(g > 0, r / torch.where(g > 0, g, torch.ones_like(g)), torch.full_like(r, float("inf")))
    return {tuple(row) for row in k[r <= radius].tolist()}


CASES = [
    ("prod", 2.0, 25, [1.0, 1.0, 1.0], None),
    ("prod", 2.0, 25, [1.0, 0.5, 0.25], [1.0, 0.5, 0.2]),        # POD
    ("prod", 1.0, 12, [1.0, 1.0, 1.0, 1.0], [1.0, 1.0]),           # order <= 2
    ("prod", 2.0, 16, [1.5, 1.0, 0.7], [2.0, 1.0, 0.5]),           # weights > 1, Gamma_1 > 1
    ("sum", 1.0, 6, [1.0, 1.0, 1.0], None),                        # total degree
    ("sum", 1.0, 6, [1.0, 0.5, 0.25, 0.125], None),                # weighted total degree
    ("sum", 2.0, 20, [1.0, 1.0, 1.0], [1.0, 0.6, 0.3]),            # l2-type ball with order weights
    ("max", 1.0, 3, [1.0, 1.0, 1.0], None),                        # box
    ("max", 1.0, 4, [1.0, 0.5, 2.0], [1.0, 1.0, 0.0]),             # weighted box, order <= 2
]


@pytest.mark.parametrize("combine,beta,radius,weights,order_weights", CASES)
def test_against_brute_force(combine, beta, radius, weights, order_weights):
    s = weighted_index_set(radius, len(weights), combine=combine, beta=beta, weights=weights,
                           order_weights=order_weights)
    assert isinstance(s, ExplicitIndexSet)
    m = s.modes()
    assert len(torch.unique(m, dim=0)) == len(m)
    k_max = int(m.abs().max()) + 3
    assert {tuple(row) for row in m.tolist()} == brute(radius, len(weights), combine, beta, weights, order_weights, k_max)
    assert bool((s.radii[1:] >= s.radii[:-1]).all()) and bool((s.radii <= radius).all())


@pytest.mark.parametrize("weights,order_weights", [([1.0, 1.0, 1.0], None), ([1.0, 0.5, 0.25], [1.0, 0.4, 0.1])])
def test_hyperbolic_cross_is_a_special_case(weights, order_weights):
    hc = HyperbolicCrossIndexSet(25, 3, weights=weights, beta=2.0, order_weights=order_weights)
    w = weighted_index_set(25, 3, combine="prod", beta=2.0, weights=weights, order_weights=order_weights)
    assert {tuple(r) for r in hc.modes().tolist()} == {tuple(r) for r in w.modes().tolist()}


@pytest.mark.parametrize("combine", ["prod", "sum", "max"])
def test_extension_property(combine):
    """r(h, 0) = r(h): the set in d + 1 dimensions restricted to h_{d+1} = 0 is the set in d dimensions"""
    w3 = [1.0, 0.5, 0.25]
    a = weighted_index_set(9, 3, combine=combine, beta=1.0, weights=w3).modes()
    b = weighted_index_set(9, 4, combine=combine, beta=1.0, weights=w3 + [0.1]).modes()
    assert {tuple(r) for r in b[b[:, 3] == 0][:, :3].tolist()} == {tuple(r) for r in a.tolist()}


def test_custom_cost():
    """any nondecreasing cost, e.g. log-type: cost(k) = 1 + log(k)"""
    s = weighted_index_set(3.0, 2, combine="prod", cost=lambda k: 1 + torch.log(k))
    m = s.modes().to(torch.float64).abs()
    r = torch.where(m == 0, torch.ones_like(m), 1 + torch.log(torch.where(m == 0, torch.ones_like(m), m))).prod(1)
    assert bool((r <= 3.0).all()) and len(s.modes()) > 9


def test_usable_in_a_lattice_spectral_conv():
    from neuralop.layers.spectral_convolution import SpectralConv
    from neuralop.layers.spectral_transforms import Rank1LatticeFFT
    s = weighted_index_set(25, 2, combine="prod", beta=2.0, weights=[1.0, 0.5], order_weights=[1.0, 0.5])
    conv = SpectralConv(2, 3, [11, 11], complex_data=True, index_set=s,
                        spectral_transform=Rank1LatticeFFT(n=1024, z=torch.as_tensor((1, 721)), complex_data=True))
    y = conv(torch.randn(2, 2, 1024, dtype=torch.cfloat))
    assert y.shape == (2, 3, 1024) and conv.weight.tensor.shape[-1] == s.n_modes
