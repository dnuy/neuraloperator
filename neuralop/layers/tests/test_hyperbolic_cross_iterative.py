"""The iterative construction of the hyperbolic cross must give exactly the same modes, in the same order, and the
same radius_starts as the original brute-force construction (meshgrid over [-m, m]^d, then filter), which is
copied verbatim below as the reference. It must also work in dimensions where the brute force cannot."""
import time
from math import ceil

import pytest
import torch

from neuralop.layers.index_sets import HyperbolicCrossIndexSet


def brute_force_modes(index_set, radius):
    """HyperbolicCrossIndexSet._compute_modes before the change (beta != 0 branch), verbatim."""
    self = index_set
    max_mode = ceil((radius * max(self.weights)) ** (1 / self.beta))
    ranges = [torch.arange(-max_mode, max_mode + 1, dtype=torch.long)] * self._n_dim
    max_integer_radius = int(ceil(radius))
    n_dim = self._n_dim
    grids = torch.meshgrid(*ranges, indexing="ij")
    modes = torch.stack(grids, dim=-1).reshape(-1, n_dim)

    weights_tensor = torch.as_tensor(self.weights, dtype=torch.float64)
    abs_modes = torch.abs(modes).to(torch.float64)
    scaled_modes = abs_modes**self.beta / weights_tensor
    scaled_modes = torch.where(abs_modes == 0, 1, scaled_modes)
    mode_radii = torch.prod(scaled_modes, dim=1)
    criterion = mode_radii <= radius
    modes = modes[criterion]
    mode_radii = mode_radii[criterion]

    integer_radii = torch.ceil(mode_radii).to(torch.long)
    radius_starts = [0] * (max_integer_radius + 2)
    ordered_modes = []
    start = 0
    for integer_radius in range(max_integer_radius + 1):
        radius_starts[integer_radius] = start
        block = modes[integer_radii == integer_radius]
        if block.numel():
            order = torch.argsort(torch.sum(torch.abs(block), dim=1))
            block = block[order]
            ordered_modes.append(block)
            start += block.shape[0]
    radius_starts[max_integer_radius + 1] = start
    modes = torch.cat(ordered_modes, dim=0) if ordered_modes else modes.reshape(0, n_dim)
    return modes, radius_starts


def _n_candidates(n_dim, beta, radius, wmax=1.0):
    return (2 * ceil((radius * wmax) ** (1 / beta)) + 1) ** n_dim


# all combinations whose brute-force reference stays below 2e6 candidates, plus a few larger ones
CASES = [c for c in [(n_dim, beta, radius) for n_dim in (1, 2, 3, 4, 5) for beta in (1.0, 1.5, 2.0, 3.0)
                     for radius in (1, 2, 3, 9, 16, 25, 27, 81, 100, 225, 7.5)]
         if _n_candidates(*c) <= 2e6] + [(3, 1.0, 100), (4, 2.0, 225), (5, 2.0, 81)]


@pytest.mark.parametrize("n_dim,beta,radius", CASES)
def test_same_modes_as_brute_force(n_dim, beta, radius):
    s = HyperbolicCrossIndexSet(radius, n_dim, beta=beta)
    ref_modes, ref_starts = brute_force_modes(s, radius)
    assert torch.equal(s._modes, ref_modes)
    assert s.radius_starts == ref_starts


WEIGHTED = [(w, b, r) for w in ([1.0, 0.5], [1.0, 2.0], [0.3, 1.7, 1.0], [2.5, 0.4, 1.0, 1.3], [1.0, 0.5, 0.25, 0.125, 0.0625])
            for b in (1.0, 2.0) for r in (4, 9, 25, 30.5) if _n_candidates(len(w), b, r, max(w)) <= 2e6]


@pytest.mark.parametrize("weights,beta,radius", WEIGHTED)
def test_same_modes_with_weights(weights, beta, radius):
    s = HyperbolicCrossIndexSet(radius, len(weights), weights=weights, beta=beta)
    ref_modes, ref_starts = brute_force_modes(s, radius)
    assert torch.equal(s._modes, ref_modes)
    assert s.radius_starts == ref_starts


@pytest.mark.parametrize("n_modes_per_dim,beta", [((19, 19), 2.0), ((19, 11), 2.0), ((7, 7, 5), 2.0), ((9, 13), 1.0)])
def test_same_modes_from_n_modes_per_dim(n_modes_per_dim, beta):
    """the constructor used by the FNOs (anisotropic weights from the extents)"""
    s = HyperbolicCrossIndexSet.from_n_modes_per_dim(n_modes_per_dim, beta=beta)
    ref_modes, ref_starts = brute_force_modes(s, s.radius)
    assert torch.equal(s._modes, ref_modes)
    assert s.radius_starts == ref_starts


def test_high_dimension_is_feasible():
    """d = 8, radius 81, beta = 2 (|HC| = 885,249): the brute force would enumerate 19^8 = 1.7e10 candidates"""
    t0 = time.time()
    s = HyperbolicCrossIndexSet(81, 8, beta=2.0)
    m = s.modes()
    assert time.time() - t0 < 30
    assert m.shape == (885249, 8) and len(torch.unique(m, dim=0)) == len(m)
    radii = torch.where(m == 0, torch.ones_like(m), m.abs()).to(torch.float64).pow(2).prod(dim=1)
    assert bool((radii <= 81).all())
    # completeness: the modes supported in the first 3 coordinates are exactly the 3-dimensional hyperbolic cross
    sub = HyperbolicCrossIndexSet(81, 3, beta=2.0).modes()
    in_first3 = m[(m[:, 3:] == 0).all(dim=1)][:, :3]
    assert {tuple(r) for r in in_first3.tolist()} == {tuple(r) for r in sub.tolist()}
