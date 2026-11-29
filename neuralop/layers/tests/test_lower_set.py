"""LowerSet(r, d, R): {h : r(h) <= R} for a given monotone, updatable r, without storing the modes."""
from math import comb

import pytest
import torch

from neuralop.layers.index_sets import (BoxRadius, HyperbolicCrossIndexSet, LowerSet, PODRadius, TotalDegreeRadius,
                                        lower_set)


def as_set(m):
    return {tuple(row) for row in m.tolist()}


def radius_of(r, h):
    """r(h) on whole vectors, as a fold over extend (the reference for an updatable radius)"""
    state = r.initial()
    state = tuple(x.expand(len(h)).clone() for x in state) if isinstance(state, tuple) else state.expand(len(h)).clone()
    for j in range(h.shape[1]):
        state = r.extend(state, j, h[:, j])
    return r.radius(state)


def brute(r, d, R, k):
    g = torch.arange(-k, k + 1)
    h = torch.stack(torch.meshgrid(*[g] * d, indexing="ij"), -1).reshape(-1, d)
    return as_set(h[radius_of(r, h) <= R])


@pytest.mark.parametrize("weights,order_weights", [(None, None), ([1.0, 0.5, 0.25], None),
                                                   ([1.0, 0.5, 0.25], [1.0, 0.4, 0.1]), (None, [1.0, 1.0])])
def test_pod_equals_hyperbolic_cross(weights, order_weights):
    hc = HyperbolicCrossIndexSet(25, 3, weights=weights, beta=2.0, order_weights=order_weights)
    r = PODRadius(2.0, None if weights is None else (lambda j: weights[j]),
                  None if order_weights is None else (lambda q: (order_weights + [0.0] * 3)[q - 1]))
    ls = lower_set(r, 3, 25)
    m = ls.modes()
    assert len(m) == ls.n_modes and as_set(m) == as_set(hc.modes())
    assert bool((ls.radii[1:] >= ls.radii[:-1]).all())
    assert torch.allclose(ls.radii, radius_of(r, m), rtol=1e-12, atol=0)       # radii belong to the modes, in order


@pytest.mark.parametrize("r,R,k", [(TotalDegreeRadius(1.0, lambda j: [1.0, 0.5, 0.25][j]), 6, 7),
                                   (TotalDegreeRadius(2.0), 10, 4),
                                   (BoxRadius(lambda j: [1.0, 0.5, 2.0][j]), 3, 7),
                                   (PODRadius(1.0, lambda j: 0.5 ** j, lambda q: 2.0 ** (1 - q)), 5, 6)])
def test_against_brute_force(r, R, k):
    assert as_set(lower_set(r, 3, R).modes()) == brute(r, 3, R, k)


def test_evaluation_count():
    class Counting(TotalDegreeRadius):
        n = 0

        def radius(self, state):
            Counting.n += len(state)
            return state
    s = lower_set(Counting(1.0, lambda j: [1.0, 0.7, 0.4, 0.3][j]), 4, 5)
    assert Counting.n <= 3 * 4 * s.n_modes + 1          # each node: itself + the two failing neighbours, per coordinate


def test_non_monotone_r_is_detected():
    r = PODRadius(2.0, weights=lambda j: [1.0, 3.0][j])         # gamma_2 = 3 > 1: adding h_2 = +-1 lowers r
    with pytest.raises(ValueError, match="not monotone"):
        lower_set(r, 2, 4)


def test_modes_not_stored_and_regenerated_identically():
    r = PODRadius(2.0, lambda j: 1.0 / (j + 1), lambda q: 1.0 if q <= 2 else 0.0)
    a = lower_set(r, 6, 49)
    b = lower_set(r, 6, 49, store_modes=True)
    assert a._modes is None
    assert torch.equal(a.modes(), b.modes()) and torch.equal(a.modes(), a.modes())
    assert torch.equal(a.radii, b.radii)


@pytest.mark.parametrize("z,n", [((1, 721), 1024), ((1, 5, 13), 101)])
def test_lattice_positions(z, n):
    s = lower_set(PODRadius(2.0), len(z), 81, lattice=(z, n))
    m = s.modes()
    ref = (m * torch.as_tensor(z)).sum(1) % n
    assert s._positions[("lattice", tuple(z), n)].dtype == torch.int32
    assert torch.equal(s.lattice_positions(z, n), ref)
    assert torch.equal(lower_set(PODRadius(2.0), len(z), 81).lattice_positions(z, n), ref)   # computed on demand


@pytest.mark.parametrize("shape", [(64, 64), (32, 20, 17)])
def test_grid_positions(shape):
    s = lower_set(TotalDegreeRadius(1.0), len(shape), 8, grid=shape)
    m = s.modes()
    ref = torch.zeros(len(m), dtype=torch.long)
    for j, mj in enumerate(shape):
        ref = ref * mj + m[:, j] % mj
    assert torch.equal(s.grid_positions(shape), ref)
    # = the position in the unshifted spectrum, as torch indexes it
    x = torch.zeros(shape, dtype=torch.long)
    x[tuple(m[:, j] % shape[j] for j in range(len(shape)))] = torch.arange(1, len(m) + 1)
    assert torch.equal(x.reshape(-1)[ref], torch.arange(1, len(m) + 1))
    with pytest.raises(ValueError, match="too small"):
        s.grid_positions(shape[:-1] + (16,))       # |h_last| <= 8 does not fit in 16 points (8 = -8 mod 16)


def test_order_dependent_weights_in_dimension_30():
    """interaction order <= 2, beta = 2, R = 81, d = 30: exact count (as for HyperbolicCrossIndexSet)"""
    d, R = 30, 81
    s = lower_set(PODRadius(2.0, order_weights=lambda q: 1.0 if q <= 2 else 0.0), d, R)
    a1 = sum(1 for k in range(1, 10) if k * k <= R)
    a2 = sum(1 for k in range(1, 10) for l in range(1, 10) if (k * l) ** 2 <= R)
    assert s.n_modes == 1 + d * 2 * a1 + comb(d, 2) * 4 * a2
    assert int((s.modes() != 0).sum(1).max()) == 2


class WeightedTotalDegree:
    """a user-defined updatable radius: r(h) = sum_j |h_j| / gamma_j (state: the partial sum)"""
    def __init__(self, gamma):
        self.gamma = gamma

    def initial(self):
        return torch.zeros(1, dtype=torch.float64)

    def extend(self, state, j, hj):
        return state + hj.abs().to(torch.float64) / self.gamma[j]

    def radius(self, state):
        return state


def test_custom_updatable_radius_against_brute_force():
    r = WeightedTotalDegree([1.0, 0.5, 0.25])
    s = LowerSet(r, 3, 6)
    assert as_set(s.modes()) == brute(r, 3, 6, 7)
