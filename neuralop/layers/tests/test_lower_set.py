"""lower_set(r, d, R): {h : r(h) <= R} for a given monotone, computable r."""
from math import comb

import pytest
import torch

from neuralop.layers.index_sets import (HyperbolicCrossIndexSet, lower_set, pod_radius, weighted_index_set)


def as_set(m):
    return {tuple(row) for row in m.tolist()}


def brute(r, d, R, k):
    g = torch.arange(-k, k + 1)
    h = torch.stack(torch.meshgrid(*[g] * d, indexing="ij"), -1).reshape(-1, d)
    return as_set(h[r(h) <= R])


@pytest.mark.parametrize("weights,order_weights", [(None, None), ([1.0, 0.5, 0.25], None),
                                                   ([1.0, 0.5, 0.25], [1.0, 0.4, 0.1]), (None, [1.0, 1.0])])
def test_pod_equals_hyperbolic_cross(weights, order_weights):
    hc = HyperbolicCrossIndexSet(25, 3, weights=weights, beta=2.0, order_weights=order_weights)
    r = pod_radius(2.0, None if weights is None else (lambda j: weights[j]),
                   None if order_weights is None else (lambda q: (order_weights + [0.0] * 3)[q - 1]))
    ls = lower_set(r, 3, 25)
    assert as_set(ls.modes()) == as_set(hc.modes())
    assert bool((ls.radii[1:] >= ls.radii[:-1]).all())


@pytest.mark.parametrize("combine", ["sum", "max"])
def test_equals_weighted_index_set(combine):
    w = [1.0, 0.5, 0.25, 0.125]
    ref = weighted_index_set(6, 4, combine=combine, beta=1.0, weights=w).modes()
    wt = torch.as_tensor(w, dtype=torch.float64)
    r = (lambda h: (h.abs() / wt).sum(1)) if combine == "sum" else (lambda h: (h.abs() / wt).amax(1))
    assert as_set(lower_set(r, 4, 6).modes()) == as_set(ref)


def test_arbitrary_monotone_r_and_evaluation_count():
    calls = {"n": 0}

    def r(h):                       # monotone, but none of the product/sum/max structures
        calls["n"] += len(h)
        a = h.abs().to(torch.float64)
        return a.sum(1) + 0.5 * a.amax(1) * (h != 0).sum(1) + torch.sqrt(1 + (a ** 2).sum(1)) - 1
    s = lower_set(r, 3, 7.0)
    n_eval = calls["n"]                                   # (before the brute-force reference uses r as well)
    assert as_set(s.modes()) == brute(r, 3, 7.0, 8)
    assert n_eval <= 3 * 3 * len(s.modes()) + 2 * len(s.modes()) + 10    # construction + radii + check


def test_non_monotone_r_is_detected():
    r = pod_radius(2.0, weights=lambda j: [1.0, 3.0][j])         # gamma_2 = 3 > 1: adding h_2 = +-1 lowers r
    with pytest.raises(ValueError, match="not monotone"):
        lower_set(r, 2, 4)


def test_lattice_positions():
    s = lower_set(pod_radius(2.0), 2, 81, lattice=((1, 721), 1024))
    m = s.modes()
    assert torch.equal(s.positions, (m[:, 0] * 1 + m[:, 1] * 721) % 1024)


def test_order_dependent_weights_in_dimension_30():
    """interaction order <= 2, beta = 2, R = 81, d = 30: exact count (as for HyperbolicCrossIndexSet)"""
    d, R = 30, 81
    s = lower_set(pod_radius(2.0, order_weights=lambda q: 1.0 if q <= 2 else 0.0), d, R)
    a1 = sum(1 for k in range(1, 10) if k * k <= R)
    a2 = sum(1 for k in range(1, 10) for l in range(1, 10) if (k * l) ** 2 <= R)
    assert len(s.modes()) == 1 + d * 2 * a1 + comb(d, 2) * 4 * a2
