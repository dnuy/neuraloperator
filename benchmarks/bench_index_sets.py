"""
Timing of index-set constructions in dimension d, for one weighted set (symmetric order-dependent weights:
interaction order <= 2, beta = 2, radius 81; all methods give the same set, checked):
  brute force             meshgrid over [-m, m]^d, then filter (only while (2m+1)^d <= 2e7)
  HyperbolicCrossIndexSet iterative candidates with order_weights (exact arithmetic of the class)
  weighted_index_set      structured r (product / sum / max), iterative
  lower_set, plain r      a black-box r(h) evaluated on whole vectors (O(d) per evaluation)
  lower_set, updatable r  r updated coordinate by coordinate, tree construction (O(1) per evaluation)

  OMP_NUM_THREADS=2 python benchmarks/bench_index_sets.py --out timings.json
"""
import argparse
import json
import time
from math import ceil

import torch

from neuralop.layers.index_sets import HyperbolicCrossIndexSet, weighted_index_set, lower_set, PODRadius

p = argparse.ArgumentParser()
p.add_argument("--out", required=True); p.add_argument("--dims", type=int, nargs="+",
                                                      default=[2, 3, 4, 6, 8, 10, 15, 20, 30, 50, 70, 100])
p.add_argument("--max-seconds", type=float, default=200.0, help="skip a method for larger d once it exceeds this")
a = p.parse_args()
BETA, R = 2.0, 81
ORDER = [1.0, 1.0]                      # Gamma_1 = Gamma_2 = 1, Gamma_q = 0 for q >= 3


def brute(d):
    m = ceil(R ** (1 / BETA))
    if (2 * m + 1) ** d > 2e7:
        return None
    g = torch.arange(-m, m + 1)
    h = torch.stack(torch.meshgrid(*[g] * d, indexing="ij"), -1).reshape(-1, d)
    a_ = h.abs().to(torch.float64)
    prod = torch.where(a_ == 0, torch.ones_like(a_), a_ ** BETA).prod(1)
    q = (h != 0).sum(1)
    return h[(q <= 2) & (prod <= R)]


methods = {
    "brute force": brute,
    "HyperbolicCrossIndexSet": lambda d: HyperbolicCrossIndexSet(R, d, beta=BETA, order_weights=ORDER).modes(),
    "weighted_index_set": lambda d: weighted_index_set(R, d, combine="prod", beta=BETA, order_weights=ORDER).modes(),
    "lower_set, plain r": lambda d: lower_set(PODRadius(BETA, order_weights=lambda q: 1.0 if q <= 2 else 0.0), d, R,
                                              update=False).modes(),
    "lower_set, updatable r": lambda d: lower_set(PODRadius(BETA, order_weights=lambda q: 1.0 if q <= 2 else 0.0), d,
                                                  R, update=True).modes(),
}
res = {"dims": a.dims, "beta": BETA, "radius": R, "threads": torch.get_num_threads(), "size": {}, "seconds": {}}
skip = set()
for d in a.dims:
    sizes = {}
    for name, f in methods.items():
        if name in skip:
            continue
        t0 = time.perf_counter(); m = f(d); dt = time.perf_counter() - t0
        if m is None:
            continue
        res["seconds"].setdefault(name, {})[d] = dt
        sizes[name] = {tuple(row) for row in m.tolist()} if len(m) < 2e5 else len(m)
        if dt > a.max_seconds:
            skip.add(name)
        print(f"d={d:3d} {name:24s} {len(m):9,d} modes {dt:9.3f} s", flush=True)
    ref = next(iter(sizes.values()))
    assert all(v == ref for v in sizes.values()), f"methods disagree at d={d}"
    res["size"][d] = ref if isinstance(ref, int) else len(ref)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
