"""
Timing of index-set constructions in dimension d, for one weighted set (symmetric order-dependent weights:
interaction order <= 2, beta = 2, radius 81; all methods give the same set, checked):
  brute force             meshgrid over [-m, m]^d, then filter (only while (2m+1)^d <= 2e7)
  HyperbolicCrossIndexSet iterative candidates with order_weights (exact arithmetic of the class)
  LowerSet, modes         updatable r (PODRadius), tree construction, the modes assembled (store_modes=True)
  LowerSet, positions     the same construction, only radii and lattice positions h.z mod n (int32) kept, no modes
                          (what the FNO layer needs); compared by size only

  OMP_NUM_THREADS=2 python benchmarks/bench_index_sets.py --out timings.json
"""
import argparse
import json
import time
from math import ceil

import torch

from neuralop.layers.index_sets import HyperbolicCrossIndexSet, LowerSet, PODRadius

p = argparse.ArgumentParser()
p.add_argument("--out", required=True); p.add_argument("--dims", type=int, nargs="+",
                                                      default=[2, 3, 4, 6, 8, 10, 15, 20, 30, 50, 70, 100])
p.add_argument("--max-seconds", type=float, default=200.0, help="skip a method for larger d once it exceeds this")
a = p.parse_args()
BETA, R = 2.0, 81
ORDER = [1.0, 1.0]                      # Gamma_1 = Gamma_2 = 1, Gamma_q = 0 for q >= 3
POD = PODRadius(BETA, order_weights=lambda q: 1.0 if q <= 2 else 0.0)
N = 2 ** 31 - 1                           # a lattice size (prime) and some generating vector, for the positions
Z = [pow(7, j, N) for j in range(max(a.dims))]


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
    "LowerSet, modes": lambda d: LowerSet(POD, d, R, store_modes=True).modes(),
    "LowerSet, positions": lambda d: LowerSet(POD, d, R, lattice=(Z[:d], N)).n_modes,
}
res = {"dims": a.dims, "beta": BETA, "radius": R, "threads": torch.get_num_threads(), "size": {}, "seconds": {}}
skip = set()
for d in a.dims:
    sizes, sets = {}, []
    for name, f in methods.items():
        if name in skip:
            continue
        t0 = time.perf_counter(); m = f(d); dt = time.perf_counter() - t0
        if m is None:
            continue
        res["seconds"].setdefault(name, {})[d] = dt
        n = m if isinstance(m, int) else len(m)
        if not isinstance(m, int) and n < 2e5:
            sets.append({tuple(row) for row in m.tolist()})
        sizes[name] = n
        if dt > a.max_seconds:
            skip.add(name)
        print(f"d={d:3d} {name:24s} {n:9,d} modes {dt:9.3f} s", flush=True)
    assert len(set(sizes.values())) == 1 and all(s_ == sets[0] for s_ in sets), f"methods disagree at d={d}"
    res["size"][d] = next(iter(sizes.values()))
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
