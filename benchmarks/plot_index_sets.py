"""Figure for benchmarks/bench_index_sets.py:  python benchmarks/plot_index_sets.py timings.json out_stem"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

res = json.load(open(sys.argv[1]))
stem = sys.argv[2]
size = {int(k): v for k, v in res["size"].items()}
style = {"brute force": ("#666666", "x", (0, (1, 1))),
         "HyperbolicCrossIndexSet": ("#0072B2", "o", "-"),
         "weighted_index_set": ("#009E73", "s", "-"),
         "lower_set, plain r": ("#D55E00", "^", "--"),
         "lower_set, updatable r": ("#CC79A7", "D", "-")}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#dddddd", "grid.linewidth": 0.6})
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True, sharey=True)
for name, (col, mk, ls) in style.items():
    t = {int(d): s for d, s in res["seconds"].get(name, {}).items()}
    if not t:
        continue
    ds = sorted(t)
    ax[0].plot(ds, [t[d] for d in ds], color=col, marker=mk, ls=ls, lw=1.6, ms=5, label=name)
    ax[1].plot([size[d] for d in ds], [t[d] for d in ds], color=col, marker=mk, ls=ls, lw=1.6, ms=5)
ns = sorted(size.values())
ax[1].plot(ns, [2e-6 * n for n in ns], color="#999999", lw=0.9, ls=":", label=r"$\propto |\mathcal{A}|$")
for k in (0, 1):
    ax[k].set_xscale("log"); ax[k].set_yscale("log")
ax[0].set_xlabel("dimension d"); ax[1].set_xlabel(r"size of the index set $|\mathcal{A}|$")
ax[0].set_ylabel("construction time (s)")
ax[0].set_title("(a) time against the dimension", fontsize=9)
ax[1].set_title("(b) time against the size of the set", fontsize=9)
handles, labels = ax[0].get_legend_handles_labels()
h1, l1 = ax[1].get_legend_handles_labels()
fig.legend(handles + h1, labels + l1, loc="outside lower center", ncol=6, frameon=False)
fig.suptitle(rf"Index-set construction: order-dependent weights (interaction order $\leq 2$), $\beta = {res['beta']:g}$, "
             f"R = {res['radius']:g}; laptop CPU, {res['threads']} threads; all methods give the same set", fontsize=9)
fig.savefig(stem + ".png", dpi=150); fig.savefig(stem + ".pdf")
print(stem + ".png")
