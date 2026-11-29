"""
Timing of one spectral layer, forward + backward, SpectralConv vs IndexedSpectralConv (same weights), for the
index sets of the lattice/hyperbolic-cross FNOs. Prints the median time per call and the speed-up, and checks
that both give the same output.

  OMP_NUM_THREADS=2 python benchmarks/bench_indexed_conv.py [--device cuda] [--channels 16 64] [--repeats 20]
"""
import argparse
import statistics
import time

import torch

from neuralop.layers.spectral_convolution import SpectralConv
from neuralop.layers.indexed_spectral_convolution import IndexedSpectralConv
from neuralop.layers.tests.test_indexed_spectral_conv import _setup

p = argparse.ArgumentParser()
p.add_argument("--device", default="cpu"); p.add_argument("--channels", type=int, nargs="+", default=[16, 64])
p.add_argument("--batch", type=int, default=16); p.add_argument("--repeats", type=int, default=20)
p.add_argument("--model", action="store_true", help="also time one training step of the whole FNO")
p.add_argument("--no-layer", action="store_true", help="skip the single-layer timings")
p.add_argument("--configs", nargs="+", default=["hc-grid:9", "hc-grid:225", "box-lat:9", "box-lat:13",
                                                 "hc-lat:9", "hc-lat:225", "box-grid:9"])
a = p.parse_args()
dev = a.device


def sync():
    if dev == "cuda":
        torch.cuda.synchronize()


def time_call(layer, x, repeats):
    ts = []
    for k in range(repeats + 3):
        xx = x.detach().requires_grad_(True)
        sync(); t0 = time.perf_counter()
        y = layer(xx)
        y.real.sum().backward()
        sync(); t = time.perf_counter() - t0
        if k >= 3:                     # warm-up
            ts.append(t)
        layer.zero_grad(set_to_none=True)
    return statistics.median(ts)


print(f"device {dev}, threads {torch.get_num_threads()}, batch {a.batch}, forward+backward of one layer (ms)")
if a.no_layer:
    a_configs_layer = []
else:
    a_configs_layer = a.configs
print(f"{'config':14s} {'d':>4s} {'|A|':>5s} {'SpectralConv':>13s} {'Indexed':>9s} {'speed-up':>9s}  max|diff|")
for cfg in a_configs_layer:
    kind, M = cfg.split(":"); M = int(M)
    for d in a.channels:
        index_set, transform, n_modes, shape = _setup(kind, M)
        torch.manual_seed(0)
        ref = SpectralConv(d, d, n_modes, complex_data=True, index_set=index_set, spectral_transform=transform).to(dev)
        new = IndexedSpectralConv(d, d, n_modes, complex_data=True, index_set=index_set,
                                  spectral_transform=transform).to(dev)
        new.load_state_dict(ref.state_dict())
        x = torch.randn(a.batch, d, *shape, dtype=torch.cfloat, device=dev)
        with torch.no_grad():
            diff = (ref(x) - new(x)).abs().max().item()
        n_a = ref.weight.tensor.shape[2:].numel()
        t_ref, t_new = time_call(ref, x, a.repeats), time_call(new, x, a.repeats)
        print(f"{cfg:14s} {d:4d} {n_a:5d} {1e3 * t_ref:13.2f} {1e3 * t_new:9.2f} {t_ref / t_new:9.2f}  {diff:.1e}")


# ----------------------------------------------------------------------------- whole model (one training step)
def bench_model(kind, M, d, L, repeats):
    from neuralop.models import FNO
    from neuralop.layers.embeddings import GridEmbedding2D
    index_set, transform, n_modes, shape = _setup(kind, M)
    kw = dict(n_modes=n_modes, in_channels=1, out_channels=1, hidden_channels=d, n_layers=L, fno_skip="linear",
              use_channel_mlp=False, projection_channel_ratio=0, lifting_channel_ratio=0, complex_data=True,
              index_set=index_set, spectral_transform=transform, positional_embedding=None)
    from neuralop.layers.fast_complex import use_fast_complex
    torch.manual_seed(0); ref = FNO(**kw).to(dev)
    torch.manual_seed(0); new = FNO(conv_module=IndexedSpectralConv, **kw).to(dev)
    new.load_state_dict(ref.state_dict())
    fast = FNO(conv_module=IndexedSpectralConv, **kw).to(dev); fast.load_state_dict(ref.state_dict())
    use_fast_complex(fast)
    x = torch.randn(a.batch, 1, *shape, dtype=torch.cfloat, device=dev)
    out = []
    for model in (ref, new, fast):
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        ts = []
        for k in range(repeats + 3):
            sync(); t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True); model(x).abs().mean().backward(); opt.step()
            sync()
            if k >= 3:
                ts.append(time.perf_counter() - t0)
        out.append(statistics.median(ts))
    return out


if a.model:
    print(f"\nwhole FNO, one training step (fwd+bwd+Adam), batch {a.batch} (ms); 'vs grid' = time of the standard "
          "FNO (box on the grid, M=9, defaults) / this configuration, fully optimised")
    print(f"{'config':14s} {'L':>2s} {'d':>4s} {'default':>9s} {'Indexed':>9s} {'+complex':>9s} {'speed-up':>9s} {'vs grid':>8s}")
    rows = {}
    for cfg in a.configs:
        kind, M = cfg.split(":")
        for L, d in [(2, 16), (2, 64), (4, 64)]:
            rows[(cfg, L, d)] = bench_model(kind, int(M), d, L, a.repeats)
    for (cfg, L, d), (t_ref, t_new, t_fast) in rows.items():
        base = rows.get(("box-grid:9", L, d), (float("nan"),))[0]
        print(f"{cfg:14s} {L:2d} {d:4d} {1e3 * t_ref:9.2f} {1e3 * t_new:9.2f} {1e3 * t_fast:9.2f} {t_ref / t_fast:9.2f} {base / t_fast:8.2f}")
