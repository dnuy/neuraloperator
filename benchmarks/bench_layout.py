"""
Does a channels-last memory layout avoid the copies (transposes) around the matrix products? Forward + backward
of the two building blocks, channels-first (as now) vs channels-last, after checking that both compute the same.

  complex 1x1 map:  cf  y[b,o,n] = sum_i W[o,i] x[b,i,n]     (b, c, N): matmul per sample (current FastComplexValued)
                    cl  y[b,n,o] = sum_i x[b,n,i] W[o,i]     (b, N, c): one GEMM on (b*N, c)
  spectral layer:   cf  fft over the last dim, index_select, permute+contiguous to (A, b, i), weights (i, o, A)
                        permute+contiguous to (A, i, o), bmm, index_copy, ifft   (current IndexedSpectralConv)
                    cl  fft over dim 1 of (b, N, c), index_select -> (b, A, i), transpose (a view) to (A, b, i),
                        weights stored as (A, i, o), bmm, transpose back (a view), index_copy, ifft over dim 1

  OMP_NUM_THREADS=2 python benchmarks/bench_layout.py [--device cuda]
"""
import argparse
import statistics
import time

import torch

p = argparse.ArgumentParser()
p.add_argument("--device", default="cpu"); p.add_argument("--repeats", type=int, default=20)
p.add_argument("--batch", type=int, default=16); p.add_argument("--n", type=int, default=1024)
a = p.parse_args()
dev = a.device


def sync():
    if dev == "cuda":
        torch.cuda.synchronize()


def timed(fn, inputs, repeats):
    ts = []
    for k in range(repeats + 3):
        ins = [t.detach().clone().requires_grad_(True) for t in inputs]
        sync(); t0 = time.perf_counter()
        y = fn(*ins)
        (y.abs() ** 2).sum().backward()          # layout-independent, every mode gets a gradient
        sync()
        if k >= 3:
            ts.append(time.perf_counter() - t0)
    return statistics.median(ts), y.detach(), [t.grad for t in ins]


# ----------------------------------------------------------------------------- complex 1x1 map
def map_cf(x, w):            # x (b, c, N), w (o, i)
    return torch.matmul(w, x)


def map_cl(x, w):            # x (b, N, c)
    b, n, c = x.shape
    return (x.reshape(b * n, c) @ w.transpose(0, 1)).reshape(b, n, -1)


# ----------------------------------------------------------------------------- spectral layer (lattice: 1D FFT)
def spec_cf(x, w, idx):      # x (b, i, N), w (i, o, A)
    b, ci, n = x.shape
    xs = torch.fft.fft(x, dim=-1, norm="forward").index_select(-1, idx)                    # (b, i, A)
    out = torch.bmm(xs.permute(2, 0, 1).contiguous(), w.permute(2, 0, 1).contiguous())    # (A, b, o)
    out = out.permute(1, 2, 0)                                                             # (b, o, A)
    full = torch.zeros(b, w.shape[1], n, dtype=out.dtype, device=x.device).index_copy(-1, idx, out)
    return torch.fft.ifft(full, dim=-1, norm="forward")


def spec_cf_modemajor(x, w, idx):   # x (b, i, N) channels-first; the selection produces (A, b*i) directly
    b, ci, n = x.shape
    xf = torch.fft.fft(x, dim=-1, norm="forward").reshape(b * ci, n)
    xs = xf.transpose(0, 1).index_select(0, idx).reshape(-1, b, ci)                         # (A, b, i), contiguous
    out = torch.bmm(xs, w.permute(2, 0, 1).contiguous())                                   # (A, b, o)
    co = w.shape[1]
    full = torch.zeros(n, b * co, dtype=out.dtype, device=x.device).index_copy(0, idx, out.reshape(-1, b * co))
    return torch.fft.ifft(full.transpose(0, 1).reshape(b, co, n), dim=-1, norm="forward")


def spec_cl(x, w, idx):      # x (b, N, i), w (A, i, o)
    b, n, ci = x.shape
    xs = torch.fft.fft(x, dim=1, norm="forward").index_select(1, idx)                      # (b, A, i)
    out = torch.bmm(xs.transpose(0, 1), w).transpose(0, 1)                                 # (b, A, o) (views)
    full = torch.zeros(b, n, w.shape[2], dtype=out.dtype, device=x.device).index_copy(1, idx, out)
    return torch.fft.ifft(full, dim=1, norm="forward")


print(f"device {dev}, threads {torch.get_num_threads()}, batch {a.batch}, N {a.n}; forward+backward (ms)")
print(f"{'block':10s} {'c':>4s} {'|A|':>5s} {'channels-first':>15s} {'channels-last':>14s} {'ratio':>6s} "
      f"{'cf mode-major':>14s} {'ratio':>6s}  max|diff|")
g = torch.Generator(device="cpu").manual_seed(0)
for c in (16, 64):
    x = torch.randn(a.batch, c, a.n, dtype=torch.cfloat, generator=g).to(dev)
    w = torch.randn(c, c, dtype=torch.cfloat, generator=g).to(dev)
    t1, y1, g1 = timed(map_cf, [x, w], a.repeats)
    t2, y2, g2 = timed(map_cl, [x.transpose(1, 2).contiguous(), w], a.repeats)
    d = max((y1 - y2.transpose(1, 2)).abs().max().item(), (g1[1] - g2[1]).abs().max().item() / g1[1].abs().max().item())
    print(f"{'1x1 map':10s} {c:4d} {'':>5s} {1e3 * t1:15.2f} {1e3 * t2:14.2f} {t1 / t2:6.2f}  {d:.1e}")
    for n_a in (33, 241, 729):
        idx = torch.randperm(a.n, generator=g)[:n_a].to(dev)
        ws = torch.randn(c, c, n_a, dtype=torch.cfloat, generator=g).to(dev)
        t1, y1, g1 = timed(lambda x, w: spec_cf(x, w, idx), [x, ws], a.repeats)
        t2, y2, g2 = timed(lambda x, w: spec_cl(x, w, idx), [x.transpose(1, 2).contiguous(), ws.permute(2, 0, 1).contiguous()],
                           a.repeats)
        t3, y3, g3 = timed(lambda x, w: spec_cf_modemajor(x, w, idx), [x, ws], a.repeats)
        d = max((y1 - y2.transpose(1, 2)).abs().max().item() / y1.abs().max().item(),
                (g1[1] - g2[1].permute(1, 2, 0)).abs().max().item() / g1[1].abs().max().item(),
                (y1 - y3).abs().max().item() / y1.abs().max().item(),
                (g1[1] - g3[1]).abs().max().item() / g1[1].abs().max().item())
        print(f"{'spectral':10s} {c:4d} {n_a:5d} {1e3 * t1:15.2f} {1e3 * t2:14.2f} {t1 / t2:6.2f} "
              f"{1e3 * t3:14.2f} {t1 / t3:6.2f}  {d:.1e}")
