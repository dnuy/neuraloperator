"""
IndexedSpectralConv: the same spectral convolution as SpectralConv for index sets that are selected by a list of
Fourier modes (any index set on a Rank1LatticeFFT; non-hyperrectangle index sets, e.g. the hyperbolic cross,
on a RegularGridFFT), computed more efficiently. Same parameters (state_dict) as SpectralConv, so a trained
SpectralConv can be loaded as is; select it with ``conv_module=IndexedSpectralConv`` (FNO / FNOBlocks), in the
spirit of the review of neuraloperator PR #732 (a dedicated conv module instead of refactoring SpectralConv).

Optimisations, introduced one at a time (each tested against SpectralConv, outputs and gradients):
  1. selection on the *unshifted* spectrum with one precomputed flat index (frequency h of a size-m dimension
     at position h mod m): ``index_select`` / ``index_copy`` instead of fftshift + fancy indexing over several
     dimensions + ifftshift; the weights are not re-indexed when their index is the identity.
  2. the contraction out[b,o,a] = sum_i x[b,i,a] w[i,o,a] as one batched matrix product over the modes
     (torch.bmm on (|A|, b, in) x (|A|, in, out)) instead of tensorly's einsum (which, via opt_einsum, issued
     several small copies per mode).

  3. the same path for a hyperrectangle on the grid (the standard FNO), so that an optimised grid FNO can be
     compared with the optimised lattice/hyperbolic-cross variants.

Every configuration it does not optimise (real-valued data, separable or factorized weights, half/mixed precision, output on other points, resolution scaling) is passed on
to SpectralConv.forward unchanged.
"""
from dataclasses import dataclass

import torch

from .spectral_convolution import SpectralConv
from .spectral_transforms import Rank1LatticeFFT, RegularGridFFT


@dataclass
class _Plan:
    flat_index: torch.Tensor       # positions of the selected modes in the flattened, unshifted spectrum
    weight_index: torch.Tensor     # which weights belong to them (None: all, in order)
    fft_size: tuple


class IndexedSpectralConv(SpectralConv):
    """SpectralConv with an efficient forward pass (complex data, dense weights, same input and output points)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._plans = {}

    # ------------------------------------------------------------------ when the fast path applies
    def _fast_path(self, x, output_shape):
        t = self.spectral_transform
        indexed = isinstance(t, (Rank1LatticeFFT, RegularGridFFT))     # (a hyperrectangle on the grid included)
        same_points = output_shape is None or tuple(output_shape) == tuple(x.shape[2:])
        return (indexed and self.complex_data and t.complex_data and same_points
                and self.resolution_scaling_factor is None and not self.separable
                and self.fno_block_precision == "full" and torch.is_tensor(getattr(self.weight, "tensor", None)))

    # ------------------------------------------------------------------ index plan (from SpectralConv's own selection)
    def _plan(self, x):
        size = tuple(x.shape[2:])
        key = (x.device, size)
        plan = self._plans.get(key)
        if plan is not None:
            return plan
        t = self.spectral_transform
        sel = t.selection(index_set=self.index_set, fft_size=size, max_n_modes=self.max_n_modes,
                          true_n_modes=self.true_n_modes, separable=False, device=x.device)
        # slice selections (a hyperrectangle on the grid) -> explicit index lists, enumerated in the same
        # (row-major) order on the spectrum side and on the weight side
        wdims = self.weight.tensor.shape[2:]
        idx, w_idx = list(sel.x_index[2:]), list(sel.weight_index[2:])
        if any(isinstance(i, slice) for i in idx + w_idx):
            ax = [torch.arange(*i.indices(m), device=x.device) for i, m in zip(idx, size)]
            wx = [torch.arange(*i.indices(m), device=x.device) for i, m in zip(w_idx, wdims)]
            idx = [g.reshape(-1) for g in torch.meshgrid(*ax, indexing="ij")]
            w_idx = [g.reshape(-1) for g in torch.meshgrid(*wx, indexing="ij")]
        if isinstance(t, RegularGridFFT):
            # SpectralConv indexes the fftshift-ed spectrum: shifted position p <-> frequency p - m//2 <-> m-periodic
            # position (p - m//2) mod m of the unshifted spectrum
            flat = torch.zeros_like(idx[0])
            for p, m in zip(idx, size):
                flat = flat * m + (p - m // 2) % m
        else:
            flat = idx[0]               # lattice: already the position in the (unshifted) 1D spectrum
        # weight index -> one flat index over the weight's mode dimensions (a hyperrectangle on the lattice has
        # 2D weights (in, out, m1, m2) indexed by mode coordinates; other index sets a 1D list)
        w = torch.zeros_like(w_idx[0])
        for p, m in zip(w_idx, wdims):
            w = w * m + p
        n_w = int(torch.tensor(wdims).prod())
        if w.numel() == n_w and torch.equal(w, torch.arange(n_w, device=w.device)):
            w = None                    # identity: use the weights as they are (flattened view, no copy)
        plan = _Plan(flat_index=flat.to(torch.long).contiguous(), weight_index=w, fft_size=size)
        self._plans[key] = plan
        return plan

    # ------------------------------------------------------------------ forward
    def forward(self, x, output_shape=None):
        if not self._fast_path(x, output_shape):
            return super().forward(x, output_shape=output_shape)
        plan = self._plan(x)
        b, size = x.shape[0], plan.fft_size
        dims = tuple(range(-len(size), 0))
        x_fft = torch.fft.fftn(x.contiguous(), norm=self.fft_norm, dim=dims).reshape(b, self.in_channels, -1)
        x_sel = x_fft.index_select(-1, plan.flat_index)                          # (b, in, |A|)
        weight = self.weight.tensor.reshape(self.in_channels, self.out_channels, -1)     # view
        if plan.weight_index is not None:
            weight = weight.index_select(-1, plan.weight_index)
        # out[b,o,a] = sum_i x[b,i,a] w[i,o,a]: batched over the modes a
        # (contiguous operands: complex bmm on non-contiguous views copies every batch matrix separately)
        out_sel = torch.bmm(x_sel.permute(2, 0, 1).contiguous(),
                            weight.permute(2, 0, 1).contiguous()).permute(1, 2, 0)              # (b, out, |A|)
        out_fft = torch.zeros(b, self.out_channels, x_fft.shape[-1], device=x.device, dtype=out_sel.dtype)
        out_fft = out_fft.index_copy(-1, plan.flat_index, out_sel)
        out = torch.fft.ifftn(out_fft.reshape(b, self.out_channels, *size), norm=self.fft_norm, dim=dims)
        if self.bias is not None:
            out = out + self.bias
        return out
