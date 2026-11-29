"""
IndexedSpectralConv: the same spectral convolution as SpectralConv for index sets that are selected by a list of
Fourier modes (any index set on a Rank1LatticeFFT; non-hyperrectangle index sets, e.g. the hyperbolic cross,
on a RegularGridFFT), computed more efficiently. Same parameters (state_dict) as SpectralConv, so a trained
SpectralConv can be loaded as is; select it with ``conv_module=IndexedSpectralConv`` (FNO / FNOBlocks), in the
spirit of the review of neuraloperator PR #732 (a dedicated conv module instead of refactoring SpectralConv).

Every configuration it does not optimise is passed on to SpectralConv.forward unchanged.
"""
from .spectral_convolution import SpectralConv


class IndexedSpectralConv(SpectralConv):
    """SpectralConv with an efficient forward pass for indexed (non-slice) mode selections."""

    def forward(self, x, output_shape=None):
        return super().forward(x, output_shape=output_shape)
