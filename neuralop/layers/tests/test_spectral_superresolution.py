"""
Regression tests: evaluating a spectral layer on a grid of a different size than its input
("zero-shot super-resolution": input on n points, output_shape = N points).

The output of a spectral convolution is a trigonometric polynomial with frequencies in the
selected index set. Evaluated on another grid it must equal that same trigonometric polynomial
sampled on the other grid, i.e. the exact Fourier interpolation of the output on the input grid.

These tests failed before the fix: the centred (fftshifted) spectrum was zero-padded at the end
by ``ifftn(s=...)``, so a negative frequency -k ended up at +(n-k) on the finer grid. The values at
the coarse grid points were still right (aliasing), the values in between were wrong.
"""
import itertools

import pytest
import torch

from ..index_sets import HyperbolicCrossIndexSet
from ..spectral_convolution import SpectralConv
from ..spectral_transforms import RegularGridFFT

torch.manual_seed(0)


def grid(shape, dtype=torch.float64):
    axes = [torch.arange(n, dtype=dtype) / n for n in shape]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=0)  # (d, *shape)


def trig_poly(coeffs, shape):
    """sum_k c_k exp(2 pi i k.x) on the grid of the given shape; coeffs: {k: (channels,) complex}."""
    x = grid(shape)
    out = 0
    for k, c in coeffs.items():
        phase = sum(kj * xj for kj, xj in zip(k, x))
        out = out + c[:, None].reshape(-1, *[1] * len(shape)) * torch.exp(2j * torch.pi * phase)
    return out  # (channels, *shape)


def random_trig_poly(d, K, channels=2, real=False):
    coeffs = {}
    for k in itertools.product(range(-K, K + 1), repeat=d):
        coeffs[k] = torch.randn(channels, dtype=torch.complex128)
    if real:  # c_{-k} = conj(c_k)
        for k in list(coeffs):
            mk = tuple(-kj for kj in k)
            if k == mk:
                coeffs[k] = coeffs[k].real.to(torch.complex128)
            elif k > mk:
                coeffs[k] = coeffs[mk].conj()
    return coeffs


def fourier_interpolate(x, shape):
    """Exact trigonometric interpolation (no Nyquist content assumed), complex or real input."""
    dims = tuple(range(2, x.ndim))
    X = torch.fft.fftshift(torch.fft.fftn(x, dim=dims, norm="forward"), dim=dims)
    Y = torch.zeros(*x.shape[:2], *shape, dtype=X.dtype)
    src, dst = [slice(None)] * 2, [slice(None)] * 2
    for n, N in zip(x.shape[2:], shape):
        lo, hi = max(-(n // 2), -(N // 2)), min(n - n // 2 - 1, N - N // 2 - 1)
        src.append(slice(n // 2 + lo, n // 2 + hi + 1))
        dst.append(slice(N // 2 + lo, N // 2 + hi + 1))
    Y[tuple(dst)] = X[tuple(src)]
    y = torch.fft.ifftn(torch.fft.ifftshift(Y, dim=dims), dim=dims, norm="forward")
    return y if x.is_complex() else y.real


SIZES_2D = [((32, 32), (64, 64)), ((31, 31), (63, 63)), ((32, 32), (63, 65)),
            ((64, 64), (32, 32)), ((16, 24), (48, 40))]


@pytest.mark.parametrize("n,N", SIZES_2D)
@pytest.mark.parametrize("complex_data", [True, False])
@pytest.mark.parametrize("hermitian", [True, False])
def test_regular_grid_fft_resize_is_trig_interpolation(n, N, complex_data, hermitian):
    if complex_data and not hermitian:
        pytest.skip("hermitian flag only affects real data")
    K = 5  # well below every Nyquist frequency involved
    coeffs = random_trig_poly(2, K, real=not complex_data)
    x = trig_poly(coeffs, n)[None]
    want = trig_poly(coeffs, N)[None]
    if not complex_data:
        x, want = x.real, want.real
    T = RegularGridFFT(order=2, complex_data=complex_data, fft_norm="forward",
                       enforce_hermitian_symmetry=hermitian)
    x_fft, state = T.forward_transform(x)
    got = T.inverse_transform(x_fft, tuple(N), state)
    assert got.shape == want.shape
    torch.testing.assert_close(got, want, rtol=0, atol=1e-10)


@pytest.mark.parametrize("d,n,N", [(1, (32,), (96,)), (1, (33,), (20,)), (3, (12, 12, 12), (20, 18, 24))])
@pytest.mark.parametrize("complex_data", [True, False])
def test_regular_grid_fft_resize_other_dimensions(d, n, N, complex_data):
    coeffs = random_trig_poly(d, 3, real=not complex_data)
    x = trig_poly(coeffs, n)[None]
    want = trig_poly(coeffs, N)[None]
    if not complex_data:
        x, want = x.real, want.real
    T = RegularGridFFT(order=d, complex_data=complex_data, fft_norm="forward")
    x_fft, state = T.forward_transform(x)
    got = T.inverse_transform(x_fft, tuple(N), state)
    torch.testing.assert_close(got, want, rtol=0, atol=1e-10)


@pytest.mark.parametrize("complex_data", [True, False])
@pytest.mark.parametrize("index_set", ["hyperrectangle", "hyperbolic_cross"])
@pytest.mark.parametrize("n,N", [((32, 32), (64, 64)), ((32, 32), (48, 80)), ((64, 64), (32, 32))])
def test_spectral_conv_output_shape_equals_fourier_interpolation(complex_data, index_set, n, N):
    """SpectralConv(x, output_shape=N) == Fourier interpolation of SpectralConv(x) to N.

    Holds exactly because the output is band-limited to the selected modes (no skip path here)."""
    n_modes = (9, 9)
    kwargs = dict(complex_data=complex_data, n_modes=n_modes)
    if index_set == "hyperbolic_cross":
        kwargs["index_set"] = HyperbolicCrossIndexSet(radius=4, n_dim=2)
    conv = SpectralConv(3, 4, **kwargs)
    dtype = torch.cfloat if complex_data else torch.float32
    x =torch.randn(2, 3, *n, dtype=dtype)
    with torch.no_grad():
        y_n = conv(x)
        y_N = conv(x, output_shape=N)
    want = fourier_interpolate(y_n.to(torch.complex128 if complex_data else torch.float64), N)
    torch.testing.assert_close(y_N.to(want.dtype), want, rtol=0, atol=1e-4 * want.abs().max().item())
    # and at the common points (N a multiple of n) the values must coincide
    if all(Nj % nj == 0 for nj, Nj in zip(n, N)):
        sub = tuple([slice(None)] * 2 + [slice(None, None, Nj // nj) for nj, Nj in zip(n, N)])
        torch.testing.assert_close(y_N[sub], y_n, rtol=0, atol=1e-4 * y_n.abs().max().item())
