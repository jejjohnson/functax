# Filters on grids

Role: ① primitive (`role-ladder`, `references/primitive.md`).
Unit: filter.

Open this when a gridded field must be smoothed, averaged over a window or summarised by its local mean and variance, on NumPy or inside a JAX `jit`, `vmap` or `grad`, with honest edges and gaps.

## Names

All of them live in `functax.filter`, which needs NumPy alone and imports JAX only when a JAX array arrives.

| Name | What it does |
|---|---|
| `gaussian_filter(x, sigma, *, truncate=4.0, axes=None, boundary="reflect", cval=0.0, mask=None, min_weight=1e-6)` | y = k_σ ⋆ x, one 1-D Gaussian pass per filtered axis, tap for tap as `scipy.ndimage.gaussian_filter`. |
| `box_filter(x, size, *, axes=None, boundary="reflect", cval=0.0, mask=None, min_weight=1e-6)` | The moving average over an odd box window, as `scipy.ndimage.uniform_filter`. |
| `correlate1d(x, weights, *, axis=-1, boundary="reflect", cval=0.0, mask=None, min_weight=1e-6)` | y(p) = ∑ⱼ wⱼ x(p + j) along one axis, for any odd-length weights. |
| `local_moments(x, size, *, axes=None, boundary="reflect", cval=0.0, mask=None, min_weight=1e-6)` | The windowed mean μ and variance σ² over a box, for despeckling and local standardisation. |
| `fft_filter(x, kernel, *, axes=None, boundary="reflect", cval=0.0, mask=None, min_weight=1e-6)` | The same correlation with a full kernel through the FFT, O(N log N) for any kernel size: a disc, an annulus, or a kernel tens of cells wide. |
| `median_filter(x, window, *, axes=None, boundary="reflect", cval=0.0, mask=None, chunk=None)` | The median of the valid values in each centred window, as `scipy.ndimage.median_filter`. |
| `percentile_filter(x, q, window, ...)` | The q-th percentile in each window, with NumPy's linear interpolation. |
| `window_map(reduce, x, window, ...)` | Any reduction over the last axis of the window stack; masked cells arrive as NaN. |
| `sliding_windows(x, window, ...)` | Every window centred on every cell, along a new last axis of length w. |
| `bilateral_filter(x, *, sigma_space, sigma_range, truncate=2.0, guide=None, ...)` | Edge-preserving smoothing: Gaussian weights times exp(−‖Δg‖² / 2σ_r²) on the guide g (x itself, or other bands on the same grid). |
| `band_pass(x, spacing, k_lo, k_hi, *, axes=None, mask=None)` | Keep the Fourier modes with k_lo ≤ \|k\| < k_hi over the chosen axes together, gaps filled with the mean and NaN after. |
| `fir_taps(cutoff, n_taps=None, *, window="lanczos", btype="low", attenuation_db=60.0)` | Lanczos or Kaiser windowed-sinc taps, cutoff as a fraction of Nyquist, as xrops `fir_filter`. |
| `butterworth_sos(cutoff, order, *, btype="low")` | Butterworth second-order sections from SciPy (the `functax[scipy]` extra). |
| `fir_filtfilt(x, taps, *, axis=-1)` | Zero-phase FIR along one axis, as `scipy.signal.filtfilt(taps, [1], x)`. |
| `sos_filtfilt(x, sos, *, axis=-1)` | Zero-phase second-order sections along one axis, as `scipy.signal.sosfiltfilt`; `lax.scan` under JAX. |
| `gaussian_kernel(sigma, *, truncate=4.0)` | The normalised Gaussian weights with SciPy's radius rule. |
| `box_kernel(size)` | The `size` equal weights 1/size. |
| `BOUNDARIES` | The boundary names: `"reflect"`, `"mirror"`, `"nearest"`, `"wrap"`, `"constant"`, as in `scipy.ndimage`. |

## Use it

```python
import numpy as np

from functax.filter import gaussian_filter, local_moments

# a (lat, lon) field with land: reflect at the edges in latitude, wrap in longitude
sst = np.full((18, 36), 15.0)
land = np.zeros(sst.shape, dtype=bool)
land[5:8, 10:14] = True
sst[land] = np.nan

smooth = gaussian_filter(sst, 2.0, mask=~land, boundary=("reflect", "wrap"))
assert np.allclose(smooth, 15.0)  # land is skipped and filled, never pulled to 0

mean, variance = local_moments(np.random.default_rng(0).normal(size=(32, 32)), 7)
assert mean.shape == (32, 32) and (variance >= 0.0).all()
```

## Rules

- Sizes and widths are in grid cells; convert a physical length to cells first.
- A mask (or a NaN in the field) turns a filter into a normalised convolution, y = k ⋆ (m ⊙ x) / (k ⋆ m), which also fills the invalid cells; below `min_weight` the output is NaN.
- `boundary` takes one name or one per filtered axis: `"wrap"` for longitude, never `"constant"` with 0 at a coast.
- The window stack holds N · w values (7 × 7 on a 4000² float32 image is about 3.1 GB): pass `chunk=` to build it a block of rows at a time.
- The band-pass takes wavenumbers in cycles per unit of `spacing`; the filter designs take cutoffs as fractions of the Nyquist rate 1/(2Δ).
- `sigma` and `size` are Python numbers (they fix the kernel length); the field may be traced.
