# Filters

Discrete filters on grids, on NumPy or JAX. NumPy in gives NumPy out without importing JAX; JAX in gives JAX out, traceable under `jit`, `vmap` and `grad`. Sizes and widths are in grid cells: converting a physical length to cells is the caller's job.

## The shared contract

Every filter takes the same edge and gap arguments: `axes` (the filtered axes, every axis by default), `boundary` (one name, or one per filtered axis), `cval` (the fill value of `"constant"`), `mask` (true where the field is valid) and `min_weight`.

The boundary names and meanings are SciPy's (`scipy.ndimage`), so SciPy is a direct oracle. The extension of `a b c d` to the left:

| `boundary` | Extension | `numpy.pad` mode |
|---|---|---|
| `"reflect"` | `d c b a | a b c d` | `"symmetric"` |
| `"mirror"` | `d c b | a b c d` | `"reflect"` |
| `"nearest"` | `a a a a | a b c d` | `"edge"` |
| `"wrap"` | `a b c d | a b c d` | `"wrap"` |
| `"constant"` | `k k k k | a b c d` | `"constant"` with `cval` = k |

A mask makes a linear filter a normalised convolution (Knutsson and Westin, 1993). With $\vect{m}$ the validity as 0 or 1 (a NaN in the field is invalid too) and $\vect{k}$ the filter weights,

$$
\vect{y} = \frac{\vect{k} \star (\vect{m} \odot \vect{x})}{\vect{k} \star \vect{m}},
$$

with the invalid values of $\vect{x}$ set to 0 before the product. Where the denominator is below `min_weight` the output is NaN, and the output at an invalid cell is the weighted mean of its valid neighbours, a gap fill. Without a mask, only the cells whose window holds a NaN take this rule, so a kernel whose weights do not sum to 1 (a difference) stays exact elsewhere.

## Separable smoothing

`correlate1d` sums $y(p) = \sum_{j=-r}^{r} w_j x(p + j)$ along one axis. `gaussian_filter` and `box_filter` apply one such pass per filtered axis, which is exact for a separable kernel; the Gaussian weights follow SciPy's radius rule $r = \lfloor \text{truncate} \cdot \sigma + 0.5 \rfloor$, so they agree with `scipy.ndimage.gaussian_filter` tap for tap. Each pass pads by the radius and sums the shifted slices, $O(N r)$ per axis with no FFT. `local_moments` returns the windowed mean $\mu$ and variance $\sigma^2 = \max(\overline{x^2} - \mu^2, 0)$ over a box, the local statistics of Lee despeckling and local standardisation.

## Wide kernels through the FFT

`fft_filter` computes the same correlation with a full kernel, one axis per filtered axis, as a product in Fourier space: $\vect{y} = \text{crop}(\mathcal{F}^{-1}[\mathcal{F}[\text{pad}(\vect{x})] \cdot \overline{\mathcal{F}[\vect{k}]}])$. Each padded axis is transformed at a fast length $M \ge N + 2r$, so the circular product never wraps, and a `"wrap"` axis is transformed at its own length. Prefer the separable filters for a narrow kernel; `fft_filter` costs $O(N \log N)$ whatever the kernel size, which pays off for a kernel tens of cells wide or one that is not separable (a disc, an annulus).

## Sliding-window statistics

`sliding_windows` stacks every window centred on every cell along a new last axis, built from the $w$ shifted slices of the padded field, and `window_map` reduces that stack with any function of the last axis. `median_filter` and `percentile_filter` are the two common reductions, with NumPy's linear interpolation between order statistics; masked cells and NaN are skipped, and a window with no valid value gives NaN. The stack holds $N w$ values: a $7 \times 7$ window on a $4000 \times 4000$ float32 image is about 3.1 GB, so pass `chunk=` to build it a block of the first filtered axis at a time (a loop in NumPy, `lax.map` in JAX).

## Edge-preserving

`bilateral_filter` weights each neighbour by its distance and by its difference in value, so smoothing stops at edges (Tomasi and Manduchi, 1998). With $g$ the guide ($x$ itself, or other bands on the same grid for the joint filter), $G_s$ the normalised spatial Gaussian of width $\sigma_s$ and $m$ the validity,

$$
y(p) = \frac{\sum_{q} G_s(q) G_r(p, q) m(p+q) x(p+q)}{\sum_{q} G_s(q) G_r(p, q) m(p+q)},
$$

with the range weight

$$
G_r(p, q) = \exp\left(-\frac{\lVert g(p+q) - g(p) \rVert^2}{2\sigma_r^2}\right).
$$

As $\sigma_r \to \infty$ it is `gaussian_filter` with the same $\sigma_s$, `truncate` and boundary. It runs on the window stacks of the field, the guide and the mask, at $N w$ values each.

## Band-pass in Fourier space

`band_pass` keeps the Fourier modes whose radial wavenumber lies in a band, $\vect{y} = \mathcal{F}^{-1}[\mathbb{1}(k_{\text{lo}} \le |\vect{k}| < k_{\text{hi}}) \cdot \mathcal{F}[\vect{x}]]$, over the chosen axes together, with $|\vect{k}|$ in cycles per unit of each axis's `spacing`. The field is taken to repeat along those axes. A band from 0 to `inf` returns the input, and the bands of a partition of $[0, \infty)$ add up to it. Gaps (a false `mask` or a NaN) are filled with the mean of the valid cells of each slice before the transform and are NaN after it: the normalised convolution of the other filters does not apply, because a band-pass kernel takes both signs and its weights sum to 0 once $k_{\text{lo}} > 0$.

## FIR and Butterworth design

`fir_taps` designs the odd-length taps of a windowed-sinc filter on the host, $h_n \propto f \mathrm{sinc}(f n) w(n)$ with $f$ the cutoff as a fraction of the Nyquist rate and a Lanczos or Kaiser window, for a low-pass, a high-pass ($\delta - h$), a band-pass or a band-stop; these are the taps of xrops `fir_filter`. `butterworth_sos` returns the second-order sections of `scipy.signal.butter`, so it needs the `functax[scipy]` extra. `fir_filtfilt` and `sos_filtfilt` apply them forward and then backward along one axis, so the phase cancels and $|Y| = |H|^2 |X|$, with the odd extension and steady-state start of `scipy.signal.filtfilt` and `sosfiltfilt`, which they match. They run on NumPy or JAX: the recursion of a section is a Python loop on NumPy and `lax.scan` under JAX.

::: functax.filter
