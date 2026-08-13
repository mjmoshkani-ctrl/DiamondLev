from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import curve_fit
from scipy.signal import welch


def compute_fft(
    y: ArrayLike, fs: float, window: str = "hann"
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return single-sided FFT frequencies and amplitudes for a waveform."""
    samples = np.asarray(y, dtype=float)
    if samples.size == 0:
        return np.array([], dtype=float), np.array([], dtype=float)
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("fs must be a positive finite sample rate")

    centered = samples - np.mean(samples)
    window_values = _window_values(window, samples.size)
    frequencies = np.fft.rfftfreq(samples.size, d=1.0 / fs)
    amplitudes = np.abs(np.fft.rfft(centered * window_values)) / samples.size
    return frequencies, amplitudes


def compute_psd(
    y: ArrayLike,
    fs: float,
    window: str = "hann",
    *,
    average_count: int = 1,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return a one-sided, density-normalized Welch PSD in V^2/Hz.

    With ``average_count=1`` the full record is used as one periodogram,
    preserving its maximum frequency resolution. Larger values use
    approximately that many 50%-overlapped Welch segments, trading resolution
    for a smoother, lower-variance estimate.
    """
    samples = np.asarray(y, dtype=float)
    if samples.size < 2:
        return np.array([], dtype=float), np.array([], dtype=float)
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("fs must be a positive finite sample rate")

    finite = np.isfinite(samples)
    if not np.all(finite):
        replacement = float(np.nanmedian(samples[finite])) if np.any(finite) else 0.0
        samples = np.where(finite, samples, replacement)

    segments = max(1, int(average_count))
    nperseg = (
        samples.size
        if segments == 1
        else max(8, int(np.floor(2.0 * samples.size / (segments + 1))))
    )
    nperseg = min(samples.size, nperseg)
    noverlap = 0 if segments == 1 else nperseg // 2
    frequencies, density = welch(
        samples,
        fs=fs,
        window=_scipy_window_name(window),
        nperseg=nperseg,
        noverlap=noverlap,
        detrend="constant",
        return_onesided=True,
        scaling="density",
        average="mean",
    )
    return frequencies.astype(float, copy=False), density.astype(float, copy=False)


def fit_psd_peak(
    f: ArrayLike,
    psd: ArrayLike,
    near_frequency_hz: float,
    *,
    search_radius_hz: float | None = None,
) -> dict[str, object] | None:
    """Locate and fit a Lorentzian PSD peak near a clicked frequency.

    The fitted model includes a linear local background. ``linewidth_hz`` is
    the Lorentzian full width at half maximum and ``q`` is f0/linewidth.
    """
    frequency = np.asarray(f, dtype=float)
    density = np.asarray(psd, dtype=float)
    valid = (
        np.isfinite(frequency)
        & np.isfinite(density)
        & (density >= 0.0)
    )
    frequency = frequency[valid]
    density = density[valid]
    if frequency.size < 12 or frequency.shape != density.shape:
        return None

    order = np.argsort(frequency)
    frequency = frequency[order]
    density = density[order]
    spacing = float(np.median(np.diff(frequency)))
    if not np.isfinite(spacing) or spacing <= 0:
        return None

    clicked = float(near_frequency_hz)
    radius = (
        max(8.0 * spacing, min(5.0, max(0.5, 0.025 * abs(clicked))))
        if search_radius_hz is None
        else max(4.0 * spacing, float(search_radius_hz))
    )
    search = np.abs(frequency - clicked) <= radius
    if np.count_nonzero(search) < 5:
        return None
    search_indices = np.flatnonzero(search)
    peak_index = int(search_indices[np.argmax(density[search])])
    peak_frequency = float(frequency[peak_index])

    fit_mask = np.abs(frequency - peak_frequency) <= radius
    fit_frequency = frequency[fit_mask]
    fit_density = density[fit_mask]
    if fit_frequency.size < 9:
        return None

    density_scale = max(float(np.max(fit_density)), np.finfo(float).tiny)
    normalized_density = fit_density / density_scale

    edge_count = max(2, fit_density.size // 8)
    background_guess_physical = max(
        0.0,
        float(np.median(np.concatenate((fit_density[:edge_count], fit_density[-edge_count:])))),
    )
    height_guess_physical = max(
        float(density[peak_index]) - background_guess_physical,
        np.finfo(float).tiny,
    )
    background_guess = background_guess_physical / density_scale
    height_guess = height_guess_physical / density_scale
    half_level = background_guess_physical + 0.5 * height_guess_physical
    left = np.flatnonzero(fit_density[: np.argmax(fit_density)] <= half_level)
    right_offset = int(np.argmax(fit_density))
    right = np.flatnonzero(fit_density[right_offset:] <= half_level)
    if left.size and right.size:
        gamma_guess = float(
            fit_frequency[right_offset + right[0]] - fit_frequency[left[-1]]
        )
    else:
        gamma_guess = max(2.0 * spacing, radius / 5.0)
    gamma_guess = max(spacing, min(2.0 * radius, gamma_guess))

    def model(
        values: NDArray[np.float64],
        background: float,
        slope: float,
        height: float,
        f0: float,
        linewidth: float,
    ) -> NDArray[np.float64]:
        return (
            background
            + slope * (values - peak_frequency)
            + height / (1.0 + 4.0 * ((values - f0) / linewidth) ** 2)
        )

    try:
        parameters, covariance = curve_fit(
            model,
            fit_frequency,
            normalized_density,
            p0=(background_guess, 0.0, height_guess, peak_frequency, gamma_guess),
            bounds=(
                (0.0, -np.inf, 0.0, peak_frequency - radius, spacing / 10.0),
                (np.inf, np.inf, np.inf, peak_frequency + radius, 2.0 * radius),
            ),
            maxfev=20_000,
        )
    except (RuntimeError, ValueError, FloatingPointError):
        return None

    background_norm, slope_norm, height_norm, f0, linewidth = (
        float(value) for value in parameters
    )
    background = background_norm * density_scale
    slope = slope_norm * density_scale
    height = height_norm * density_scale
    fitted = model(fit_frequency, *parameters) * density_scale
    residual = fit_density - fitted
    total = fit_density - float(np.mean(fit_density))
    denominator = float(np.sum(total * total))
    r_squared = 1.0 - float(np.sum(residual * residual)) / denominator if denominator > 0 else np.nan
    standard_errors = np.sqrt(np.maximum(0.0, np.diag(covariance)))
    integrated_power = max(0.0, 0.5 * np.pi * height * linewidth)

    return {
        "f0_hz": f0,
        "linewidth_hz": linewidth,
        "q": f0 / linewidth if linewidth > 0 else np.nan,
        "peak_psd_v2_per_hz": background + height,
        "background_psd_v2_per_hz": background,
        "integrated_power_v2": integrated_power,
        "rms_v": float(np.sqrt(integrated_power)),
        "r_squared": r_squared,
        "frequency_resolution_hz": spacing,
        "resolution_limited": bool(linewidth < 2.0 * spacing),
        "f0_stderr_hz": float(standard_errors[3]),
        "linewidth_stderr_hz": float(standard_errors[4]),
        "fit_frequency_hz": fit_frequency,
        "fit_psd_v2_per_hz": fitted,
        "background_slope": slope,
    }


def _window_values(window: str, length: int) -> NDArray[np.float64]:
    name = window.strip().lower()
    if name == "rectangular":
        return np.ones(length, dtype=float)
    if name == "hamming":
        return np.hamming(length)
    if name == "blackman":
        return np.blackman(length)
    return np.hanning(length)


def _scipy_window_name(window: str) -> str:
    name = window.strip().lower()
    return "boxcar" if name == "rectangular" else name if name in {
        "hann", "hamming", "blackman"
    } else "hann"


def find_peak(
    f: ArrayLike,
    amp: ArrayLike,
    fmin: float,
    fmax: float,
) -> tuple[float, float] | None:
    """Find the highest-amplitude peak in the requested frequency span."""
    frequencies = np.asarray(f, dtype=float)
    amplitudes = np.asarray(amp, dtype=float)
    if frequencies.size == 0 or amplitudes.size == 0:
        return None
    if frequencies.shape != amplitudes.shape:
        raise ValueError("frequency and amplitude arrays must have the same shape")

    mask = (frequencies >= fmin) & (frequencies <= fmax)
    if not np.any(mask):
        return None

    masked_amp = amplitudes[mask]
    masked_freq = frequencies[mask]
    idx = int(np.argmax(masked_amp))
    return float(masked_freq[idx]), float(masked_amp[idx])
