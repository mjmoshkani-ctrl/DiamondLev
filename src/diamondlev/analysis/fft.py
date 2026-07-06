from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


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


def _window_values(window: str, length: int) -> NDArray[np.float64]:
    name = window.strip().lower()
    if name == "rectangular":
        return np.ones(length, dtype=float)
    if name == "hamming":
        return np.hamming(length)
    if name == "blackman":
        return np.blackman(length)
    return np.hanning(length)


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
