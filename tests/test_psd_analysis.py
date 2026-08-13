from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diamondlev.analysis.fft import compute_psd, fit_psd_peak  # noqa: E402


class PsdAnalysisTests(unittest.TestCase):
    def test_psd_integrates_to_signal_variance(self) -> None:
        fs = 2048.0
        time_s = np.arange(0.0, 4.0, 1.0 / fs)
        signal = 2.0 * np.sin(2.0 * np.pi * 123.0 * time_s)

        frequency, psd = compute_psd(signal, fs, window="hann")

        self.assertAlmostEqual(float(np.trapezoid(psd, frequency)), 2.0, delta=0.02)
        self.assertAlmostEqual(float(frequency[np.argmax(psd)]), 123.0, delta=0.26)

    def test_welch_averaging_trades_resolution_for_segments(self) -> None:
        samples = np.zeros(10_000, dtype=float)
        f_single, _ = compute_psd(samples, 1000.0, average_count=1)
        f_average, _ = compute_psd(samples, 1000.0, average_count=4)

        self.assertLess(float(f_single[1] - f_single[0]), float(f_average[1] - f_average[0]))

    def test_lorentzian_peak_fit_reports_frequency_linewidth_and_q(self) -> None:
        frequency = np.linspace(45.0, 65.0, 2001)
        f0 = 55.3
        linewidth = 0.8
        background = 2e-9 + 2e-11 * (frequency - f0)
        psd = background + 3e-7 / (1.0 + 4.0 * ((frequency - f0) / linewidth) ** 2)

        result = fit_psd_peak(frequency, psd, 55.0)

        self.assertIsNotNone(result)
        assert result is not None
        self.assertAlmostEqual(float(result["f0_hz"]), f0, delta=0.02)
        self.assertAlmostEqual(float(result["linewidth_hz"]), linewidth, delta=0.03)
        self.assertAlmostEqual(float(result["q"]), f0 / linewidth, delta=1.0)
        self.assertGreater(float(result["r_squared"]), 0.999)


if __name__ == "__main__":
    unittest.main()
