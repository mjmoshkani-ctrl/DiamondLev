from __future__ import annotations

import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diamondlev.fpga.streaming import (  # noqa: E402
    new_stream_sample_count,
    recommended_stream_chunk_length,
    stream_frame_duration_s,
    stream_settings_are_contiguous,
)


class AcquisitionSettingsTests(unittest.TestCase):
    def test_default_presets_keep_overlapping_stream_frames(self) -> None:
        for decimation, update_ms in (
            (1024, 50),
            (8192, 200),
            (65536, 500),
        ):
            length = recommended_stream_chunk_length(decimation, update_ms)
            produced = 125_000_000.0 / decimation * update_ms / 1000.0
            self.assertGreaterEqual(length, produced)
            self.assertGreaterEqual(
                stream_frame_duration_s(length, decimation),
                update_ms / 1000.0,
            )
            self.assertLessEqual(length, 16_384)
            self.assertTrue(
                stream_settings_are_contiguous(decimation, update_ms)
            )

    def test_unachievable_fast_setting_is_bounded_by_fpga_ring(self) -> None:
        self.assertEqual(
            recommended_stream_chunk_length(64, 50),
            16_384,
        )
        self.assertFalse(stream_settings_are_contiguous(64, 50))

    def test_overlapping_stream_frame_keeps_only_new_tail(self) -> None:
        self.assertEqual(new_stream_sample_count(4096, 10000, 9200), (800, 0))

    def test_stream_overrun_reports_unrecoverable_samples(self) -> None:
        self.assertEqual(new_stream_sample_count(4096, 15000, 9000), (4096, 1904))

    def test_stream_restart_accepts_current_frame_as_new_epoch(self) -> None:
        self.assertEqual(new_stream_sample_count(4096, 500, 10000), (4096, 0))


if __name__ == "__main__":
    unittest.main()
