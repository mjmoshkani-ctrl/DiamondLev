from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diamondlev.fpga.backend import NativeFpgaBackend  # noqa: E402
from diamondlev.fpga.diamondlev_client import StreamFrame  # noqa: E402


class _FakeStreamClient:
    def __init__(self, frame: StreamFrame) -> None:
        self.frame = frame

    def start_stream(
        self, decimation: int, channels: int, chunk_length: int
    ) -> str:
        return "OK START_STREAM"

    def read_stream_frame(
        self, chunk_length: int, channels: int
    ) -> StreamFrame:
        return self.frame


class NativeBackendStreamTests(unittest.TestCase):
    def test_first_frame_excludes_samples_before_stream_epoch(self) -> None:
        values = np.arange(8, dtype=float)
        backend = NativeFpgaBackend("unused")
        backend.stream_chunk_length = 8
        backend.client = _FakeStreamClient(
            StreamFrame(values, -values, end_sample_index=2)
        )

        ch1, ch2 = backend.read_fast(decimation=8192)

        self.assertEqual(ch1.tolist(), [5.0, 6.0, 7.0])
        self.assertEqual(ch2.tolist(), [-5.0, -6.0, -7.0])
        self.assertEqual(backend.last_stream_start_sample_index, 0)
        self.assertEqual(backend.last_stream_end_sample_index, 2)
        self.assertEqual(backend.last_stream_frame_length, 3)


if __name__ == "__main__":
    unittest.main()
