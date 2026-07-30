from __future__ import annotations

import socket
import struct
import sys
import threading
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diamondlev.fpga.diamondlev_client import DiamondLevFpgaClient  # noqa: E402


class LockInProtocolTests(unittest.TestCase):
    def test_binary_lockin_result(self) -> None:
        client_socket, server_socket = socket.socketpair()
        client = DiamondLevFpgaClient("unused")
        client.sock = client_socket
        response = struct.pack(
            "<4sdddddd",
            b"DLI1",
            0.10,
            -0.20,
            0.22360679775,
            -63.4349488,
            15_258.7890625,
            0.10,
        )

        def serve() -> None:
            request = b""
            while not request.endswith(b"\n"):
                request += server_socket.recv(256)
            self.assertTrue(request.startswith(b"READ_LOCKIN 2 1000 100 15 2"))
            server_socket.sendall(response)
            server_socket.close()

        thread = threading.Thread(target=serve)
        thread.start()
        try:
            result = client.read_lockin(
                input_channel=2,
                frequency_hz=1000.0,
                bandwidth_hz=100.0,
                phase_deg=15.0,
                gain=2.0,
            )
        finally:
            client.close()
            thread.join(timeout=1.0)

        self.assertAlmostEqual(result["x"], 0.10)
        self.assertAlmostEqual(result["y"], -0.20)
        self.assertAlmostEqual(result["r"], 0.22360679775)
        self.assertAlmostEqual(result["phase_deg"], -63.4349488)
        self.assertFalse(result["fpga_sample_timed"])
        self.assertFalse(result["asg_coherent"])

    def test_fpga_timed_lockin_result(self) -> None:
        client_socket, server_socket = socket.socketpair()
        client = DiamondLevFpgaClient("unused")
        client.sock = client_socket
        response = struct.pack(
            "<4sdddddddQI",
            b"DLI2",
            0.30,
            0.40,
            0.50,
            53.1301024,
            15_258.7890625,
            0.10,
            99.999997,
            123_456_789,
            0x3,
        )

        def serve() -> None:
            request = b""
            while not request.endswith(b"\n"):
                request += server_socket.recv(256)
            self.assertIn(b"out1", request)
            server_socket.sendall(response)
            server_socket.close()

        thread = threading.Thread(target=serve)
        thread.start()
        try:
            result = client.read_lockin(reference_source="out1")
        finally:
            client.close()
            thread.join(timeout=1.0)

        self.assertEqual(result["end_sample_index"], 123_456_789)
        self.assertAlmostEqual(result["reference_frequency_hz"], 99.999997)
        self.assertTrue(result["fpga_sample_timed"])
        self.assertTrue(result["asg_coherent"])


if __name__ == "__main__":
    unittest.main()
