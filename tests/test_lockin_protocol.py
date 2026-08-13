from __future__ import annotations

import socket
import struct
import sys
import threading
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diamondlev.fpga.diamondlev_client import DiamondLevFpgaClient  # noqa: E402
from diamondlev.fpga.backend import NativeFpgaBackend, NativeFpgaError  # noqa: E402


class LockInProtocolTests(unittest.TestCase):
    def test_ain_statistics_result(self) -> None:
        client_socket, server_socket = socket.socketpair()
        client = DiamondLevFpgaClient("unused")
        client.sock = client_socket

        def serve() -> None:
            request = b""
            while not request.endswith(b"\n"):
                request += server_socket.recv(256)
            self.assertEqual(request, b"GET_AIN_STATS 0 64 312\n")
            server_socket.sendall(
                b"AIN_STATS 0 0.25 0.1 0.4 samples=64 interval_us=312\n"
            )
            server_socket.close()

        thread = threading.Thread(target=serve)
        thread.start()
        try:
            result = client.get_ain_stats(0)
        finally:
            client.close()
            thread.join(timeout=1.0)

        self.assertAlmostEqual(float(result["mean"]), 0.25)
        self.assertAlmostEqual(float(result["minimum"]), 0.1)
        self.assertAlmostEqual(float(result["maximum"]), 0.4)
        self.assertTrue(result["averaged"])

    def test_ain_statistics_falls_back_to_single_read(self) -> None:
        client_socket, server_socket = socket.socketpair()
        client = DiamondLevFpgaClient("unused")
        client.sock = client_socket

        def serve() -> None:
            first = b""
            while not first.endswith(b"\n"):
                first += server_socket.recv(256)
            server_socket.sendall(b"ERR UNKNOWN_COMMAND\n")
            second = b""
            while not second.endswith(b"\n"):
                second += server_socket.recv(256)
            self.assertEqual(second, b"GET_AIN 0\n")
            server_socket.sendall(b"AIN0 0.012 raw=42\n")
            server_socket.close()

        thread = threading.Thread(target=serve)
        thread.start()
        try:
            result = client.get_ain_stats(0)
        finally:
            client.close()
            thread.join(timeout=1.0)

        self.assertAlmostEqual(float(result["mean"]), 0.012)
        self.assertFalse(result["averaged"])

    def test_laser_dio_write_is_verified(self) -> None:
        backend = NativeFpgaBackend("unused")
        writes: list[tuple[str, bool]] = []

        class FakeClient:
            def set_dio(self, pin: str, state: bool) -> str:
                writes.append((pin, state))
                return "OK SET_DIO 1"

            def get_dio(self, pin: str) -> bool:
                self.pin = pin
                return True

        backend.client = FakeClient()  # type: ignore[assignment]
        backend.set_laser(True, "DIO1_P")

        self.assertEqual(writes, [("DIO1_P", True)])

    def test_laser_dio_readback_mismatch_fails(self) -> None:
        backend = NativeFpgaBackend("unused")

        class FakeClient:
            def set_dio(self, pin: str, state: bool) -> str:
                return "OK SET_DIO 1"

            def get_dio(self, pin: str) -> bool:
                return False

        backend.client = FakeClient()  # type: ignore[assignment]

        with self.assertRaisesRegex(NativeFpgaError, "did not latch high"):
            backend.set_laser(True, "DIO1_P")

    def test_stream_frame_metadata(self) -> None:
        client_socket, server_socket = socket.socketpair()
        client = DiamondLevFpgaClient("unused")
        client.sock = client_socket
        payload = struct.pack("<4f", 1.0, 2.0, -1.0, -2.0)
        response = struct.pack("<4sIIQ", b"DLS1", 2, 3, 101) + payload

        def serve() -> None:
            request = b""
            while not request.endswith(b"\n"):
                request += server_socket.recv(256)
            self.assertEqual(request, b"READ_STREAM_NEXT 2 3\n")
            server_socket.sendall(response)
            server_socket.close()

        thread = threading.Thread(target=serve)
        thread.start()
        try:
            frame = client.read_stream_frame(chunk_length=2, channels=3)
        finally:
            client.close()
            thread.join(timeout=1.0)

        self.assertEqual(frame.start_sample_index, 100)
        self.assertEqual(frame.end_sample_index, 101)
        self.assertEqual(frame.frame_length, 2)
        self.assertEqual(frame.ch1.tolist(), [1.0, 2.0])
        self.assertEqual(frame.ch2.tolist(), [-1.0, -2.0])

    def test_stream_metadata_falls_back_to_legacy_server(self) -> None:
        client_socket, server_socket = socket.socketpair()
        client = DiamondLevFpgaClient("unused")
        client.sock = client_socket
        payload = struct.pack("<2f", 1.0, -1.0)
        legacy_response = struct.pack("<4sII", b"DLV1", 1, 3) + payload

        def serve() -> None:
            first = b""
            while not first.endswith(b"\n"):
                first += server_socket.recv(256)
            self.assertEqual(first, b"READ_STREAM_NEXT 1 3\n")
            server_socket.sendall(b"ERR UNKNOWN_COMMAND\n")

            first = b""
            while not first.endswith(b"\n"):
                first += server_socket.recv(256)
            self.assertEqual(first, b"READ_STREAM_META 1 3\n")
            server_socket.sendall(b"ERR UNKNOWN_COMMAND\n")

            second = b""
            while not second.endswith(b"\n"):
                second += server_socket.recv(256)
            self.assertEqual(second, b"READ_STREAM 1 3\n")
            server_socket.sendall(legacy_response)
            server_socket.close()

        thread = threading.Thread(target=serve)
        thread.start()
        try:
            frame = client.read_stream_frame(chunk_length=1, channels=3)
        finally:
            client.close()
            thread.join(timeout=1.0)

        self.assertIsNone(frame.end_sample_index)
        self.assertEqual(frame.ch1.tolist(), [1.0])
        self.assertEqual(frame.ch2.tolist(), [-1.0])

    def test_safe_shutdown_uses_atomic_server_command(self) -> None:
        client_socket, server_socket = socket.socketpair()
        client = DiamondLevFpgaClient("unused")
        client.sock = client_socket

        def serve() -> None:
            request = b""
            while not request.endswith(b"\n"):
                request += server_socket.recv(256)
            self.assertEqual(request, b"SAFE_SHUTDOWN\n")
            server_socket.sendall(b"OK SAFE_SHUTDOWN\n")
            server_socket.close()

        thread = threading.Thread(target=serve)
        thread.start()
        try:
            self.assertEqual(client.safe_shutdown(), "OK SAFE_SHUTDOWN")
        finally:
            client.close()
            thread.join(timeout=1.0)

    def test_backend_safe_shutdown_falls_back_for_old_server(self) -> None:
        backend = NativeFpgaBackend("unused")
        calls: list[tuple[object, ...]] = []

        class FakeClient:
            def safe_shutdown(self) -> str:
                raise RuntimeError("ERR UNKNOWN_COMMAND")

            def stop_asg(self, output: str) -> str:
                calls.append(("asg", output))
                return "OK"

            def set_dio(self, pin: str, state: bool) -> str:
                calls.append(("dio", pin, state))
                return "OK"

            def stop_stream(self) -> str:
                calls.append(("stream",))
                return "OK"

        backend.client = FakeClient()  # type: ignore[assignment]
        backend.safe_shutdown()
        self.assertEqual(
            calls,
            [
                ("asg", "out1"),
                ("asg", "out2"),
                ("dio", "DIO1_P", False),
                ("stream",),
            ],
        )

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
