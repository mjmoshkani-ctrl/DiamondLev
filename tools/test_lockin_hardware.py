from __future__ import annotations

import argparse
import socket
import struct
import time


def recv_exact(sock: socket.socket, length: int) -> bytes:
    data = bytearray()
    while len(data) < length:
        chunk = sock.recv(length - len(data))
        if not chunk:
            raise RuntimeError("connection closed")
        data.extend(chunk)
    return bytes(data)


def recv_line(sock: socket.socket) -> str:
    data = bytearray()
    while not data.endswith(b"\n"):
        data.extend(recv_exact(sock, 1))
    return data.decode(errors="replace").strip()


def recv_lockin(sock: socket.socket) -> tuple[bytes, tuple[float, ...], int, int]:
    magic = recv_exact(sock, 4)
    if magic == b"DLI2":
        rest = recv_exact(sock, struct.calcsize("<dddddddQI"))
        values = struct.unpack("<dddddddQI", rest)
        return magic, values[:7], int(values[7]), int(values[8])
    if magic == b"DLI1":
        rest = recv_exact(sock, struct.calcsize("<dddddd"))
        values = struct.unpack("<dddddd", rest)
        return magic, (*values, 1000.0), 0, 0
    raise RuntimeError(f"expected DLI1/DLI2, got {magic!r}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="169.254.101.38")
    parser.add_argument("--port", type=int, default=2223)
    parser.add_argument("--bind", default="169.254.107.17")
    args = parser.parse_args()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(5.0)
        if args.bind:
            sock.bind((args.bind, 0))
        sock.connect((args.host, args.port))

        sock.sendall(b"START_STREAM 8192 3 2048\n")
        print(recv_line(sock))
        # Fill the 16k FPGA ring once so the lock-in never mixes stale samples
        # left from a previous acquisition epoch.
        time.sleep(1.15)

        sock.sendall(b"READ_LOCKIN 1 1000 100 0 1\n")
        magic, values, sample_index, timing_flags = recv_lockin(sock)
        x, y, magnitude, phase_deg, fs, duration_s, reference_hz = values
        print(
            f"LOCKIN {magic.decode()} X={x:.6g} V Y={y:.6g} V R={magnitude:.6g} V "
            f"phase={phase_deg:.3f} deg fs={fs:.3f} Hz duration={duration_s:.6g} s "
            f"reference={reference_hz:.9g} Hz sample={sample_index} flags=0x{timing_flags:x}"
        )

        sock.sendall(b"READ_LOCKIN 1 1000 100 0 1 internal 10\n")
        magic, values, sample_index, timing_flags = recv_lockin(sock)
        if magic != b"DLI2" or not (timing_flags & 0x1):
            raise RuntimeError("extended lock-in request did not enable FPGA timing metadata")
        print(
            f"LOCKIN {magic.decode()} reference={values[6]:.9g} Hz "
            f"sample={sample_index} flags=0x{timing_flags:x}"
        )

        sock.sendall(b"READ_FFT 16384 3 hann\n")
        header = recv_exact(sock, 16)
        magic, bins, channels, df_hz = struct.unpack("<4sIIf", header)
        if magic != b"DLF1":
            raise RuntimeError(f"expected DLF1, got {magic!r}")
        channel_count = int(bool(channels & 1)) + int(bool(channels & 2))
        recv_exact(sock, bins * channel_count * 4)
        print(f"FFT bins={bins} channels={channels} df={df_hz:.6g} Hz")

        sock.sendall(b"STOP_STREAM\n")
        print(recv_line(sock))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
