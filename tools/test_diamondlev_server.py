from __future__ import annotations

import argparse
import socket
import struct
import sys
import time


DEFAULT_HOST = "169.254.101.38"
DEFAULT_PORT = 2222
TIMEOUT_S = 2.0
HEADER = struct.Struct("<4sII")
STREAM_HEADER = struct.Struct("<4sIIQ")


def query(host: str, port: int, command: str) -> str:
    with socket.create_connection((host, port), timeout=TIMEOUT_S) as sock:
        sock.settimeout(TIMEOUT_S)
        sock.sendall((command.rstrip() + "\n").encode("ascii"))
        data = b""
        while not data.endswith(b"\n"):
            chunk = sock.recv(128)
            if not chunk:
                break
            data += chunk
        return data.decode(errors="replace").strip()


def recv_exact(sock: socket.socket, length: int) -> bytes:
    data = b""
    while len(data) < length:
        chunk = sock.recv(length - len(data))
        if not chunk:
            raise RuntimeError("connection closed")
        data += chunk
    return data


def query_socket(sock: socket.socket, command: str) -> str:
    sock.sendall((command.rstrip() + "\n").encode("ascii"))
    data = b""
    while not data.endswith(b"\n"):
        data += recv_exact(sock, 1)
    return data.decode(errors="replace").strip()


def test_stream(host: str, port: int, chunk_length: int = 2048) -> None:
    with socket.create_connection((host, port), timeout=TIMEOUT_S) as sock:
        sock.settimeout(TIMEOUT_S)
        print(query_socket(sock, f"START_STREAM 8192 3 {chunk_length}"))
        previous_end: int | None = None
        for frame_number in range(5):
            time.sleep(0.08)
            sock.sendall(f"READ_STREAM_NEXT {chunk_length} 3\n".encode("ascii"))
            header = recv_exact(sock, STREAM_HEADER.size)
            magic, length, channels, end_sample_index = STREAM_HEADER.unpack(header)
            if magic != b"DLS1":
                raise RuntimeError(f"expected DLS1 frame, got {magic!r}")
            channel_count = int(bool(channels & 0x1)) + int(bool(channels & 0x2))
            payload = recv_exact(sock, int(length) * channel_count * 4)
            delta = None if previous_end is None else end_sample_index - previous_end
            if delta is not None and delta != length:
                raise RuntimeError(
                    f"non-contiguous NEXT frame: index delta={delta}, length={length}"
                )
            previous_end = end_sample_index
            print(
                f"READ_STREAM_NEXT {frame_number + 1}: length={length} "
                f"end={end_sample_index} bytes={len(payload)}"
            )
        print(query_socket(sock, "STOP_STREAM"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Test the DiamondLev Red Pitaya server.")
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Red Pitaya host, default {DEFAULT_HOST}")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Server port, default {DEFAULT_PORT}")
    parser.add_argument("--stream", action="store_true", help="Also test START_STREAM/READ_STREAM/STOP_STREAM")
    parser.add_argument(
        "--safe-shutdown",
        action="store_true",
        help="Stop both analog outputs, acquisition and DIO1_P laser enable",
    )
    args = parser.parse_args()

    try:
        pong = query(args.host, args.port, "PING")
        if pong != "PONG":
            print(f"PING FAIL: expected PONG, got {pong!r}")
            return 1
        print("PING OK: PONG")

        ident = query(args.host, args.port, "IDN")
        if not ident.startswith("DIAMONDLEV_SERVER"):
            print(f"IDN FAIL: expected DiamondLev server, got {ident!r}")
            return 1
        print(f"IDN OK: {ident}")
        version = query(args.host, args.port, "VERSION")
        if version != "DIAMONDLEV_SERVER_VERSION 0.4.1":
            print(f"VERSION FAIL: expected server 0.4.1, got {version!r}")
            return 1
        print("VERSION OK: 0.4.1")
        capabilities = query(args.host, args.port, "CAPABILITIES")
        required = {
            "READ_STREAM_META",
            "READ_STREAM_NEXT",
            "READ_LOCKIN",
            "GET_AIN_STATS",
            "SAFE_SHUTDOWN",
        }
        advertised = set(capabilities.split()[1:])
        missing = required - advertised
        if missing:
            print(f"CAPABILITIES FAIL: missing {sorted(missing)}")
            return 1
        print(f"CAPABILITIES OK: {sorted(advertised)}")
        if args.stream:
            test_stream(args.host, args.port)
        if args.safe_shutdown:
            response = query(args.host, args.port, "SAFE_SHUTDOWN")
            if response != "OK SAFE_SHUTDOWN":
                raise RuntimeError(f"safe shutdown failed: {response}")
            print("SAFE_SHUTDOWN OK: OUT1/OUT2 off, stream stopped, DIO1_P low")
        return 0
    except OSError as exc:
        print(f"Connection failed: {args.host}:{args.port} ({exc})")
        print("Start ./diamondlev_server 2222 on the Red Pitaya and try again.")
        return 2


if __name__ == "__main__":
    sys.exit(main())
