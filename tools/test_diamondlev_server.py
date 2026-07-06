from __future__ import annotations

import argparse
import socket
import struct
import sys


DEFAULT_HOST = "169.254.73.4"
DEFAULT_PORT = 2222
TIMEOUT_S = 2.0
HEADER = struct.Struct("<4sII")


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


def test_stream(host: str, port: int, chunk_length: int = 2048) -> None:
    print(query(host, port, f"START_STREAM 64 3 {chunk_length}"))
    with socket.create_connection((host, port), timeout=TIMEOUT_S) as sock:
        sock.settimeout(TIMEOUT_S)
        sock.sendall(f"READ_STREAM {chunk_length} 3\n".encode("ascii"))
        header = recv_exact(sock, HEADER.size)
        magic, length, channels = HEADER.unpack(header)
        if magic != b"DLV1":
            raise RuntimeError(f"expected DLV1 frame, got {magic!r}")
        channel_count = int(bool(channels & 0x1)) + int(bool(channels & 0x2))
        payload = recv_exact(sock, int(length) * channel_count * 4)
        print(f"READ_STREAM OK: length={length} channels={channels} bytes={len(payload)}")
    print(query(host, port, "STOP_STREAM"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Test the DiamondLev Red Pitaya server.")
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Red Pitaya host, default {DEFAULT_HOST}")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Server port, default {DEFAULT_PORT}")
    parser.add_argument("--stream", action="store_true", help="Also test START_STREAM/READ_STREAM/STOP_STREAM")
    args = parser.parse_args()

    try:
        pong = query(args.host, args.port, "PING")
        if pong != "PONG":
            print(f"PING FAIL: expected PONG, got {pong!r}")
            return 1
        print("PING OK: PONG")

        ident = query(args.host, args.port, "IDN")
        if ident != "DIAMONDLEV_SERVER":
            print(f"IDN FAIL: expected DIAMONDLEV_SERVER, got {ident!r}")
            return 1
        print("IDN OK: DIAMONDLEV_SERVER")
        if args.stream:
            test_stream(args.host, args.port)
        return 0
    except OSError as exc:
        print(f"Connection failed: {args.host}:{args.port} ({exc})")
        print("Start ./diamondlev_server 2222 on the Red Pitaya and try again.")
        return 2


if __name__ == "__main__":
    sys.exit(main())
