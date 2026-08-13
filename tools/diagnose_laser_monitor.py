from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diamondlev.fpga.backend import NativeFpgaBackend  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Measure every Red Pitaya slow analog input on port 2222."
    )
    parser.add_argument("--host", default="169.254.101.38")
    parser.add_argument("--port", type=int, default=2222)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--interval-ms", type=float, default=20.0)
    args = parser.parse_args()

    backend = NativeFpgaBackend(args.host, port=args.port, timeout_s=3.0)
    try:
        backend.connect()
        print(
            f"Server: {backend.server_version or 'legacy/unversioned'} | "
            f"capabilities: {sorted(backend.server_capabilities) or ['not advertised']}"
        )
        for channel in range(4):
            values: list[float] = []
            for index in range(max(1, args.samples)):
                values.append(float(backend.read_slow(channel)))
                if index + 1 < args.samples:
                    time.sleep(max(0.0, args.interval_ms) / 1000.0)
            measured = np.asarray(values, dtype=float)
            print(
                f"AIN{channel}: mean={float(np.mean(measured)):.9g} V "
                f"min={float(np.min(measured)):.9g} V "
                f"max={float(np.max(measured)):.9g} V "
                f"({measured.size} separate reads)"
            )
    finally:
        backend.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
