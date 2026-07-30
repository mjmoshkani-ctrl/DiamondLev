from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diamondlev.fpga.diamondlev_client import DiamondLevFpgaClient  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="169.254.101.38")
    parser.add_argument("--port", type=int, default=2224)
    parser.add_argument("--bind", default="169.254.107.17")
    parser.add_argument("--input", type=int, choices=(1, 2), default=2)
    parser.add_argument("--frequency", type=float, default=60.0)
    parser.add_argument("--duration", type=float, default=15.0)
    parser.add_argument("--reference", choices=("internal", "out1", "out2"), default="internal")
    args = parser.parse_args()

    if args.bind:
        os.environ["DIAMONDLEV_BIND_HOST"] = args.bind
    client = DiamondLevFpgaClient(args.host, args.port, timeout_s=4.0)
    client.connect()
    times: list[float] = []
    magnitudes: list[float] = []
    phases: list[float] = []
    try:
        client.start_stream(8192, channels=3, chunk_length=2048)
        time.sleep(1.15)
        started = time.monotonic()
        while time.monotonic() - started < args.duration:
            result = client.read_lockin(
                input_channel=args.input,
                frequency_hz=args.frequency,
                bandwidth_hz=10.0,
                reference_source=args.reference,
            )
            times.append(time.monotonic() - started)
            magnitudes.append(float(result["r"]))
            phases.append(float(result["phase_deg"]))
            time.sleep(0.15)
    finally:
        client.stop_stream()
        client.close()

    phase_array = np.rad2deg(np.unwrap(np.deg2rad(np.asarray(phases))))
    time_array = np.asarray(times)
    slope = float(np.polyfit(time_array - time_array[0], phase_array, 1)[0])
    print(
        f"samples={len(times)} median_R={np.median(magnitudes):.9g} V "
        f"phase_start={phase_array[0]:.6f} deg phase_end={phase_array[-1]:.6f} deg "
        f"slope={slope:.9g} deg/s frequency_offset={slope / 360.0:.9g} Hz"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
