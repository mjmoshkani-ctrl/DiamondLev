from __future__ import annotations

import math


ADC_CLOCK_HZ = 125_000_000.0
NATIVE_STREAM_BUFFER_LENGTH = 16_384
STREAM_OVERLAP_FACTOR = 4.0


def recommended_stream_chunk_length(
    decimation: int,
    update_ms: int,
    *,
    minimum: int = 512,
    maximum: int = NATIVE_STREAM_BUFFER_LENGTH,
    overlap_factor: float = STREAM_OVERLAP_FACTOR,
) -> int:
    """Return a power-of-two frame with scheduling-jitter protection.

    The native server exposes the newest part of its 16k circular FPGA ring.
    Requesting several update periods lets the PC recover every new sample
    after a short GUI, network, or Windows scheduling delay. The acquisition
    worker removes the overlap before forwarding a frame to the GUI.
    """
    safe_decimation = max(1, int(decimation))
    safe_update_ms = max(1, int(update_ms))
    sample_rate_hz = ADC_CLOCK_HZ / safe_decimation
    required = math.ceil(
        sample_rate_hz * safe_update_ms / 1000.0 * max(1.0, overlap_factor)
    )
    target = max(int(minimum), min(int(maximum), required))
    power_of_two = 1 << max(0, (target - 1).bit_length())
    return max(int(minimum), min(int(maximum), power_of_two))


def stream_frame_duration_s(chunk_length: int, decimation: int) -> float:
    """Return the time represented by a native stream frame."""
    return max(1, int(chunk_length)) * max(1, int(decimation)) / ADC_CLOCK_HZ


def stream_settings_are_contiguous(decimation: int, update_ms: int) -> bool:
    """Return whether the native ring can cover the time between GUI reads."""
    chunk_length = recommended_stream_chunk_length(decimation, update_ms)
    return stream_frame_duration_s(chunk_length, decimation) >= (
        max(1, int(update_ms)) / 1000.0
    )


def new_stream_sample_count(
    frame_length: int,
    end_sample_index: int | None,
    previous_end_sample_index: int | None,
) -> tuple[int, int]:
    """Return (new samples to keep, unrecoverable samples lost).

    Overlapping ring snapshots contain old samples at the beginning and new
    samples at the end. A negative counter delta denotes a restarted stream
    epoch, for which the current frame is a clean first frame.
    """
    length = max(0, int(frame_length))
    if length == 0 or end_sample_index is None:
        return length, 0
    if previous_end_sample_index is None:
        return length, 0

    delta = int(end_sample_index) - int(previous_end_sample_index)
    if delta < 0:
        return length, 0
    if delta == 0:
        return 0, 0
    if delta <= length:
        return delta, 0
    return length, delta - length
