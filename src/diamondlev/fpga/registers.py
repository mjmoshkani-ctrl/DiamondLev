from __future__ import annotations

ADC_CLOCK_HZ = 125_000_000.0
# The isolated development server currently runs on 2223. The protected
# production project and its service continue to use 2222.
DEFAULT_MONITOR_PORT = 2223
SCOPE_DATA_LENGTH = 2**14

SCOPE_BASE = 0x4010_0000
SCOPE_CONTROL = 0x0000
SCOPE_TRIGGER_SOURCE = 0x0004
SCOPE_TRIGGER_DELAY = 0x0010
SCOPE_DECIMATION = 0x0014
SCOPE_WRITE_POINTER_CURRENT = 0x0018
SCOPE_WRITE_POINTER_TRIGGER = 0x001C
SCOPE_AVERAGE = 0x0028
SCOPE_CH1_BUFFER = 0x10000
SCOPE_CH2_BUFFER = 0x20000

TRIGGER_SOURCES = {
    "off": 0,
    "immediately": 1,
    "ch1_positive_edge": 2,
    "ch1_negative_edge": 3,
    "ch2_positive_edge": 4,
    "ch2_negative_edge": 5,
    "ext_positive_edge": 6,
    "ext_negative_edge": 7,
    "asg0": 8,
    "asg1": 9,
    "dsp": 10,
}

VALID_DECIMATIONS = tuple(2**n for n in range(17))


def scope_addr(offset: int) -> int:
    return SCOPE_BASE + offset


def nearest_decimation(decimation: int | float | None, default: int = 64) -> int:
    try:
        value = int(decimation) if decimation is not None else default
    except (TypeError, ValueError):
        value = default
    if value <= 0:
        value = default
    return min(VALID_DECIMATIONS, key=lambda option: abs(option - value))
