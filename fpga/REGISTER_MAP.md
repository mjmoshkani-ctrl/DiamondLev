# DiamondLev FPGA DSP register plan

This register block is intentionally separate from the existing v0.94 scope,
ASG, DIO, and AMS maps. The first integration target is an unused system-bus
slot selected after the exact Red Pitaya board profile is confirmed.

| Offset | Access | Purpose |
|---:|:---:|---|
| `0x00` | RW | Control: bit 0 lock-in enable, bit 1 FFT start, bit 2 output enable |
| `0x04` | RW | Lock-in input: 0 IN1, 1 IN2 |
| `0x08` | RW | Lock-in future output route: 0 Off, 1 OUT1, 2 OUT2, 3 Both |
| `0x0C` | RW | Lock-in output component: 0 X, 1 Y |
| `0x10` | RW | 32-bit NCO phase increment |
| `0x14` | RW | 32-bit NCO phase offset |
| `0x18` | RW | IIR filter shift and output decimation configuration |
| `0x20` | RO | Latest signed X result |
| `0x24` | RO | Latest signed Y result |
| `0x28` | RO | Lock-in sample counter/status |
| `0x30` | RW | FFT input and window selection |
| `0x34` | RO | FFT status and overflow flags |
| `0x38` | RO | FFT completed-frame counter |

Safety rule: reset and bitstream load must clear output enable and select route
Off. The GUI may select a future route, but the native server must not set the
output-enable bit without a separate confirmation path.

The port-2222 commands remain stable. `READ_LOCKIN` currently returns `DLI2`,
including the FPGA sample counter, actual reference frequency, and timing flags;
the PC client also accepts legacy `DLI1`. After FPGA integration, the same
command will read X/Y from `0x20/0x24`, apply ADC calibration, and calculate
R/phase. `READ_FFT` will similarly switch from the current ARM radix-2 routine
to the FPGA result RAM without changing the GUI command.
