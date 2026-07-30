# DiamondLev FPGA DSP development

This directory contains the isolated start of the FPGA-fabric lock-in and FFT
path. It does not replace or load a Red Pitaya bitstream yet.

Target hardware identified from `/opt/redpitaya/bin/profiles`:

- STEMlab 125-14 Pro v2.0, model ID 21
- Zynq-7010 (`z10_125_pro_v2` FPGA profile)
- Two 14-bit, 125 MS/s ADC inputs and two DAC outputs

- `rtl/diamondlev_lockin_core.v`: selectable IN1/IN2 I/Q mixer, one-pole
  low-pass filters, phase accumulator, and decimated X/Y output.
- `rtl/diamondlev_fft_stream_frontend.v`: selectable ADC input, external
  window-ROM interface, and framed AXI-Stream input for Xilinx FFT IP.
- `REGISTER_MAP.md`: proposed ARM/FPGA boundary that preserves the existing
  port-2222 GUI protocol.

The lock-in core expects sine and cosine values from a Xilinx DDS Compiler or
equivalent LUT. The same `phase_word` should drive the modulation/reference
output path so demodulation remains phase coherent.

Before synthesis, import these modules into the Red Pitaya
`z10_125_pro_v2` v0.94 FPGA project. Preserve the existing scope,
ASG calibration, DIO, and AMS blocks. Load the resulting image temporarily for
testing; do not configure it at boot until acquisition, laser-disable behavior,
and factory-image recovery are verified.
