# DiamondLev

Control software for levitated diamond optomechanics experiments.

## Hardware

- Red Pitaya STEMlab 125-14
- Koheron DRV200 laser driver
- Koheron P010 balanced detectors
- Laser monitor photodiode

## Run

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
python -m diamondlev.app
```

## Package Map

- `src/diamondlev/fpga/diamondlev_client.py` - native port-2222 client for acquisition, FFT, lock-in, analog reads, DIO, and generator control.
- `src/diamondlev/hardware/acquisition.py` - PyQt6 native acquisition workers.
- `src/diamondlev/analysis/fft.py` - FFT and peak finding helpers.
- `src/diamondlev/gui/main_window.py` - dark PyQt6 GUI with Live, Spectrum, Measurement, and Settings tabs.
- `fpga/` - FPGA lock-in and FFT frontend RTL plus the planned register map.
- `src/diamondlev/app.py` - GUI entry point.

## Development safety

The configured Red Pitaya native server listens on port `2222`. To override it
temporarily for a special test server, set `DIAMONDLEV_PORT` before launch:

```powershell
$env:DIAMONDLEV_PORT = "2222"
python diamond_redpitaya_gui.py
```

For the configured board at `169.254.101.38`, the client lets Windows choose
the active direct-cable Ethernet interface and retries transient connections.
`DIAMONDLEV_BIND_HOST` remains available as an optional override for unusual
multi-adapter setups, but it is not needed for the normal LAN-cable connection.

Lock-in OUT1/OUT2 selections choose the phase-reference channel; they do not
route the measured X/Y result to a DAC. The server derives lock-in timing from
the FPGA scope sample counter and, when selected, uses the active ASG channel's
actual hardware frequency. Output enable remains Off until the custom bitstream
is integrated and verified.

The current `DLI2` lock-in response reports whether FPGA sample timing and an
ASG-coherent reference are active. The client remains compatible with legacy
`DLI1` servers. The stock v0.94 image does not expose a reliable live ASG phase
pointer, so an absolute phase offset is calibratable but constant; cumulative
Linux-clock phase drift is removed.

For modulation measurements, start OUT1 modulation after connecting, then use
**Sync From Modulation** in the Lock-In tab. This selects OUT1 as both the exact
frequency and FPGA timing reference. The lock-in Fast/Balanced/Precision presets
change integration cycles, bandwidth, and plot update rate without enabling a
DAC route.

The compact UI keeps acquisition, scope, modulation, lock-in, and FFT tuning in
separate Settings dialogs. Acquisition defaults to the Balanced preset:
decimation 8192 and a 200 ms update interval.

The **Live FFT preview** checkbox remains visible on the Spectrum tab. Its own
Settings dialog separates preview performance from recorded FFT quality:
Very Fast is 2048 points / 0.05 s, Fast is 4096 points / 0.20 s, Balanced is
8192 points / 0.50 s, and Detailed is 16384 points / 1.00 s. Actual refresh is
also bounded by the acquisition update interval and board processing time.
