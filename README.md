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
- `src/diamondlev/gui/advanced_tab.py` - selector-driven advanced operations,
  bounded analysis workers, Red Pitaya sequences, and GUI-health reporting.
- `src/diamondlev/gui/loading_tab.py` - two independent camera views for trap
  loading, with vendor-neutral selection and bounded latest-frame display.
- `src/diamondlev/hardware/cameras.py` - optional OpenCV/UVC, Ximea xiAPI, and
  Basler pypylon camera adapters.
- `fpga/` - FPGA lock-in and FFT frontend RTL plus the planned register map.
- `src/diamondlev/app.py` - GUI entry point.

## Development safety

The configured Red Pitaya native server and every GUI hardware function use
TCP port `2222`:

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

The compact UI keeps acquisition, scope, modulation, lock-in, and PSD tuning in
separate Settings dialogs. Acquisition defaults to the Balanced preset:
decimation 8192 and a 200 ms update interval.

Live defaults to **RMS trend** for a smooth overview. **Rolling waveform** shows
the actual detector samples; with a pulsed laser and a multi-second window this
naturally appears as dense pulse groups. Use a short rolling window for pulse
shape and RMS trend for a smooth 5-300 s view.

The Laser Monitor page reads AIN0 through the same native connection family on
port 2222 and shows the raw voltage, calibrated optical power, and request
latency. Its history follows the selected trend window.

For a pulsed laser, the GUI reports the rolling mean, minimum, and maximum of
five quick AIN readings. Sampling occurs once per monitor polling interval, so
it does not block fast acquisition. The Laser Monitor page can select AIN0-AIN3
and edit the zero-light voltage and mW/V calibration. The default
`0.460 V = 2.50 mW` conversion is only an initial calibration and must be
replaced with the measured response of the connected monitor photodiode.

To identify the connected slow input, run this once with the laser off and once
with it on:

```powershell
python tools/diagnose_laser_monitor.py --host 169.254.101.38 --port 2222
```

The **Live PSD preview** checkbox remains visible on the Spectrum tab. Its own
Settings dialog separates preview performance from recorded PSD quality:
Very Fast is 2048 points / 0.05 s, Fast is 4096 points / 0.20 s, Balanced is
8192 points / 0.50 s, and Detailed is 16384 points / 1.00 s. Actual refresh is
also bounded by the acquisition update interval.

Long captures produce a one-sided PSD in V²/Hz. Optional Welch averaging uses
50%-overlapped segments for a smoother estimate at the cost of frequency
resolution. After a long PSD completes, click near a resonance to fit a local
Lorentzian plus linear background. The GUI overlays the fit and FWHM markers
and reports the fitted frequency, linewidth, Q estimate, R², and integrated
RMS. Q is physically meaningful only for a stationary, undriven resonance and
is marked resolution-limited when the fitted width is too close to the PSD bin
spacing.

## Advanced workspace

The Advanced page selects one operation from Calibration, Analysis,
Excitation, Feedback, or Diagnostics and replaces the settings panel and plot
context accordingly. Supported workflows include XY response calibration,
offset/noise calibration, spectrograms, resonance tracking, ringdown,
cross-spectrum/coherence, event capture, stepped excitation, phase scans,
scope/continuity diagnostics, I/O, and loopback gain/phase measurements.

Advanced analysis receives the shared acquisition stream; it never opens a
second high-rate scope reader. A one-frame mailbox prevents analysis work from
growing the Qt event queue. Raw history is capped at 2,000,000 samples,
spectrogram history at 600 columns by 4096 bins, and tracker history at 10,000
points. Saving large results runs on a background worker. The health row shows
GUI timer latency, mailbox state, discarded stale analysis frames, bounded
memory, retained samples, and active output resources.

Output-producing operations require **Arm outputs**, enforce the ±1 V limit,
and reject an OUT1 conflict with laser modulation. **STOP ALL OUTPUTS** invokes
the board safe state. True simultaneous multitone/AWG generation and
deterministic resonant feedback remain disabled until matching FPGA/server
support exists; they are not approximated using nondeterministic PC/network
feedback.

## Loading cameras

The Loading page runs two independent camera capture threads and displays only
the newest frame from each camera at a capped 15 Hz GUI rate. The two panes may
use different backends: OpenCV/UVC, Ximea xiAPI, or Basler pypylon. Camera
acquisition therefore cannot create an unbounded Qt frame queue or compete with
Red Pitaya plotting on the GUI thread.

The health counter reports **display skips**, meaning camera frames deliberately
replaced before rendering when acquisition is faster than the 15 Hz display.
This is normal and is not a camera acquisition error.

OpenCV/UVC support is installed by `requirements.txt`. Ximea requires the
vendor's Windows Software Package and `xiapi` Python module. Basler requires
pylon plus `python -m pip install pypylon`. Missing optional SDKs are reported
inside the Loading page and do not prevent DiamondLev from starting.

Select a camera pane before changing exposure, gain, frame rate, rotation,
mirroring, or crosshair settings. Choices persist independently for Camera 1
and Camera 2. **Save Both Snapshots** writes paired latest-frame PNGs; the
cameras do not need identical frame rates. Closing DiamondLev stops both
capture threads and closes both vendor device handles before application exit.

## Direct-connected PC

When the Red Pitaya Ethernet cable is connected to the same PC running
DiamondLev, use `169.254.101.38` in the GUI. No tunnel is needed; the native
endpoint is `169.254.101.38:2222`.

## Use the lab Red Pitaya from the office

Keep the Red Pitaya connected to the lab PC, and enable an SSH server on that
PC. From PowerShell on the office PC, create a tunnel:

```powershell
ssh -N -L 2222:169.254.101.38:2222 LAB_USER@LAB_PC_ADDRESS
```

Leave that PowerShell window open. In DiamondLev on the office PC, set the Red
Pitaya IP to `127.0.0.1` and connect. Acquisition, Laser Monitor, modulation,
lock-in, and control commands all travel through the same local port 2222.
The lab PC must be able to reach the board IP shown in the command, and its SSH
port must be reachable through the lab firewall or approved VPN.
