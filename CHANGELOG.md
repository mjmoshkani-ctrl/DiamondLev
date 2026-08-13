# Changelog

## v0.5.1 - 2026-08-13

- Added a dedicated Loading page with two equal, independent live camera views
  and a shared settings panel for the selected camera.
- Added vendor-neutral camera adapters for OpenCV/UVC, Ximea xiAPI, and Basler
  pypylon, allowing two cameras from different manufacturers to run together.
- Added independent device selection, exposure, gain, frame rate, rotation,
  mirroring, crosshairs, start/stop controls, health readouts, and persistent
  settings for both cameras.
- Added background SDK discovery and one-frame camera mailboxes with a capped
  15 Hz GUI display rate, preventing camera frames from building up in the Qt
  event queue during long loading sessions.
- Added Start Both, Stop Both, paired PNG snapshots, and camera-device shutdown
  as part of the main application close sequence.

## v0.5.0 - 2026-08-07

- Added one selector-driven Advanced workspace for calibration, analysis,
  excitation, feedback planning, and Red Pitaya diagnostics, with dynamic
  settings and context-sensitive time, PSD, spectrogram, XY, coherence, and
  phase plots.
- Added functional XY response-matrix capture, detector-offset statistics,
  displacement scaling, noise-equivalent displacement, bounded spectrogram,
  resonance tracking, ringdown fitting, cross-spectrum/coherence, triggered
  event recording, stream continuity, and loopback gain/phase analysis.
- Added safely armed sine-burst, stepped sweep/chirp, phase-scan, signal
  generator, and analog/digital I/O operations on a dedicated worker thread.
- Added GUI/stream health reporting for timer latency, analysis mailbox depth,
  discarded stale analysis frames, bounded-buffer memory, sample count, and
  active output resources.
- Kept long-running operation buffers and plot histories hard-bounded. Advanced
  processing uses a one-frame mailbox so FFT/fitting work cannot create an
  unbounded Qt event queue.
- Capability-gated simultaneous multitone, arbitrary-waveform upload, and
  deterministic single-mode damping until their required FPGA/server support
  exists; unsafe network-loop feedback is not emulated on the PC.
- Removed the obsolete standalone Feedback tab; feedback-related workflows now
  live under the Advanced selector.

## v0.4.2 - 2026-08-07

- Moved laser modulation access into the Live tab's Laser panel through a
  `Modulation Settings...` button and a synchronized OUT1 status indicator.
- Replaced the standalone Laser Modulation tab with a single settings dialog,
  reducing navigation clutter without changing modulation behavior.
- Kept the existing OUT1 voltage validation, start confirmation, Laser OFF
  ordering, and application safe-shutdown behavior.

## v0.4.1 - 2026-08-05

- Added cursor-based `READ_STREAM_NEXT` acquisition. The Red Pitaya now sends
  only new FPGA samples per request instead of repeatedly transferring large
  overlapping ring snapshots, reducing ARM, network, and GUI load.
- Retained end-sample metadata so a delayed PC still reports an exact stream
  overrun and never silently joins missing samples.
- Added atomic board-side `SAFE_SHUTDOWN`: stop streaming, zero and disable
  OUT1/OUT2, and drive the `DIO1_P` laser-enable line low.
- Made GUI close stop all hardware command workers before issuing the final
  synchronous safe-shutdown command. QApplication exit and normal disconnect
  also request the safe state.
- Added a port-2222 continuity/safety diagnostic and protocol regression tests.
- Made the board service installer work from any uploaded directory instead of
  requiring the source to be located at `/root/redpitaya_server`.

## v0.4.0 - 2026-08-05

- Replaced amplitude-spectrum rendering with correctly normalized one-sided
  power spectral density in V²/Hz or dB V²/Hz for both live and long records.
- Repurposed long-record averaging as 50%-overlapped Welch averaging, making
  the resolution-versus-smoothness tradeoff explicit.
- Added interactive long-PSD resonance analysis: click near a peak to locate
  it, fit a Lorentzian plus local linear background, and overlay the fit and
  FWHM markers.
- Added fitted resonance frequency and uncertainty, FWHM linewidth, estimated
  Q, fit R², integrated RMS, and a resolution-limited warning.
- Long capture now pauses Live PSD so the completed record remains available
  for inspection and peak fitting.

## v0.3.8 - 2026-08-05

- Fixed Live FFT resolution after the v0.3.7 non-overlapping stream change by
  accumulating consecutive new frames in a bounded 32k-sample PC buffer.
- A selected 16,384-point Live FFT now uses the full record after warm-up,
  giving about 0.93 Hz bins at the 15.26 kHz acquisition preset.
- Added an explicit FFT buffer warm-up readout and corrected the record label
  from board FFT to continuous Live FFT.

## v0.3.7 - 2026-08-05

- Increased the native rolling-stream safety window to four update periods,
  using the FPGA circular buffer to absorb short Windows/network delays.
- Removed overlapping samples in the acquisition worker before GUI delivery,
  reducing plot work while preserving every genuinely new sample.
- Added explicit stream-overrun reporting instead of silently displaying an
  unexplained blank interval when the FPGA ring is genuinely exceeded.

## v0.3.6 - 2026-08-04

- Removed the growing slow-monitor history copy from every AIN packet; monitor
  packets now contain only the current bounded-average measurement.
- Limited Live rendering work to the selected display window and retained raw
  waveform samples only while the rolling-waveform view is visible.
- Moved Live Spectrum processing to the already-received acquisition frame so
  opening Spectrum no longer stalls port-2222 streaming with extra FFT reads.
- Enabled Live FFT preview by default and made the XY tab start automatically,
  enabling both required detector channels when necessary.

## v0.3.5 - 2026-08-04

- Fixed the v0.3.4 Windows startup crash by initializing `QSettings` on the
  main window before loading saved preferences.
- Delayed background QThread startup until preference loading and UI
  construction complete, preventing orphan-thread warnings after a startup
  exception.

## v0.3.4 - 2026-08-04

- Persisted the selected laser-monitor channel, zero-light offset, mW/V scale,
  monitor window, Live mode, and Live window across application restarts.
- Lowered the default phase-valid magnitude threshold from 1 mV to 1 uV so
  measured lock-in signals in the tens of microvolts produce a phase trace.
- Made RMS trend the default Live mode and clarified that multi-second rolling
  waveform views display the individual pulsed waveform rather than a smooth
  envelope.
- Added 0.1 s and 0.2 s windows for inspecting pulse shape without long-window
  display aliasing.

## v0.3.3 - 2026-08-04

- Removed blocking server-side AIN burst reads from normal GUI operation.
  Laser-monitor smoothing and range calculation now use five quick readings
  collected over successive PC polling intervals.
- Rate-limited monitor errors and reconnect attempts to prevent terminal floods
  and reconnect storms after a transient timeout.
- Broke or cleared live waveform curves across both metadata and legacy stream
  gaps, preventing long diagonal lines after a delayed packet or stream restart.
- Added a one-click zero-light calibration using the current monitor voltage.

## v0.3.2 - 2026-08-04

- Added native-server version and capability reporting so an old board server
  is no longer mistaken for a working lock-in server.
- Changed the laser monitor from a single instantaneous AIN read to configurable
  mean/min/max sampling over approximately 20 ms, capturing pulsed signals.
- Added AIN0-AIN3 selection, raw voltage/range readouts, and editable zero/scale
  calibration instead of presenting a hard-coded conversion as authoritative.
- Added a safe laser-monitor diagnostic utility that does not switch the laser
  or analog outputs.

## v0.3.1 - 2026-08-04

- Restored the missing Laser Monitor page and added live AIN0, calibrated-power,
  and request-latency status through the native port-2222 service.
- Sized native stream frames from the selected decimation and update interval,
  preventing the default long-record FFT presets from losing samples.
- Preserved the legacy `READ_STREAM` response while adding an explicit
  metadata command, so a v0.2 GUI remains a safe rollback client.
- Applied acquisition channel changes to a running worker and made trend-window
  changes take effect immediately without mixing old waveform resolution.
- Fixed watchdog clock handling and reduced plot rendering overhead.
- Validated active OUT1 lock-in references, used coherent integration periods,
  and labeled the current implementation accurately as native ARM DSP with
  FPGA sample timing.
- Documented a port-2222 SSH tunnel for office access through the lab PC.

## v0.3.0 - 2026-08-04

- Repaired native acquisition packet continuity by adding sample-index stream metadata support and using it to reject duplicates, detect gaps, and prevent false connections between discontinuous live packets.
- Improved GUI responsiveness by throttling plot repainting without slowing acquisition, logging, scope, spectrum, or lock-in workers.
- Fixed trend and monitor window scaling so each view applies its own selected duration reliably.
- Hardened live FFT and long-record FFT behavior with overlap-aware sample collection, gap restart for precision records, and peak-preserving display reduction.
- Improved lock-in acquisition recovery and preserved FPGA-sample-timed, ASG-coherent demodulation controls.
- Added native-server reconnect recovery for acquisition and lock-in workers.
- Centralized the application version and displayed `v0.3.0` in the GUI title, status/about area, startup logs, and package metadata.
