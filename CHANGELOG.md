# Changelog

## v0.3.0 - 2026-08-04

- Repaired native acquisition packet continuity by adding sample-index stream metadata support and using it to reject duplicates, detect gaps, and prevent false connections between discontinuous live packets.
- Improved GUI responsiveness by throttling plot repainting without slowing acquisition, logging, scope, spectrum, or lock-in workers.
- Fixed trend and monitor window scaling so each view applies its own selected duration reliably.
- Hardened live FFT and long-record FFT behavior with overlap-aware sample collection, gap restart for precision records, and peak-preserving display reduction.
- Improved lock-in acquisition recovery and preserved FPGA-sample-timed, ASG-coherent demodulation controls.
- Added native-server reconnect recovery for acquisition and lock-in workers.
- Centralized the application version and displayed `v0.3.0` in the GUI title, status/about area, startup logs, and package metadata.
