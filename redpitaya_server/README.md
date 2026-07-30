# DiamondLev native server development

The server preserves the known-good port-2222 commands and adds:

```text
READ_LOCKIN input frequency_hz bandwidth_hz phase_deg gain [internal|out1|out2]
```

Extended requests receive a little-endian `DLI2` frame containing X, Y, R, phase,
sample rate, integration duration, actual reference frequency, extended FPGA
sample index, and timing flags. The PC client also accepts the older `DLI1`
frame. Five-field requests from the known-good GUI automatically receive
`DLI1`, so deploying the updated server does not break the old client.

The current mixer is ARM-side but its timebase is the extended FPGA scope write
pointer, not Linux wall time. With OUT1/OUT2 selected, the server uses the
active ASG channel's actual quantized frequency. This removes cumulative
host/FPGA clock drift. After the custom bitstream is integrated, the command
will read FPGA X/Y registers without changing the GUI command.

Build on the Red Pitaya:

```sh
make clean
make
```

Safe alternate-port test:

```sh
LD_LIBRARY_PATH=/opt/redpitaya/lib ./diamondlev_server 2223
```

Do not replace or enable the production service until the alternate-port tests
pass and the DAC output-enable register has been confirmed Off after reset.

## Boot reliability

`diamondlev-server.service` deliberately has no dependency on nginx or SCPI.
The native server binds its socket itself and can start as soon as local files
are available. It restarts automatically if the process exits. The installer
still leaves the service disabled until a manual port-2222 test is completed.
