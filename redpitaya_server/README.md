# DiamondLev native server development

The server preserves the known-good port-2222 commands and adds:

```text
READ_STREAM_META chunk_length channels
READ_STREAM_NEXT max_length channels
READ_LOCKIN input frequency_hz bandwidth_hz phase_deg gain [internal|out1|out2]
GET_AIN_STATS channel [samples] [interval_us]
SAFE_SHUTDOWN
```

`READ_STREAM` continues to return the legacy `DLV1` frame. The v0.3 client
requests `READ_STREAM_META` for the `DLS1` sample index and automatically falls
back when connected to an older server.

The v0.4.1 client prefers `READ_STREAM_NEXT`. The server retains a cursor for
that TCP connection and sends only newly completed FPGA samples. This avoids
repeatedly copying/transmitting overlapping ring snapshots and makes every
normal packet boundary sample-contiguous. The DLS1 end index still exposes an
overrun exactly if the PC falls farther behind than the requested maximum.

`SAFE_SHUTDOWN` is one locked board operation that stops the scope stream,
sets OUT1 and OUT2 amplitudes to zero, disables both generator outputs, and
drives the laser-enable `DIO1_P` low. The server performs the same operation
when its service exits. The GUI sends it after its hardware command workers
have stopped, so a queued modulation command cannot run after shutdown.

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

Stop the installed service before a manual test so only one process owns port
2222, then run:

```sh
systemctl stop diamondlev-server
LD_LIBRARY_PATH=/opt/redpitaya/lib ./diamondlev_server 2222
```

Do not replace or enable the production service until the port-2222 tests pass
and the DAC output-enable register has been confirmed Off after reset.

After the manual test succeeds, stop the foreground server with Ctrl+C and
install/start the service:

```sh
chmod +x install_boot_safe_service.sh
./install_boot_safe_service.sh
systemctl start diamondlev-server.service
systemctl status diamondlev-server.service
```

From the PC checkout, verify the service and metadata stream:

```powershell
python tools/test_diamondlev_server.py --host 169.254.101.38 --port 2222 --stream
```

To explicitly verify the safe state (this switches the laser and both analog
outputs off):

```powershell
python tools/test_diamondlev_server.py --host 169.254.101.38 --port 2222 --safe-shutdown
```

Only after that passes, enable it at board boot with
`systemctl enable diamondlev-server.service`.

## Boot reliability

`diamondlev-server.service` deliberately has no dependency on nginx or SCPI.
The native server binds its socket itself and can start as soon as local files
are available. It restarts automatically if the process exits. The installer
still leaves the service disabled until a manual port-2222 test is completed.
