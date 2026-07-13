# DiamondLev Red Pitaya Server

DiamondLev-native board server.

## Safe Repeatable Deployment

Keep the GUI and Python package on the Windows computer. Only the native server
is installed on Red Pitaya. From PowerShell in the project directory run:

```powershell
.\redpitaya_server\deploy_safe.ps1 -RedPitaya 169.254.101.38
```

The deployer builds in `/root/diamondlev-staging`, installs versioned releases
under `/opt/diamondlev/releases`, and exposes only the verified release through
`/opt/diamondlev/current`. The single service is
`diamondlev-server.service`. If the new server does not answer `PING` locally,
the installer restores the previous release and service file automatically.

This deployment does not modify `/opt/redpitaya`, Red Pitaya web applications,
stock services, or network configuration. Do not upload the GUI to Red Pitaya
and do not let the GUI start servers over SSH.

Current commands:

- `PING` -> `PONG`
- `IDN` -> `DIAMONDLEV_SERVER`
- `READ_SCOPE decimation length channels` -> `DLV1` binary frame
- `START_STREAM decimation channels chunk_length` -> starts continuous acquisition
- `READ_STREAM chunk_length channels` -> newest chunk from circular buffer
- `STOP_STREAM` -> stops continuous acquisition
- `STATUS` -> reports stream state

## Copy To Red Pitaya

From Windows PowerShell in the DiamondLev project directory:

```powershell
scp .\redpitaya_server\diamondlev_server.c root@169.254.73.4:/root/diamondlev_server.c
scp .\redpitaya_server\Makefile root@169.254.73.4:/root/Makefile
```

Or copy the whole folder:

```powershell
scp -r .\redpitaya_server root@169.254.73.4:/root/redpitaya_server
```

## Build On Red Pitaya

SSH into the Red Pitaya:

```powershell
ssh root@169.254.73.4
```

Then build:

```sh
cd /root/redpitaya_server
make clean
make
```

The Makefile uses the Red Pitaya OS 2.07 / Linux 2024.1 C++ API directly:

```make
CXX ?= g++
CXXFLAGS ?= -O2 -Wall -Wextra -std=c++20 -I/opt/redpitaya/include -DHAVE_RP_API
LDFLAGS ?= -L/opt/redpitaya/lib
LDLIBS ?= -lrp -pthread
```

There is no fallback build. If `rp.h`, `librp`, or `g++` is missing, the build
should fail loudly.

If you copied the files directly into `/root`, use:

```sh
cd /root
make clean
make
```

## Run On Red Pitaya

```sh
./diamondlev_server 2222
```

Expected terminal output:

```text
DIAMONDLEV_SERVER listening on port 2222
```

Keep this terminal open while testing from Windows.

## Test From Windows

From the DiamondLev project directory:

```powershell
python .\tools\test_diamondlev_server.py
```

Expected:

```text
PING OK: PONG
IDN OK: DIAMONDLEV_SERVER
```

## Scope Frame Test

After `PING` and `IDN` pass, the GUI/native client can request:

```text
READ_SCOPE 64 16384 3
```

The server uses the simplest Red Pitaya API sequence:

```c
rp_AcqReset();
rp_AcqSetDecimationFactor(decimation);
rp_AcqStart();
/* wait long enough to fill the buffer */
rp_AcqStop();
rp_AcqGetOldestDataV(RP_CH_1, &size, ch1);
rp_AcqGetOldestDataV(RP_CH_2, &size, ch2);
```

## Live Stream Test

Live mode should use stream commands, not repeated `READ_SCOPE` calls:

```text
START_STREAM 64 3 2048
READ_STREAM 2048 3
READ_STREAM 2048 3
STOP_STREAM
```

Server logs should show `START_STREAM` once, then repeated `READ_STREAM`
lines with `write_pos`, `start_pos`, `chunk_length`, and channel statistics.
