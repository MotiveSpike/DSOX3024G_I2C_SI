# DSOX3024G I2C Signal Integrity Analyser

A desktop application for automated I2C signal integrity measurements using a
**Keysight InfiniiVision DSOX/MSOX 3000 X-Series** oscilloscope.

The tool controls the scope over USB-TMC via PyVISA, runs six targeted captures,
measures every key I2C timing parameter, and reports PASS / WARN / FAIL against
the **NXP UM10204 Rev 7** specification table.

---

## Features

- Automatic device discovery — scans all VISA resources and lists compatible scopes
- Six dedicated scope configurations cover the full UM10204 timing parameter set:

  | Capture | Parameters measured |
  |---------|---------------------|
  | 1 – Waveform | SCL frequency, rise time, fall time, t_LOW, t_HIGH, V_IH, V_IL |
  | 2 – Data timing | t_SU;DAT (setup), t_HD;DAT (hold) |
  | 3 – STOP timing | t_SU;STO (STOP setup) |
  | 4 – START timing | t_HD;STA (START hold), t_SU;STA (repeated START setup) |
  | 5 – Bus-free | t_BUF (bus free time between STOP and next START) |

- Supports all four I2C speed grades:

  | Mode | Max clock |
  |------|-----------|
  | Standard Mode (Sm) | 100 kHz |
  | Fast Mode (Fm) | 400 kHz |
  | Fast-Mode Plus (Fm+) | 1 MHz |
  | Ultra Fast-Mode (UFm) | 5 MHz |

- Configurable PASS/WARN tolerance band (percentage of spec limit)
- Dark-themed waveform view with cursor annotations showing measured edges
- One-click CSV export of all results with timestamps
- Auto-refresh mode: re-runs measurements on a configurable interval
- `diagnose_visa.py` standalone utility for troubleshooting VISA/DLL issues

---

## Requirements

### Hardware
- Keysight InfiniiVision DSOX3024G (or compatible DSOX/MSOX 3000 X-Series)
- USB-A to USB-B cable connecting scope to PC

### Software
- Python 3.10 or newer (3.12 recommended)
- [Keysight IO Libraries Suite](https://www.keysight.com/find/iosuite) — installs `ktvisa32.dll`

### Python packages
```
pip install -r requirements.txt
```

| Package | Purpose |
|---------|---------|
| `pyvisa >= 1.13` | VISA instrument communication |
| `pyvisa-py >= 0.7` | Pure-Python VISA fallback backend |
| `PyQt5 >= 5.15` | GUI framework |
| `matplotlib >= 3.7` | Embedded waveform plots |
| `numpy >= 1.24` | Waveform analysis (setup/hold time extraction) |
| `pyusb >= 1.2` | USB enumeration for pyvisa-py backend |

---

## Installation

```bash
git clone <repo-url>
cd DSOX3024G_I2C_SI
pip install -r requirements.txt
```

---

## Usage

```bash
python main.py
```

### Workflow

1. **Connect** the oscilloscope via USB and power it on.
2. Click **Scan Devices** — the app lists all detected VISA instruments.
3. Select the oscilloscope and click **Connect**.
4. Set **SCL Channel**, **SDA Channel**, **VDD**, and **I2C Mode** to match
   your bus under test.
5. Click **Run Measurements** — the app configures the scope, runs all six
   captures, and populates the results table.
6. Each row shows the measured value, the spec limit, and a colour-coded
   PASS (green) / WARN (yellow) / FAIL (red) badge.
7. Click **Save CSV** to export results.

### Auto-refresh

Enable the **Auto Refresh** checkbox and set the interval (seconds) to
continuously re-run measurements. Useful for watching marginal parameters
drift under load or temperature.

---

## Project structure

```
DSOX3024G_I2C_SI/
├── main.py                      # Entry point — launches the Qt application
├── config.py                    # Default configuration (channels, VDD, mode)
├── requirements.txt
├── diagnose_visa.py             # Standalone VISA diagnostic utility
├── scope/
│   └── keysight_dsox3000.py    # VISA/SCPI driver for DSOX 3000 X-Series
├── measurements/
│   └── i2c_analyzer.py         # I2C analysis engine (SCPI + numpy)
└── ui/
    └── main_window.py           # PyQt5 main window
```

### Key design notes

**VISA initialisation order** (`main.py`): `init_visa()` is called *before*
`PyQt5` is imported. PyQt5 calls `CoInitializeEx()` for COM, which changes
the COM apartment model and prevents Keysight's `ktvisa32.dll` from loading
its sub-libraries (`WinError 1114`). Initialising VISA first avoids this.

**Measurement engine** (`measurements/i2c_analyzer.py`): Uses a hybrid
approach — SCPI built-in measurements for frequency, rise/fall time, and
duty cycle (fast, hardware-accelerated), and numpy analysis of downloaded
waveform data for setup/hold/bus-free times (not available as SCPI
measurements on this scope model).

**Spec database**: All limits are taken from UM10204 Rev 7 (NXP, 2021),
Table 10 (Sm/Fm/Fm+) and Table 15 (UFm).

---

## Troubleshooting

### No devices found after Scan

Run the diagnostic utility first:

```bash
python diagnose_visa.py
```

It applies the same DLL fix as the main app and reports which VISA backend
was found and what devices are visible. Common causes:

- Keysight IO Libraries Suite not installed, or installed but scope powered
  off/disconnected
- USB cable connected to the host-port on the scope front panel instead of
  the device-port on the rear
- `ktvisa32.dll` present but its runtime dependencies not yet registered —
  reboot after installing IO Libraries Suite

### `WinError 1114` on Windows

This happens when PyQt5 is imported before VISA is initialised. The app's
`main.py` handles this automatically; if you import the modules yourself
(e.g. in a Jupyter notebook) call `scope.keysight_dsox3000.init_visa()`
before any Qt imports.

### Measurements return `9.99e+37`

The scope returns this sentinel when a measurement is out of range or the
signal is not triggering. Check:
- Trigger level is set correctly (app sets it to VDD/2 automatically)
- The correct channels are connected and the signal is present
- The I2C mode selection matches the actual bus speed

---

## Configuration

Default values in `config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `scl_channel` | 1 | Oscilloscope channel for SCL |
| `sda_channel` | 2 | Oscilloscope channel for SDA |
| `default_vdd` | 3.3 V | Bus supply voltage |
| `default_i2c_mode` | `standard` | I2C speed grade |
| `auto_refresh_interval_s` | 2 s | Auto-refresh period |
| `waveform_points` | 2000 | Samples downloaded per capture |

---

## Licence

Internal tool — not for redistribution without permission.
