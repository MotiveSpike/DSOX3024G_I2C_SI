"""
Keysight InfiniiVision DSOX/MSOX 3000 X-Series oscilloscope driver.
Communication via USB-TMC using PyVISA.
SCPI command reference: Keysight InfiniiVision 3000 X-Series Programmer's Guide.
"""

import os
import time
from dataclasses import dataclass

import numpy as np
import pyvisa


# ---------------------------------------------------------------------------
# VISA backend resolver
# ---------------------------------------------------------------------------

# Keysight IO Libraries installs ktvisa32.dll into System32, but its runtime
# dependencies (ioRM.dll, ioUsb.dll, etc.) live in the suite's own folder.
# Register those folders NOW at import time — before PyQt5 or anything else
# loads — so Windows can resolve them when pyvisa opens the VISA library.
_KEYSIGHT_DIRS = [
    r"C:\Program Files\Keysight\IO Libraries Suite",
    r"C:\Program Files\Keysight\IO Libraries Suite\bin",
    r"C:\Program Files (x86)\Keysight\IO Libraries Suite",
    r"C:\Program Files (x86)\Keysight\IO Libraries Suite\bin",
]

for _d in _KEYSIGHT_DIRS:
    if os.path.isdir(_d):
        try:
            os.add_dll_directory(_d)
        except Exception:
            pass

# Candidate VISA DLLs tried in priority order.
_VISA_DLL_CANDIDATES = [
    r"C:\Windows\System32\ktvisa32.dll",
    r"C:\Windows\System32\visa32.dll",
    r"C:\Program Files\IVI Foundation\VISA\Win64\NIvisa\nivisa64.dll",
    r"C:\Program Files\IVI Foundation\VISA\Win64\agvisa\agbin\visa32.dll",
]


_rm_instance: pyvisa.ResourceManager | None = None


def init_visa() -> pyvisa.ResourceManager:
    """
    Initialize the VISA ResourceManager and cache it for the process lifetime.

    MUST be called before PyQt5 is imported.  PyQt5 initialises COM in a way
    that prevents Keysight's ktvisa32.dll from loading its own sub-libraries
    (DLL_INIT_FAILED / WinError 1114).  Calling this first locks the VISA
    session into the correct COM apartment before Qt changes it.
    """
    global _rm_instance
    if _rm_instance is not None:
        return _rm_instance

    for dll in _VISA_DLL_CANDIDATES:
        if not os.path.exists(dll):
            continue
        try:
            _rm_instance = pyvisa.ResourceManager(dll)
            return _rm_instance
        except Exception:
            continue

    # Last resort: pyvisa auto-detect
    _rm_instance = pyvisa.ResourceManager()
    return _rm_instance


def _open_rm() -> pyvisa.ResourceManager:
    """Return the cached VISA ResourceManager, initialising if not yet done."""
    return _rm_instance if _rm_instance is not None else init_visa()


@dataclass
class WaveformData:
    time_array: np.ndarray
    voltage_array: np.ndarray
    channel: int
    x_increment: float   # seconds per sample
    x_origin: float      # time of first sample (s)
    y_increment: float   # volts per count
    y_origin: float      # voltage at y_reference count
    y_reference: float   # data count at centre of screen


class KeysightDSOX3000:
    """
    Driver for Keysight InfiniiVision 3000 X-Series oscilloscopes.

    Typical USB VISA address:
        USB0::0x0957::0x17A6::<serial>::INSTR
    Call list_resources() to discover the address automatically.
    """

    VISA_TIMEOUT_MS = 15_000  # 15 s — digitise can take a while

    def __init__(self, visa_address: str):
        self.visa_address = visa_address
        self._rm = _open_rm()
        self._inst = None

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    def connect(self) -> str:
        """Open the VISA session. Returns the *IDN? string."""
        self._inst = self._rm.open_resource(self.visa_address)
        self._inst.timeout = self.VISA_TIMEOUT_MS
        self._inst.write_termination = "\n"
        self._inst.read_termination = "\n"
        idn = self._inst.query("*IDN?").strip()
        self._init_instrument()
        return idn

    def disconnect(self):
        if self._inst:
            self._inst.close()
            self._inst = None

    def _init_instrument(self):
        self._write(":SYSTem:HEADer OFF")          # suppress header echoes
        self._write(":WAVeform:FORMat BYTE")        # 8-bit raw samples
        self._write(":WAVeform:POINts:MODE RAW")    # full memory
        self._write(f":WAVeform:POINts 2000")

    # ------------------------------------------------------------------
    # Low-level helpers
    # ------------------------------------------------------------------

    def _write(self, cmd: str):
        self._inst.write(cmd)

    def _query(self, cmd: str) -> str:
        return self._inst.query(cmd).strip()

    def _query_float(self, cmd: str) -> float:
        return float(self._query(cmd))

    # ------------------------------------------------------------------
    # Scope state control
    # ------------------------------------------------------------------

    def run(self):
        self._write(":RUN")

    def stop(self):
        self._write(":STOP")

    def single(self):
        self._write(":SINGle")

    def auto_scale(self):
        """Trigger an autoscale and wait for it to settle."""
        self._write(":AUToscale")
        time.sleep(4)

    def digitize(self, channels: list[int]):
        """Halt acquisition and capture one synchronised frame."""
        ch_str = ",".join(f"CHANnel{c}" for c in channels)
        self._write(f":DIGitize {ch_str}")

    # ------------------------------------------------------------------
    # Channel setup
    # ------------------------------------------------------------------

    def set_channel_display(self, channel: int, on: bool):
        self._write(f":CHANnel{channel}:DISPlay {'1' if on else '0'}")

    def set_channel_scale(self, channel: int, volts_per_div: float):
        self._write(f":CHANnel{channel}:SCALe {volts_per_div:.4f}")

    def set_channel_offset(self, channel: int, offset_volts: float):
        self._write(f":CHANnel{channel}:OFFSet {offset_volts:.4f}")

    # ------------------------------------------------------------------
    # Timebase & trigger
    # ------------------------------------------------------------------

    def set_timebase(self, seconds_per_div: float):
        self._write(f":TIMebase:SCALe {seconds_per_div:.2e}")

    def set_trigger_edge(self, channel: int, level_v: float,
                         slope: str = "FALLing"):
        """
        slope: 'POSitive' | 'NEGative' | 'EITHer' | 'FALLing' | 'RISing'
        The DSOX3000 accepts 'RISing'/'FALLing' synonyms.
        """
        self._write(":TRIGger:MODE EDGE")
        self._write(f":TRIGger:EDGE:SOURce CHANnel{channel}")
        self._write(f":TRIGger:EDGE:SLOPe {slope}")
        self._write(f":TRIGger:EDGE:LEVel {level_v:.4f},CHANnel{channel}")

    # ------------------------------------------------------------------
    # I2C-oriented auto-configure
    # ------------------------------------------------------------------

    def _i2c_channel_setup(self, scl_ch: int, sda_ch: int, vdd: float):
        """Apply voltage scale and offset common to both I2C capture modes."""
        # Nearest standard scope step so VDD spans ~3 vertical divisions.
        # VDD=3.3 V → 1 V/div,  VDD=1.8 V → 0.5 V/div,  VDD=5 V → 2 V/div
        _steps = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
        v_div = min(_steps, key=lambda s: abs(s - vdd / 3.3))
        # Offset ±(2 × scale) splits the 8-div screen into two clean halves.
        # VDD=3.3 V → ±2 V,  VDD=1.8 V → ±1 V
        self.set_channel_scale(scl_ch, v_div)
        self.set_channel_scale(sda_ch, v_div)
        self.set_channel_offset(scl_ch,  2.0 * v_div)   # SCL
        self.set_channel_offset(sda_ch,  2.0 * v_div)   # SDA

    def configure_for_i2c(self, scl_ch: int = 1, sda_ch: int = 2,
                           vdd: float = 3.3, freq_khz: float = 100):
        """
        Capture 1 — waveform measurements (freq, rise/fall, duty, voltage levels).

        Short timebase (~36 bit-periods) centred on the trigger edge gives a
        dense, stable view of the clock and data signals suitable for SCPI
        measurements and voltage-level analysis.
        Trigger: SCL falling edge (simple, reliable on all firmware versions).
        """
        bit_period = 1.0 / (freq_khz * 1_000)
        total_s    = 36 * bit_period
        self.set_timebase(total_s / 10)                  # 10 horizontal divisions
        self._write(":TIMebase:REFerence CENTer")
        # Pre-trigger delay — tuned per I2C mode so a meaningful amount of
        # bus activity is visible before the trigger edge.
        _PRETRIGGER = {100: 100e-6, 400: 20e-6, 1000: 5e-6}
        pretrigger_s = min(_PRETRIGGER.get(freq_khz, 20e-6), total_s * 0.45)
        self._write(f":TIMebase:POSition {total_s / 2 - pretrigger_s:.6e}")
        self._i2c_channel_setup(scl_ch, sda_ch, vdd)
        self.set_trigger_edge(scl_ch, vdd / 2, "FALLing")

    def configure_for_i2c_data_timing(self, scl_ch: int = 1, sda_ch: int = 2,
                                       vdd: float = 3.3, freq_khz: float = 100):
        """
        Capture 2 — tSU;DAT and tHD;DAT.

        Focused 20 bit-period window triggered on SCL falling edge.
        Shows several consecutive data bits so numpy can find the worst-case
        (minimum) setup and hold times across multiple SDA transitions.
        """
        bit_period = 1.0 / (freq_khz * 1_000)
        total_s    = 20 * bit_period
        self.set_timebase(total_s / 10)
        self._write(":TIMebase:REFerence CENTer")
        self._write(":TIMebase:POSition 0")              # trigger at centre
        self._i2c_channel_setup(scl_ch, sda_ch, vdd)
        self.set_trigger_edge(scl_ch, vdd / 2, "FALLing")

    def configure_for_i2c_stop_timing(self, scl_ch: int = 1, sda_ch: int = 2,
                                       vdd: float = 3.3, freq_khz: float = 100):
        """
        Capture 3 — tSU;STO (STOP setup time).

        Pattern trigger is not supported on this scope firmware, so a plain
        SCL falling edge trigger is used with a 200 bit-period window and
        LEFT reference.  This guarantees at least one complete START→…→STOP
        transaction is present in the capture window.  The numpy analyser
        searches the full window for the STOP condition (SDA↑ while SCL HIGH)
        and measures back to the preceding SCL rising edge.
        """
        bit_period = 1.0 / (freq_khz * 1_000)
        self.set_timebase((200 * bit_period) / 10)
        self._write(":TIMebase:REFerence LEFT")
        self._write(":TIMebase:POSition 0")
        self._i2c_channel_setup(scl_ch, sda_ch, vdd)
        # Pattern trigger not supported — use SCL falling edge with a wide
        # window so a full START→…→STOP transaction is always in the frame.
        # numpy searches the entire window for SDA↑ while SCL HIGH.
        self.set_trigger_edge(scl_ch, vdd / 2, "FALLing")

    def configure_for_i2c_start_timing(self, scl_ch: int = 1, sda_ch: int = 2,
                                        vdd: float = 3.3, freq_khz: float = 100):
        """
        Capture 4 — tHD;STA (START hold time).

        Triggers on SDA falling edge so a START condition (SDA↓ while SCL HIGH)
        lands near the centre of the window.  The 50 bit-period window gives
        enough post-trigger room for numpy to find the SCL falling edge that
        follows the START condition (t1 of tHD;STA).
        """
        bit_period = 1.0 / (freq_khz * 1_000)
        total_s    = 50 * bit_period
        self.set_timebase(total_s / 10)
        self._write(":TIMebase:REFerence CENTer")
        self._write(":TIMebase:POSition 0")
        self._i2c_channel_setup(scl_ch, sda_ch, vdd)
        self.set_trigger_edge(sda_ch, vdd / 2, "FALLing")  # SDA falling = START event

    def configure_for_i2c_setup_start_timing(self, scl_ch: int = 1, sda_ch: int = 2,
                                              vdd: float = 3.3, freq_khz: float = 100):
        """
        Capture 5 — tSU;STA (repeated START setup time).

        Trigger: SDA falling edge (the repeated START event itself).
        The trigger is placed at 80 % from the left edge of the window so the
        pre-trigger region (80 % of the total window) reliably contains the SCL
        rising edge that precedes the repeated START condition.

        tSU;STA = last SCL rising edge before trigger → SDA falling (trigger).
        """
        bit_period = 1.0 / (freq_khz * 1_000)
        total_s    = 20 * bit_period
        self.set_timebase(total_s / 10)
        self._write(":TIMebase:REFerence CENTer")
        # POSition = total_s/2 - pretrigger_s
        # pretrigger_s = 0.8 * total_s  →  POSition = -0.3 * total_s
        # Negative value → trigger is to the right of centre (80 % from left).
        self._write(f":TIMebase:POSition {-0.3 * total_s:.6e}")
        self._i2c_channel_setup(scl_ch, sda_ch, vdd)
        self.set_trigger_edge(sda_ch, vdd / 2, "FALLing")   # SDA↓ = repeated START

    def configure_for_i2c_bus_free_timing(self, scl_ch: int = 1, sda_ch: int = 2,
                                           vdd: float = 3.3, freq_khz: float = 100):
        """
        Capture 6 — tBUF (bus free time between STOP and START).

        A plain SCL falling edge trigger with a very wide 250 bit-period window
        and LEFT reference (trigger at the left edge) maximises post-trigger
        room.  The window is wide enough to guarantee at least one complete
        STOP → bus-idle → START sequence is captured.

        tBUF = SDA rising (STOP) → SDA falling (next START), both while SCL HIGH.
        """
        bit_period = 1.0 / (freq_khz * 1_000)
        self.set_timebase((250 * bit_period) / 10)
        self._write(":TIMebase:REFerence LEFT")
        self._write(":TIMebase:POSition 0")
        self._i2c_channel_setup(scl_ch, sda_ch, vdd)
        self.set_trigger_edge(scl_ch, vdd / 2, "FALLing")   # SCL↓ — reliable on all firmware

    # ------------------------------------------------------------------
    # Built-in measurements (SCPI)
    # ------------------------------------------------------------------

    def measure_frequency(self, channel: int) -> float:
        self._write(f":MEASure:FREQuency CHANnel{channel}")
        return self._query_float(f":MEASure:FREQuency? CHANnel{channel}")

    def measure_period(self, channel: int) -> float:
        self._write(f":MEASure:PERiod CHANnel{channel}")
        return self._query_float(f":MEASure:PERiod? CHANnel{channel}")

    def measure_vmax(self, channel: int) -> float:
        return self._query_float(f":MEASure:VMAXimum? CHANnel{channel}")

    def measure_vmin(self, channel: int) -> float:
        return self._query_float(f":MEASure:VMINimum? CHANnel{channel}")

    def measure_vhigh(self, channel: int) -> float:
        """Logic-high voltage level (histogram top)."""
        return self._query_float(f":MEASure:VHIGh? CHANnel{channel}")

    def measure_vlow(self, channel: int) -> float:
        """Logic-low voltage level (histogram base)."""
        return self._query_float(f":MEASure:VLOW? CHANnel{channel}")

    def measure_rise_time(self, channel: int) -> float:
        """Rise time (10 % → 90 %) in seconds."""
        self._write(f":MEASure:RISetime CHANnel{channel}")
        return self._query_float(f":MEASure:RISetime? CHANnel{channel}")

    def measure_fall_time(self, channel: int) -> float:
        """Fall time (90 % → 10 %) in seconds."""
        self._write(f":MEASure:FALLtime CHANnel{channel}")
        return self._query_float(f":MEASure:FALLtime? CHANnel{channel}")

    def measure_duty_cycle(self, channel: int) -> float:
        """Duty cycle in percent."""
        self._write(f":MEASure:DUTYcycle CHANnel{channel}")
        return self._query_float(f":MEASure:DUTYcycle? CHANnel{channel}")

    def measure_delay(self, src_ch: int, src_edge: str,
                      dst_ch: int, dst_edge: str) -> float:
        """
        Measure edge-to-edge delay between two channels.
        edge strings: 'RISing' | 'FALLing'
        Returns delay in seconds (can be negative).
        """
        self._write(f":MEASure:DELay:DEFine {src_edge},1,{dst_edge},1")
        return self._query_float(
            f":MEASure:DELay? CHANnel{src_ch},CHANnel{dst_ch}"
        )

    # ------------------------------------------------------------------
    # Waveform download
    # ------------------------------------------------------------------

    def get_waveform(self, channel: int) -> WaveformData:
        """
        Download raw waveform data for *channel* and return a WaveformData
        with calibrated time and voltage arrays.
        """
        self._write(f":WAVeform:SOURce CHANnel{channel}")

        # Preamble: 10 comma-separated ASCII fields
        pre = self._query(":WAVeform:PREamble?").split(",")
        x_inc   = float(pre[4])
        x_orig  = float(pre[5])
        y_inc   = float(pre[7])
        y_orig  = float(pre[8])
        y_ref   = float(pre[9])

        # Raw binary data (IEEE 488.2 definite-length block)
        self._inst.write(":WAVeform:DATA?")
        raw = self._inst.read_raw()

        # Parse block header  #NXXXXXXX
        n_digits = int(chr(raw[1]))
        data_start = 2 + n_digits
        samples = np.frombuffer(raw[data_start:], dtype=np.uint8).astype(np.float64)

        voltage = (samples - y_ref) * y_inc + y_orig
        time_arr = x_orig + np.arange(len(voltage)) * x_inc

        return WaveformData(
            time_array=time_arr,
            voltage_array=voltage,
            channel=channel,
            x_increment=x_inc,
            x_origin=x_orig,
            y_increment=y_inc,
            y_origin=y_orig,
            y_reference=y_ref,
        )

    # ------------------------------------------------------------------
    # Screen capture
    # ------------------------------------------------------------------

    def get_screen_capture_png(self) -> bytes:
        """
        Return the scope's current display as raw PNG bytes.
        Saves the image directly from scope firmware (colour, no ink-saver).
        """
        self._write(":HARDcopy:INKSaver OFF")
        self._inst.write(":DISPlay:DATA? PNG,SCReen,COLor")
        raw = self._inst.read_raw()
        # Strip IEEE 488.2 block header
        n_digits = int(chr(raw[1]))
        return bytes(raw[2 + n_digits:])

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------

    @staticmethod
    def list_resources() -> tuple[list[str], str]:
        """
        Return (resource_list, backend_path) using the best available
        VISA backend.  Raises if no working backend is found.
        """
        rm = _open_rm()
        return list(rm.list_resources()), str(rm.visalib)
