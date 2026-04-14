"""
I2C signal-integrity measurement engine.

Uses a mix of SCPI built-in measurements (frequency, rise/fall time,
voltage levels) and numpy analysis of downloaded waveform data
(setup time, hold time) so that all key I2C timing parameters are
covered even when the scope's built-in decoder is unavailable.

I2C specification limits are taken from UM10204 Rev 7 (NXP, 2021).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from scope.keysight_dsox3000 import KeysightDSOX3000, WaveformData


# ---------------------------------------------------------------------------
# I2C specification tables  (UM10204, Table 10)
# ---------------------------------------------------------------------------

_NS = 1e-9   # nanosecond
_US = 1e-6   # microsecond

I2C_SPECS: dict[str, dict] = {
    "standard": {           # Sm – 100 kbit/s  (UM10204 Table 10)
        "label":             "Standard Mode (100 kHz)",
        "freq_max_hz":        100_000,
        "rise_time_max_s":    1000 * _NS,
        "fall_time_max_s":    300  * _NS,
        "t_low_min_s":        4700 * _NS,   # tLOW
        "t_high_min_s":       4000 * _NS,   # tHIGH
        "setup_data_min_s":   250  * _NS,   # tSU;DAT
        "hold_data_min_s":    0,             # tHD;DAT  (0 s minimum)
        "setup_start_su_min_s": 4700 * _NS, # tSU;STA (repeated START setup)
        "setup_start_min_s":  4700 * _NS,   # tSU;STA (alias kept for compat)
        "hold_start_min_s":   4000 * _NS,   # tHD;STA
        "setup_stop_min_s":   4000 * _NS,   # tSU;STO
        "bus_free_min_s":     4700 * _NS,   # tBUF
    },
    "fast": {               # Fm – 400 kbit/s  (UM10204 Table 10)
        "label":             "Fast Mode (400 kHz)",
        "freq_max_hz":        400_000,
        "rise_time_max_s":    300  * _NS,
        "fall_time_max_s":    300  * _NS,
        "t_low_min_s":        1300 * _NS,
        "t_high_min_s":       600  * _NS,
        "setup_data_min_s":   100  * _NS,
        "hold_data_min_s":    0,
        "setup_start_su_min_s": 600 * _NS,
        "setup_start_min_s":  600  * _NS,
        "hold_start_min_s":   600  * _NS,
        "setup_stop_min_s":   600  * _NS,
        "bus_free_min_s":     1300 * _NS,
    },
    "fast_plus": {          # Fm+ – 1 Mbit/s  (UM10204 Table 10)
        "label":             "Fast-Mode Plus (1 MHz)",
        "freq_max_hz":        1_000_000,
        "rise_time_max_s":    120  * _NS,
        "fall_time_max_s":    120  * _NS,
        "t_low_min_s":        500  * _NS,
        "t_high_min_s":       260  * _NS,
        "setup_data_min_s":   50   * _NS,
        "hold_data_min_s":    0,
        "setup_start_su_min_s": 260 * _NS,
        "setup_start_min_s":  260  * _NS,
        "hold_start_min_s":   260  * _NS,
        "setup_stop_min_s":   260  * _NS,
        "bus_free_min_s":     500  * _NS,
    },
    "ultra_fast": {         # UFm – 5 Mbit/s  (UM10204 Table 15)
        "label":             "Ultra Fast-Mode (5 MHz)",
        "freq_max_hz":        5_000_000,
        "rise_time_max_s":    50   * _NS,
        "fall_time_max_s":    50   * _NS,
        "t_low_min_s":        50   * _NS,
        "t_high_min_s":       50   * _NS,
        "setup_data_min_s":   30   * _NS,
        "hold_data_min_s":    10   * _NS,
        "setup_start_su_min_s": 50 * _NS,
        "setup_start_min_s":  50   * _NS,
        "hold_start_min_s":   50   * _NS,
        "setup_stop_min_s":   50   * _NS,
        "bus_free_min_s":     80   * _NS,
    },
}


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class MeasResult:
    name: str
    value: Optional[float]
    unit: str                       # 'Hz', 's', 'V', '%'
    spec_limit: Optional[float] = None
    spec_type: str = "max"          # 'max' → value ≤ limit is PASS
                                    # 'min' → value ≥ limit is PASS
    pass_fail: Optional[bool] = None
    marginal: bool = False          # True = within tolerance but outside strict limit → WARN
    error: Optional[str] = None
    # Cursor annotation fields — set by _waveform_timing() for timing results
    cursor_t0:    Optional[float] = None   # seconds — start edge of measurement
    cursor_t1:    Optional[float] = None   # seconds — end edge of measurement
    cursor_color: str             = "#FFFFFF"

    def evaluate(self, tolerance_pct: float = 0.0):
        """
        Evaluate pass/fail with an optional tolerance band.

        tolerance_pct : percentage of the spec limit used as a soft margin.
                        Values inside the margin are PASS but flagged marginal=True (WARN).
                        Values outside both limit and margin are hard FAIL.
        """
        self.marginal = False
        if self.value is None or self.spec_limit is None:
            self.pass_fail = None
            return

        margin = abs(self.spec_limit) * tolerance_pct / 100.0

        if self.spec_type == "max":
            strict = self.value <= self.spec_limit
            soft   = self.value <= self.spec_limit + margin
        else:
            strict = self.value >= self.spec_limit
            soft   = self.value >= self.spec_limit - margin

        if strict:
            self.pass_fail = True
            self.marginal  = False
        elif soft:
            self.pass_fail = True     # treated as pass within tolerance
            self.marginal  = True     # but flagged as WARN
        else:
            self.pass_fail = False
            self.marginal  = False


@dataclass
class I2CMeasurements:
    mode: str = "standard"
    mode_label: str = ""
    vdd: float = 3.3
    tolerance_pct: float = 0.0
    results: Dict[str, MeasResult] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Analyser
# ---------------------------------------------------------------------------

class I2CAnalyzer:
    """
    High-level I2C measurement controller.

    Runs both SCPI-based measurements (fast, uses hardware accelerators)
    and waveform-math measurements (setup / hold time, bus-free time).
    """

    # Invalid / over-range sentinel returned by DSOX SCPI measurements
    _INVALID = 9.99e37

    def __init__(self, scope: KeysightDSOX3000,
                 scl_ch: int = 1, sda_ch: int = 2):
        self.scope = scope
        self.scl_ch = scl_ch
        self.sda_ch = sda_ch

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run_all(self, mode: str = "standard", vdd: float = 3.3,
                tolerance_pct: float = 0.0,
                scl_wf=None,          sda_wf=None,
                data_scl_wf=None,     data_sda_wf=None,
                stop_scl_wf=None,     stop_sda_wf=None,
                start_scl_wf=None,    start_sda_wf=None,
                bus_free_scl_wf=None, bus_free_sda_wf=None) -> I2CMeasurements:
        """
        Run all I2C measurements and return results.

        Parameters
        ----------
        scl_wf / sda_wf              : Capture 1 — freq, rise/fall, tLOW, tHIGH, voltages
        data_scl_wf / data_sda_wf    : Capture 2 — tSU;DAT, tHD;DAT
        stop_scl_wf / stop_sda_wf    : Capture 3 — tSU;STO
        start_scl_wf / start_sda_wf  : Capture 4 — tHD;STA + tSU;STA (same capture)
        bus_free_scl_wf / _sda_wf    : Capture 5 — tBUF
        Each pair falls back to scl_wf/sda_wf when not supplied.
        """
        spec = I2C_SPECS.get(mode, I2C_SPECS["standard"])
        meas = I2CMeasurements(mode=mode, mode_label=spec["label"],
                               vdd=vdd, tolerance_pct=tolerance_pct)

        # --- Acquire waveforms if not already provided -------------------
        if scl_wf is None or sda_wf is None:
            try:
                self.scope.digitize([self.scl_ch, self.sda_ch])
                scl_wf = self.scope.get_waveform(self.scl_ch)
                sda_wf = self.scope.get_waveform(self.sda_ch)
            except Exception as exc:
                meas.results["acq_error"] = MeasResult(
                    name="Waveform Acquisition", value=None, unit="",
                    error=str(exc)
                )

        t = tolerance_pct

        # --- SCPI measurements (Capture 1) ------------------------------
        meas.results.update({
            "scl_freq":  self._scpi_freq(spec, t),
            "scl_rise":  self._scpi_rise(self.scl_ch, "SCL", spec, t),
            "scl_fall":  self._scpi_fall(self.scl_ch, "SCL", spec, t),
            "scl_duty":  self._scpi_duty(self.scl_ch, "SCL"),
            "sda_rise":  self._scpi_rise(self.sda_ch, "SDA", spec, t),
            "sda_fall":  self._scpi_fall(self.sda_ch, "SDA", spec, t),
        })

        # --- Voltage levels (Capture 1) ---------------------------------
        if scl_wf is not None:
            meas.results["scl_vhigh"] = self._wf_vhigh(scl_wf, "SCL", vdd, t)
            meas.results["scl_vlow"]  = self._wf_vlow(scl_wf,  "SCL", vdd, t)
        if sda_wf is not None:
            meas.results["sda_vhigh"] = self._wf_vhigh(sda_wf, "SDA", vdd, t)
            meas.results["sda_vlow"]  = self._wf_vlow(sda_wf,  "SDA", vdd, t)

        # --- tLOW, tHIGH (Capture 1) -------------------------------------
        if scl_wf is not None:
            meas.results.update(self._measure_clock_low_high(scl_wf, spec, t))

        # --- tSU;DAT and tHD;DAT (Capture 2) ----------------------------
        d_scl = data_scl_wf  if data_scl_wf  is not None else scl_wf
        d_sda = data_sda_wf  if data_sda_wf  is not None else sda_wf
        if d_scl is not None and d_sda is not None:
            meas.results.update(self._measure_data_timing(d_scl, d_sda, spec, t))

        # --- tSU;STO (Capture 3) ----------------------------------------
        s_scl = stop_scl_wf  if stop_scl_wf  is not None else scl_wf
        s_sda = stop_sda_wf  if stop_sda_wf  is not None else sda_wf
        if s_scl is not None and s_sda is not None:
            meas.results.update(self._measure_stop_timing(s_scl, s_sda, spec, t))

        # --- tHD;STA (Capture 3 — triggered on SDA falling, START near centre) ------
        # Only tHD;STA is taken from Capture 3.  The trigger fires on any SDA
        # falling edge (including the initial START after bus-free), so the
        # pre-trigger region often shows bus-idle rather than data bits.
        # That makes Capture 3 unreliable for tSU;STA (requires data bits before Sr).
        a_scl = start_scl_wf if start_scl_wf is not None else scl_wf
        a_sda = start_sda_wf if start_sda_wf is not None else sda_wf
        if a_scl is not None and a_sda is not None:
            r3 = self._measure_start_timing(a_scl, a_sda, spec, t)
            if "hold_start" in r3:
                meas.results["hold_start"] = r3["hold_start"]
            # Keep tSU;STA from Capture 3 only as a last-resort placeholder;
            # it will be overwritten below if Capture 4 finds a better result.
            if "setup_start_su" in r3:
                meas.results["setup_start_su"] = r3["setup_start_su"]

        # --- tSU;STA primary: Capture 4 STOP data (200 bit-period window) ---------
        # The wide STOP capture reliably contains repeated START (Sr) conditions.
        # Cursor timestamps reference the STOP capture's time axis so the
        # annotation is visible when the user views Capture 4.
        if s_scl is not None and s_sda is not None:
            r4 = self._measure_start_timing(s_scl, s_sda, spec, t)
            su4 = r4.get("setup_start_su")
            if su4 is not None and su4.value is not None:
                meas.results["setup_start_su"] = su4   # overwrite Capture 3 result

        # --- tBUF (Capture 5) -------------------------------------------
        bf_scl = bus_free_scl_wf if bus_free_scl_wf is not None else scl_wf
        bf_sda = bus_free_sda_wf if bus_free_sda_wf is not None else sda_wf
        if bf_scl is not None and bf_sda is not None:
            meas.results.update(self._measure_bus_free(bf_scl, bf_sda, spec, t))

        return meas

    # ------------------------------------------------------------------
    # Live re-evaluation — no new scope communication needed
    # ------------------------------------------------------------------

    @staticmethod
    def reapply_specs(meas: I2CMeasurements,
                      mode: str, vdd: float,
                      tolerance_pct: float = 0.0) -> I2CMeasurements:
        """
        Update spec limits and re-evaluate PASS/FAIL on an existing
        I2CMeasurements without re-running any scope measurements.

        Call this whenever the user changes Mode or VDD in the UI.
        """
        spec = I2C_SPECS.get(mode, I2C_SPECS["standard"])
        meas.mode          = mode
        meas.mode_label    = spec["label"]
        meas.vdd           = vdd
        meas.tolerance_pct = tolerance_pct

        # Map of result key → (new limit, spec_type)
        # VDD-dependent voltage limits follow UM10204 §3.1:
        #   VIH min = 0.7 × VDD,   VIL max = 0.3 × VDD
        spec_map: dict[str, tuple[float, str]] = {
            "scl_freq":    (spec["freq_max_hz"],          "max"),
            "scl_vhigh":   (0.7 * vdd,                    "min"),
            "scl_vlow":    (0.3 * vdd,                    "max"),
            "scl_rise":    (spec["rise_time_max_s"],       "max"),
            "scl_fall":    (spec["fall_time_max_s"],       "max"),
            "sda_vhigh":   (0.7 * vdd,                    "min"),
            "sda_vlow":    (0.3 * vdd,                    "max"),
            "sda_rise":    (spec["rise_time_max_s"],       "max"),
            "sda_fall":    (spec["fall_time_max_s"],       "max"),
            "t_low":       (spec["t_low_min_s"],           "min"),
            "t_high":      (spec["t_high_min_s"],          "min"),
            "setup_data":  (spec["setup_data_min_s"],      "min"),
            "hold_data":   (spec["hold_data_min_s"],       "min"),
            "setup_start_su": (spec["setup_start_su_min_s"], "min"),
            "hold_start":  (spec["hold_start_min_s"],      "min"),
            "setup_stop":  (spec["setup_stop_min_s"],      "min"),
            "bus_free":    (spec["bus_free_min_s"],        "min"),
        }

        for key, result in meas.results.items():
            if key in spec_map:
                result.spec_limit = spec_map[key][0]
                result.spec_type  = spec_map[key][1]
                result.evaluate(tolerance_pct)
            # Keys not in spec_map (e.g. duty cycle) keep pass_fail = None

        return meas

    # ------------------------------------------------------------------
    # SCPI measurement helpers
    # ------------------------------------------------------------------

    def _safe(self, fn, *args) -> Optional[float]:
        """Call fn(*args); return None on exception or invalid result."""
        try:
            v = fn(*args)
            return None if abs(v) > 9e36 else v
        except Exception:
            return None

    def _scpi_freq(self, spec, tol: float = 0.0) -> MeasResult:
        v = self._safe(self.scope.measure_frequency, self.scl_ch)
        r = MeasResult(
            name="SCL Frequency", value=v, unit="Hz",
            spec_limit=spec["freq_max_hz"], spec_type="max",
            error=None if v is not None else "Measurement returned invalid"
        )
        r.evaluate(tol)
        return r

    def _wf_vhigh(self, wf: WaveformData, label: str,
                  vdd: float = 3.3, tol: float = 0.0) -> MeasResult:
        """
        Logic-high voltage estimated from waveform data.

        Uses the 95th percentile of the voltage array — the same approach
        the scope uses internally for its histogram-based VHIGh measurement,
        but computed on the single downloaded frame so it works reliably after
        a :DIGitize (single-shot capture).
        """
        try:
            v = float(np.percentile(wf.voltage_array, 95))
        except Exception as exc:
            return MeasResult(name=f"{label} V_HIGH", value=None, unit="V",
                              spec_limit=0.7 * vdd, spec_type="min", error=str(exc))
        r = MeasResult(
            name=f"{label} V_HIGH", value=v, unit="V",
            spec_limit=0.7 * vdd, spec_type="min",   # VIH min = 0.7 × VDD  (UM10204)
        )
        r.evaluate(tol)
        return r

    def _wf_vlow(self, wf: WaveformData, label: str,
                 vdd: float = 3.3, tol: float = 0.0) -> MeasResult:
        """
        Logic-low voltage estimated from waveform data.

        Uses the 5th percentile of the voltage array.
        """
        try:
            v = float(np.percentile(wf.voltage_array, 5))
        except Exception as exc:
            return MeasResult(name=f"{label} V_LOW", value=None, unit="V",
                              spec_limit=0.3 * vdd, spec_type="max", error=str(exc))
        r = MeasResult(
            name=f"{label} V_LOW", value=v, unit="V",
            spec_limit=0.3 * vdd, spec_type="max",   # VIL max = 0.3 × VDD  (UM10204)
        )
        r.evaluate(tol)
        return r

    def _scpi_rise(self, ch: int, label: str, spec, tol: float = 0.0) -> MeasResult:
        v = self._safe(self.scope.measure_rise_time, ch)
        r = MeasResult(
            name=f"{label} Rise Time", value=v, unit="s",
            spec_limit=spec["rise_time_max_s"], spec_type="max",
            error=None if v is not None else "Measurement returned invalid"
        )
        r.evaluate(tol)
        return r

    def _scpi_fall(self, ch: int, label: str, spec, tol: float = 0.0) -> MeasResult:
        v = self._safe(self.scope.measure_fall_time, ch)
        r = MeasResult(
            name=f"{label} Fall Time", value=v, unit="s",
            spec_limit=spec["fall_time_max_s"], spec_type="max",
            error=None if v is not None else "Measurement returned invalid"
        )
        r.evaluate(tol)
        return r

    def _scpi_duty(self, ch: int, label: str) -> MeasResult:
        v = self._safe(self.scope.measure_duty_cycle, ch)
        return MeasResult(name=f"{label} Duty Cycle", value=v, unit="%")

    # ------------------------------------------------------------------
    # Waveform-math helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _edges(scl: WaveformData, sda: WaveformData):
        """Compute threshold-based edge index arrays from a waveform pair."""
        scl_thr = (np.percentile(scl.voltage_array, 90) +
                   np.percentile(scl.voltage_array, 10)) / 2.0
        sda_thr = (np.percentile(sda.voltage_array, 90) +
                   np.percentile(sda.voltage_array, 10)) / 2.0
        scl_dig  = (scl.voltage_array > scl_thr).astype(np.int8)
        sda_dig  = (sda.voltage_array > sda_thr).astype(np.int8)
        diff_scl = np.diff(scl_dig)
        diff_sda = np.diff(sda_dig)
        return (
            scl_dig, sda_dig, diff_scl, diff_sda,
            np.where(diff_scl ==  1)[0],   # scl_rising
            np.where(diff_scl == -1)[0],   # scl_falling
            np.where(diff_sda != 0)[0],    # sda_any
            float(scl.x_increment),        # dt  (seconds/sample)
        )

    def _measure_data_timing(self, scl: WaveformData, sda: WaveformData,
                              spec: dict, tol: float = 0.0) -> dict:
        """
        Capture 2 — tSU;DAT and tHD;DAT from a data-phase window.

        tSU;DAT : SDA transition → next SCL rising edge  (minimum over window)
        tHD;DAT : SCL falling edge → next SDA transition (minimum over window)
        """
        results: dict[str, MeasResult] = {}
        try:
            _, _, _, _, scl_rising, scl_falling, sda_any, dt = self._edges(scl, sda)

            # tSU;DAT
            items = []
            for si in sda_any:
                future = scl_rising[scl_rising > si]
                if future.size:
                    delta = (future[0] - si) * dt
                    if 0 < delta < 10 * _US:
                        items.append((delta, int(si), int(future[0])))
            if items:
                val, i0, i1 = min(items)
                r = MeasResult(
                    name="Setup Time tSU;DAT", value=val, unit="s",
                    spec_limit=spec["setup_data_min_s"], spec_type="min",
                    cursor_t0=float(scl.time_array[i0]),
                    cursor_t1=float(scl.time_array[i1]),
                    cursor_color="#FFD700",
                )
                r.evaluate(tol)
            else:
                r = MeasResult(name="Setup Time tSU;DAT", value=None, unit="s",
                               error="Insufficient transitions in capture window")
            results["setup_data"] = r

            # tHD;DAT
            items = []
            for fi in scl_falling:
                future = sda_any[sda_any > fi]
                if future.size:
                    delta = (future[0] - fi) * dt
                    if 0 < delta < 10 * _US:
                        items.append((delta, int(fi), int(future[0])))
            if items:
                val, i0, i1 = min(items)
                r = MeasResult(
                    name="Hold Time tHD;DAT", value=val, unit="s",
                    spec_limit=spec["hold_data_min_s"], spec_type="min",
                    cursor_t0=float(scl.time_array[i0]),
                    cursor_t1=float(scl.time_array[i1]),
                    cursor_color="#00E676",
                )
                r.evaluate(tol)
            else:
                r = MeasResult(name="Hold Time tHD;DAT", value=None, unit="s",
                               error="Insufficient transitions in capture window")
            results["hold_data"] = r

        except Exception as exc:
            for key, name in [("setup_data", "Setup Time tSU;DAT"),
                               ("hold_data",  "Hold Time tHD;DAT")]:
                if key not in results:
                    results[key] = MeasResult(name=name, value=None,
                                              unit="s", error=str(exc))
        return results

    def _measure_stop_timing(self, scl: WaveformData, sda: WaveformData,
                              spec: dict, tol: float = 0.0) -> dict:
        """
        Capture 3 — tSU;STO (STOP setup time).

        STOP detection strategy:
          During a normal data phase, SCL pulses HIGH for approximately one
          bit period.  After a STOP condition the bus goes idle, so SCL stays
          HIGH for much longer.  We find every SCL HIGH window, compute the
          median normal HIGH duration, then flag any window that is > 2× that
          median as a STOP / bus-idle period.  The first SDA rising edge inside
          such a window is the STOP event.

          tSU;STO = time from that SCL rising edge → SDA rising edge (STOP).
        """
        results: dict[str, MeasResult] = {}
        try:
            _, _, _, diff_sda, scl_rising, scl_falling, _, dt = self._edges(scl, sda)
            sda_rising = np.where(diff_sda == 1)[0]

            if scl_rising.size == 0:
                results["setup_stop"] = MeasResult(
                    name="Setup Time tSU;STO", value=None, unit="s",
                    error="No SCL rising edges in capture window")
                return results

            # --- Measure every SCL HIGH pulse width (in samples) ----------
            high_durations = []
            for ri in scl_rising:
                future_fall = scl_falling[scl_falling > ri]
                if future_fall.size:
                    high_durations.append(int(future_fall[0]) - int(ri))

            if not high_durations:
                results["setup_stop"] = MeasResult(
                    name="Setup Time tSU;STO", value=None, unit="s",
                    error="Could not measure SCL HIGH durations")
                return results

            # Median HIGH duration ≈ normal data-phase pulse width
            median_high   = float(np.median(high_durations))
            stop_threshold = 2.0 * median_high  # > 2× normal → bus idle / STOP

            # --- Find STOP: extended SCL HIGH + SDA rising within it ------
            items = []
            for ri in scl_rising:
                future_fall = scl_falling[scl_falling > ri]
                # If no next falling edge, SCL stays HIGH to end of capture
                end_idx = int(future_fall[0]) if future_fall.size \
                          else len(scl.voltage_array) - 1

                if (end_idx - ri) < stop_threshold:
                    continue    # normal data-phase pulse — skip

                # First SDA rising edge within this extended-HIGH window = STOP
                candidates = sda_rising[(sda_rising > ri) & (sda_rising < end_idx)]
                if candidates.size:
                    si    = int(candidates[0])
                    delta = (si - ri) * dt
                    if 0 < delta < 100 * _US:
                        items.append((delta, int(ri), si))

            if items:
                val, i0, i1 = min(items)
                r = MeasResult(
                    name="Setup Time tSU;STO", value=val, unit="s",
                    spec_limit=spec["setup_stop_min_s"], spec_type="min",
                    cursor_t0=float(scl.time_array[i0]),
                    cursor_t1=float(scl.time_array[i1]),
                    cursor_color="#FF7043",
                )
                r.evaluate(tol)
            else:
                r = MeasResult(
                    name="Setup Time tSU;STO", value=None, unit="s",
                    error="No STOP condition found "
                          "(no SCL HIGH > 2× bit-period with SDA rising)")
            results["setup_stop"] = r

        except Exception as exc:
            results["setup_stop"] = MeasResult(name="Setup Time tSU;STO",
                                               value=None, unit="s", error=str(exc))
        return results

    def _measure_start_timing(self, scl: WaveformData, sda: WaveformData,
                               spec: dict, tol: float = 0.0) -> dict:
        """
        Capture 4 — tHD;STA and tSU;STA from one window triggered on SDA falling.

        START condition: SDA falls while SCL is HIGH.
          tHD;STA = SDA falling (START) → next SCL falling edge  (forward)
          tSU;STA = last SCL rising edge → SDA falling (START)   (backward,
                    SCL must remain HIGH throughout the interval)

        Both measurements share the same START event, so a single capture with
        the trigger at centre gives adequate pre- and post-trigger room for both.
        """
        results: dict[str, MeasResult] = {}
        try:
            scl_dig, _, _, diff_sda, scl_rising, scl_falling, sda_any, dt = \
                self._edges(scl, sda)

            # Collect all START events: SDA↓ while SCL HIGH
            start_events: list[int] = [
                int(si) for si in sda_any
                if diff_sda[int(si)] == -1 and scl_dig[int(si)] == 1
            ]

            if not start_events:
                for key, name in [("hold_start",    "Hold Time tHD;STA"),
                                   ("setup_start_su","Setup Time tSU;STA")]:
                    results[key] = MeasResult(name=name, value=None, unit="s",
                                              error="No START condition found in capture window")
                return results

            # --- tHD;STA: SDA falling → next SCL falling -------------------
            hd_items: list[tuple[float, int, int]] = []
            for si in start_events:
                future = scl_falling[scl_falling > si]
                if future.size:
                    delta = (future[0] - si) * dt
                    if 0 < delta < 100 * _US:
                        hd_items.append((delta, si, int(future[0])))

            if hd_items:
                val, i0, i1 = min(hd_items)
                r_hd = MeasResult(
                    name="Hold Time tHD;STA", value=val, unit="s",
                    spec_limit=spec["hold_start_min_s"], spec_type="min",
                    cursor_t0=float(scl.time_array[i0]),
                    cursor_t1=float(scl.time_array[i1]),
                    cursor_color="#CE93D8",
                )
                r_hd.evaluate(tol)
            else:
                r_hd = MeasResult(name="Hold Time tHD;STA", value=None, unit="s",
                                  error="No SCL falling edge after START in capture window")
            results["hold_start"] = r_hd

            # --- tSU;STA: last SCL rising → SDA falling --------------------
            su_items: list[tuple[float, int, int]] = []
            for si in start_events:
                prior = scl_rising[scl_rising < si]
                if not prior.size:
                    continue
                # scl_rising[i] is the last LOW sample before the rising edge;
                # SCL is actually HIGH starting at ri+1.
                ri_edge = int(prior[-1]) + 1   # first HIGH sample
                if ri_edge >= si:
                    continue
                delta = (si - ri_edge) * dt
                if 0 < delta < 100 * _US:
                    # Confirm SCL stays HIGH from ri_edge to SDA fall
                    if np.all(scl_dig[ri_edge:si] == 1):
                        su_items.append((delta, ri_edge, si))

            if su_items:
                val, i0, i1 = min(su_items)
                r_su = MeasResult(
                    name="Setup Time tSU;STA", value=val, unit="s",
                    spec_limit=spec["setup_start_su_min_s"], spec_type="min",
                    cursor_t0=float(scl.time_array[i0]),
                    cursor_t1=float(scl.time_array[i1]),
                    cursor_color="#F48FB1",
                )
                r_su.evaluate(tol)
            else:
                r_su = MeasResult(name="Setup Time tSU;STA", value=None, unit="s",
                                  error="No SCL rising edge before START in pre-trigger window")
            results["setup_start_su"] = r_su

        except Exception as exc:
            for key, name in [("hold_start",    "Hold Time tHD;STA"),
                               ("setup_start_su","Setup Time tSU;STA")]:
                if key not in results:
                    results[key] = MeasResult(name=name, value=None,
                                              unit="s", error=str(exc))
        return results

    def _measure_clock_low_high(self, scl: WaveformData,
                                 spec: dict, tol: float = 0.0) -> dict:
        """
        Capture 1 — tLOW and tHIGH from the general waveform capture.

        tLOW  : minimum SCL LOW period  (SCL falling → next SCL rising).
        tHIGH : minimum SCL HIGH period (SCL rising  → next SCL falling),
                measured only on interior pulses (excludes the extended HIGH
                window at end-of-frame that includes STOP + bus-idle).
        """
        results: dict[str, MeasResult] = {}
        try:
            scl_thr = (np.percentile(scl.voltage_array, 90) +
                       np.percentile(scl.voltage_array, 10)) / 2.0
            scl_dig  = (scl.voltage_array > scl_thr).astype(np.int8)
            diff_scl = np.diff(scl_dig)
            scl_rising  = np.where(diff_scl ==  1)[0]
            scl_falling = np.where(diff_scl == -1)[0]
            dt = float(scl.x_increment)

            # tLOW: SCL falling → next SCL rising
            low_items: list[tuple[float, int, int]] = []
            for fi in scl_falling:
                future = scl_rising[scl_rising > fi]
                if future.size:
                    delta = (future[0] - fi) * dt
                    if 0 < delta < 20 * _US:
                        low_items.append((delta, int(fi), int(future[0])))

            if low_items:
                val, i0, i1 = min(low_items)
                r_low = MeasResult(
                    name="SCL LOW Period tLOW", value=val, unit="s",
                    spec_limit=spec["t_low_min_s"], spec_type="min",
                    cursor_t0=float(scl.time_array[i0]),
                    cursor_t1=float(scl.time_array[i1]),
                    cursor_color="#80DEEA",
                )
                r_low.evaluate(tol)
            else:
                r_low = MeasResult(name="SCL LOW Period tLOW", value=None, unit="s",
                                   error="No complete LOW pulse found in capture window")
            results["t_low"] = r_low

            # tHIGH: SCL rising → next SCL falling
            # Exclude outliers > 3× median (bus-idle / STOP extended periods)
            high_raw: list[tuple[float, int, int]] = []
            for ri in scl_rising:
                future = scl_falling[scl_falling > ri]
                if future.size:
                    delta = (future[0] - ri) * dt
                    if 0 < delta < 20 * _US:
                        high_raw.append((delta, int(ri), int(future[0])))

            if high_raw:
                median_high = float(np.median([x[0] for x in high_raw]))
                threshold   = 3.0 * median_high
                high_items  = [(d, i0, i1) for d, i0, i1 in high_raw
                               if d <= threshold]

                if high_items:
                    val, i0, i1 = min(high_items)
                    r_high = MeasResult(
                        name="SCL HIGH Period tHIGH", value=val, unit="s",
                        spec_limit=spec["t_high_min_s"], spec_type="min",
                        cursor_t0=float(scl.time_array[i0]),
                        cursor_t1=float(scl.time_array[i1]),
                        cursor_color="#A5D6A7",
                    )
                    r_high.evaluate(tol)
                else:
                    r_high = MeasResult(
                        name="SCL HIGH Period tHIGH", value=None, unit="s",
                        error="All HIGH pulses filtered as bus-idle; check capture window")
            else:
                r_high = MeasResult(name="SCL HIGH Period tHIGH", value=None, unit="s",
                                    error="No complete HIGH pulse found in capture window")
            results["t_high"] = r_high

        except Exception as exc:
            for key, name in [("t_low",  "SCL LOW Period tLOW"),
                               ("t_high", "SCL HIGH Period tHIGH")]:
                if key not in results:
                    results[key] = MeasResult(name=name, value=None,
                                              unit="s", error=str(exc))
        return results

    def _measure_setup_start(self, scl: WaveformData, sda: WaveformData,
                              spec: dict, tol: float = 0.0) -> dict:
        """
        Capture 4 — tSU;STA (repeated START setup time).

        Triggered on SDA falling (the START event).  The pre-trigger window
        (≈25 bit periods) contains the SCL rising edge before the START.

        tSU;STA = time from SCL rising edge → SDA falling (START condition),
                  measured only when SCL remains HIGH throughout the interval.
        """
        results: dict[str, MeasResult] = {}
        try:
            scl_dig, _, _, diff_sda, scl_rising, _, sda_any, dt = self._edges(scl, sda)

            items: list[tuple[float, int, int]] = []
            for si in sda_any:
                if diff_sda[si] != -1:
                    continue                            # want SDA falling only
                if scl_dig[si] != 1:
                    continue                            # SCL must be HIGH → START

                # Last SCL rising edge before this SDA fall
                prior_rising = scl_rising[scl_rising < si]
                if not prior_rising.size:
                    continue
                ri    = int(prior_rising[-1])
                delta = (si - ri) * dt

                # Sanity bounds: tSU;STA should be 1 bit period or less
                if 0 < delta < 100 * _US:
                    # Confirm SCL stayed HIGH between ri and si (no glitch)
                    if np.all(scl_dig[ri:si] == 1):
                        items.append((delta, ri, int(si)))

            if items:
                val, i0, i1 = min(items)
                r = MeasResult(
                    name="Setup Time tSU;STA", value=val, unit="s",
                    spec_limit=spec["setup_start_su_min_s"], spec_type="min",
                    cursor_t0=float(scl.time_array[i0]),
                    cursor_t1=float(scl.time_array[i1]),
                    cursor_color="#F48FB1",
                )
                r.evaluate(tol)
            else:
                r = MeasResult(name="Setup Time tSU;STA", value=None, unit="s",
                               error="No repeated START condition found in capture window")
            results["setup_start_su"] = r

        except Exception as exc:
            results["setup_start_su"] = MeasResult(
                name="Setup Time tSU;STA", value=None, unit="s", error=str(exc))
        return results

    def _measure_bus_free(self, scl: WaveformData, sda: WaveformData,
                          spec: dict, tol: float = 0.0) -> dict:
        """
        Capture 5 — tBUF (bus free time between STOP and START).

        tBUF = time from STOP condition → next START condition, where:
          STOP  : SDA rises  while SCL is HIGH  (SDA↑ while SCL=1)
          START : SDA falls  while SCL is HIGH  (SDA↓ while SCL=1)

        All STOP→START pairs in the capture are measured; the minimum
        (worst-case) value is reported.
        """
        results: dict[str, MeasResult] = {}
        try:
            scl_thr = (np.percentile(scl.voltage_array, 90) +
                       np.percentile(scl.voltage_array, 10)) / 2.0
            sda_thr = (np.percentile(sda.voltage_array, 90) +
                       np.percentile(sda.voltage_array, 10)) / 2.0
            scl_dig = (scl.voltage_array > scl_thr).astype(np.int8)
            sda_dig = (sda.voltage_array > sda_thr).astype(np.int8)
            dt      = float(scl.x_increment)
            n       = len(scl_dig)

            diff_sda = np.diff(sda_dig)   # +1 = SDA rising,  -1 = SDA falling

            # STOP events: SDA rises (diff_sda[i]=+1) while SCL is HIGH at i+1
            # cursor starts at i+1 — first sample where both SDA and SCL are HIGH
            stop_edges = np.where(diff_sda == 1)[0]
            stop_edges = stop_edges[
                (stop_edges + 1 < n) & (scl_dig[stop_edges + 1] == 1)
            ]

            # START events: SDA falls (diff_sda[i]=-1) while SCL is HIGH at i+1
            # cursor ends at i — last sample where SDA was still HIGH before START
            start_edges = np.where(diff_sda == -1)[0]
            start_edges = start_edges[
                (start_edges + 1 < n) & (scl_dig[start_edges + 1] == 1)
            ]

            glitch_min = spec["bus_free_min_s"] * 0.05   # 5 % noise floor

            items: list[tuple[float, int, int]] = []
            for se in stop_edges:
                i0 = int(se) + 1              # first sample of bus-free period
                # First START that occurs after this STOP
                future = start_edges[start_edges > se]
                if not future.size:
                    continue
                i1    = int(future[0])        # last sample before START
                delta = (i1 - i0) * dt
                if delta > glitch_min:
                    items.append((delta, i0, i1))

            if items:
                val, i0, i1 = min(items)      # worst-case (shortest bus-free period)
                r = MeasResult(
                    name="Bus Free Time tBUF", value=val, unit="s",
                    spec_limit=spec["bus_free_min_s"], spec_type="min",
                    cursor_t0=float(scl.time_array[i0]),
                    cursor_t1=float(scl.time_array[i1]),
                    cursor_color="#FFCC80",
                )
                r.evaluate(tol)
            else:
                r = MeasResult(
                    name="Bus Free Time tBUF", value=None, unit="s",
                    error="No STOP→START sequence found "
                          "(need SDA rising while SCL HIGH, then SDA falling while SCL HIGH)")
            results["bus_free"] = r

        except Exception as exc:
            results["bus_free"] = MeasResult(
                name="Bus Free Time tBUF", value=None, unit="s", error=str(exc))
        return results
