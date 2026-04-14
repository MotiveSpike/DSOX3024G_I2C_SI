"""
Main application window for the I2C Signal Integrity Analyser.

Layout
------
Left panel  : connection, channel toggles, I2C config, measurement controls, save
Right top   : oscilloscope waveform view (matplotlib embedded in Qt)
Right bottom: measurement results table with PASS/FAIL indication
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

import matplotlib
matplotlib.use("Qt5Agg")

import numpy as np
from matplotlib.backends.backend_qt5agg import (
    FigureCanvasQTAgg,
    NavigationToolbar2QT,
)
from matplotlib.figure import Figure
from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QFont
from PyQt5.QtWidgets import (
    QCheckBox,
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from measurements.i2c_analyzer import I2CAnalyzer, I2CMeasurements, MeasResult, I2C_SPECS
from scope.keysight_dsox3000 import KeysightDSOX3000, WaveformData


# ---------------------------------------------------------------------------
# Waveform canvas
# ---------------------------------------------------------------------------

class WaveformCanvas(FigureCanvasQTAgg):
    """Matplotlib figure with two stacked axes (SCL top, SDA bottom)."""

    BG       = "#1a1a2e"
    AX_BG    = "#0f0f1a"
    CLR_SCL  = "#00e5ff"   # cyan
    CLR_SDA  = "#ff9100"   # amber
    CLR_GRID = "#1e1e3a"

    def __init__(self, parent=None):
        self.fig = Figure(figsize=(10, 5), facecolor=self.BG, tight_layout=True)
        super().__init__(self.fig)
        self.setParent(parent)

        self.ax_scl = self.fig.add_subplot(211)
        self.ax_sda = self.fig.add_subplot(212, sharex=self.ax_scl)

        self._init_axes()
        self.fig.subplots_adjust(hspace=0.35)

    def _init_axes(self):
        for ax, title, color in (
            (self.ax_scl, "CH1 – SCL", self.CLR_SCL),
            (self.ax_sda, "CH2 – SDA", self.CLR_SDA),
        ):
            ax.set_facecolor(self.AX_BG)
            ax.set_title(title, color=color, fontsize=9, fontweight="bold", pad=4)
            ax.tick_params(colors="#8888aa", labelsize=8)
            ax.set_ylabel("V", color="#8888aa", fontsize=8)
            ax.set_xlabel("µs", color="#8888aa", fontsize=8)
            for spine in ax.spines.values():
                spine.set_color("#2a2a4a")
            ax.grid(True, color=self.CLR_GRID, linestyle="--", linewidth=0.5)
            ax.set_xlim(0, 1)
            ax.set_ylim(-0.5, 4.0)

    def update_waveforms(self,
                         scl: Optional[WaveformData],
                         sda: Optional[WaveformData],
                         timing_results=None):
        self.ax_scl.cla()
        self.ax_sda.cla()
        self._init_axes()

        if scl is not None:
            t_us = scl.time_array * 1e6
            self.ax_scl.plot(t_us, scl.voltage_array,
                             color=self.CLR_SCL, linewidth=0.9)
            self.ax_scl.set_xlim(t_us[0], t_us[-1])

        if sda is not None:
            t_us = sda.time_array * 1e6
            self.ax_sda.plot(t_us, sda.voltage_array,
                             color=self.CLR_SDA, linewidth=0.9)
            self.ax_sda.set_xlim(t_us[0], t_us[-1])

        if timing_results:
            self._draw_timing_cursors(timing_results)

        self.fig.canvas.draw_idle()

    def _draw_timing_cursors(self, results):
        """Draw vertical cursor lines and span annotations for timing measurements."""
        from matplotlib.transforms import blended_transform_factory

        # y positions (axes fraction) staggered so labels don't overlap
        y_levels = [0.93, 0.75, 0.57, 0.39]
        n = 0

        for r in results:
            if r.cursor_t0 is None or r.cursor_t1 is None:
                continue

            t0  = r.cursor_t0 * 1e6        # → µs
            t1  = r.cursor_t1 * 1e6
            mid = (t0 + t1) / 2
            clr = r.cursor_color

            # Vertical dashed lines + shaded span on both axes
            for ax in (self.ax_scl, self.ax_sda):
                ax.axvline(t0, color=clr, linewidth=1.0, linestyle="--", alpha=0.75)
                ax.axvline(t1, color=clr, linewidth=1.0, linestyle="--", alpha=0.75)
                ax.axvspan(t0, t1, alpha=0.07, color=clr)

            # Text label on SCL axis using blended transform
            # (x in data coords / µs, y in axes fraction)
            trans = blended_transform_factory(
                self.ax_scl.transData, self.ax_scl.transAxes
            )
            val = r.value
            if val is not None:
                if val < 1e-6:
                    val_str = f"{val * 1e9:.0f} ns"
                elif val < 1e-3:
                    val_str = f"{val * 1e6:.2f} µs"
                else:
                    val_str = f"{val * 1e3:.2f} ms"
            else:
                val_str = "—"

            short = (r.name.replace("Setup Time ", "")
                           .replace("Hold Time ",  ""))
            y = y_levels[n % len(y_levels)]
            self.ax_scl.text(
                mid, y, f"{short}\n{val_str}",
                transform=trans,
                ha="center", va="top", fontsize=7, color=clr,
                bbox=dict(boxstyle="round,pad=0.25",
                          fc=self.AX_BG, ec=clr, alpha=0.88),
            )
            n += 1

    def show_placeholder(self, msg: str = "Connect scope and press Measure"):
        self.ax_scl.cla()
        self.ax_sda.cla()
        self._init_axes()
        kw = dict(ha="center", va="center", fontsize=10,
                  color="#4444aa", transform=self.ax_scl.transAxes)
        self.ax_scl.text(0.5, 0.5, msg, **kw)
        self.fig.canvas.draw_idle()


# ---------------------------------------------------------------------------
# Background worker thread
# ---------------------------------------------------------------------------

class MeasureWorker(QThread):
    # captures: list of (label, scl_wf, sda_wf) — one entry per digitize cycle
    done      = pyqtSignal(list, object)            # captures, measurements
    error     = pyqtSignal(str)
    progress  = pyqtSignal(str)                     # step description for status bar
    cancelled = pyqtSignal()                        # emitted when stop was requested

    RETRY_LIMIT = 3   # maximum digitize attempts per capture before giving up

    def __init__(self, scope: KeysightDSOX3000,
                 analyzer: I2CAnalyzer, mode: str,
                 vdd: float = 3.3, tolerance_pct: float = 0.0,
                 freq_khz: float = 100):
        super().__init__()
        self.scope         = scope
        self.analyzer      = analyzer
        self.mode          = mode
        self.vdd           = vdd
        self.tolerance_pct = tolerance_pct
        self.freq_khz      = freq_khz
        self._stop_flag    = False

    def request_stop(self):
        """Ask the worker to abort after the current SCPI command finishes."""
        self._stop_flag = True

    def _check_stop(self) -> bool:
        """Return True (and resume scope) if a stop was requested."""
        if self._stop_flag:
            try:
                self.scope.run()
            except Exception:
                pass
            self.cancelled.emit()
            return True
        return False

    def _digitize(self, configure_fn, label: str, step: str):
        """Configure scope, digitize, and return (scl_wf, sda_wf)."""
        scl_ch = self.analyzer.scl_ch
        sda_ch = self.analyzer.sda_ch
        self.progress.emit(f"{step}  —  {label}: configuring scope...")
        configure_fn()
        self.scope.digitize([scl_ch, sda_ch])
        self.progress.emit(f"{step}  —  {label}: downloading waveforms...")
        scl_wf = self.scope.get_waveform(scl_ch)
        sda_wf = self.scope.get_waveform(sda_ch)
        return scl_wf, sda_wf

    def _digitize_with_retry(self, configure_fn, label: str, step: str,
                              check_fn=None):
        """
        Digitize and validate up to RETRY_LIMIT times.

        check_fn(scl_wf, sda_wf) -> bool
            Return True when the capture contains the target measurement.
            If None, the first capture is always accepted.

        Returns (scl_wf, sda_wf) — the waveforms from the first successful
        attempt, or the last attempt if all RETRY_LIMIT attempts failed.
        Returns (None, None) if a stop was requested mid-capture.
        """
        scl_wf = sda_wf = None
        for attempt in range(1, self.RETRY_LIMIT + 1):
            # Append retry badge to step label after the first attempt
            if attempt > 1:
                step_lbl = f"{step}  [retry {attempt - 1}/{self.RETRY_LIMIT - 1}]"
                self.progress.emit(
                    f"{label}: attempt {attempt - 1} yielded no valid data "
                    f"— retrying ({attempt}/{self.RETRY_LIMIT})..."
                )
            else:
                step_lbl = step

            scl_wf, sda_wf = self._digitize(configure_fn, label, step_lbl)
            if self._check_stop():
                return None, None

            if check_fn is None or check_fn(scl_wf, sda_wf):
                if attempt > 1:
                    self.progress.emit(f"{label}: valid data obtained on attempt {attempt}")
                return scl_wf, sda_wf

        # All retries exhausted — return last waveforms; analysis will record error
        self.progress.emit(
            f"{label}: all {self.RETRY_LIMIT} attempts failed — "
            f"result will be marked as error"
        )
        return scl_wf, sda_wf

    def run(self):
        scl_ch = self.analyzer.scl_ch
        sda_ch = self.analyzer.sda_ch
        kw  = dict(scl_ch=scl_ch, sda_ch=sda_ch,
                   vdd=self.vdd, freq_khz=self.freq_khz)
        az  = self.analyzer
        spec = I2C_SPECS.get(self.mode, I2C_SPECS["standard"])

        # ------------------------------------------------------------------
        # Per-capture success predicates
        # Each returns True when the waveform pair contains enough signal
        # for the target measurement to succeed.
        # ------------------------------------------------------------------

        def check_c1(s, d):
            """Capture 1: SCL has ≥ 5 rising edges (clock is running)."""
            try:
                _, _, _, _, rising, _, _, _ = I2CAnalyzer._edges(s, d)
                return rising.size >= 5
            except Exception:
                return False

        def check_c2(s, d):
            """Capture 2: at least one of tSU;DAT / tHD;DAT is measurable."""
            try:
                res = az._measure_data_timing(s, d, spec)
                return any(r.value is not None for r in res.values())
            except Exception:
                return False

        def check_c3(s, d):
            """Capture 3: a START condition (SDA fall while SCL HIGH) exists."""
            try:
                scl_dig, _, _, diff_sda, _, _, sda_any, _ = I2CAnalyzer._edges(s, d)
                return any(
                    diff_sda[int(si)] == -1 and scl_dig[int(si)] == 1
                    for si in sda_any
                )
            except Exception:
                return False

        def check_c4(s, d):
            """Capture 4: a STOP condition (tSU;STO) is measurable."""
            try:
                res = az._measure_stop_timing(s, d, spec)
                return res.get("setup_stop") and res["setup_stop"].value is not None
            except Exception:
                return False

        def check_c5(s, d):
            """Capture 5: a bus-free period (both HIGH) exists."""
            try:
                res = az._measure_bus_free(s, d, spec)
                return res.get("bus_free") and res["bus_free"].value is not None
            except Exception:
                return False

        # ------------------------------------------------------------------
        # Capture sequence — each capture retries up to RETRY_LIMIT times
        # ------------------------------------------------------------------
        try:
            # Capture 1 — freq / rise / fall / tLOW / tHIGH / voltages
            scl_wf, sda_wf = self._digitize_with_retry(
                lambda: self.scope.configure_for_i2c(**kw),
                "Capture 1  Waveform", "Step 1 / 6",
                check_fn=check_c1)
            if scl_wf is None: return

            # Capture 2 — tSU;DAT, tHD;DAT
            data_scl_wf, data_sda_wf = self._digitize_with_retry(
                lambda: self.scope.configure_for_i2c_data_timing(**kw),
                "Capture 2  Data Timing", "Step 2 / 6",
                check_fn=check_c2)
            if data_scl_wf is None: return

            # Capture 3 — tHD;STA + tSU;STA
            start_scl_wf, start_sda_wf = self._digitize_with_retry(
                lambda: self.scope.configure_for_i2c_start_timing(**kw),
                "Capture 3  START Timing  (tHD;STA)", "Step 3 / 6",
                check_fn=check_c3)
            if start_scl_wf is None: return

            # Capture 4 — tSU;STO
            stop_scl_wf, stop_sda_wf = self._digitize_with_retry(
                lambda: self.scope.configure_for_i2c_stop_timing(**kw),
                "Capture 4  STOP Timing  (tSU;STO · tSU;STA)", "Step 4 / 6",
                check_fn=check_c4)
            if stop_scl_wf is None: return

            # Capture 5 — tBUF
            bus_free_scl_wf, bus_free_sda_wf = self._digitize_with_retry(
                lambda: self.scope.configure_for_i2c_bus_free_timing(**kw),
                "Capture 5  Bus Free Time  (tBUF)", "Step 5 / 6",
                check_fn=check_c5)
            if bus_free_scl_wf is None: return

            self.progress.emit("Step 6 / 6  —  Running measurements...")
            measurements = self.analyzer.run_all(
                self.mode, vdd=self.vdd, tolerance_pct=self.tolerance_pct,
                scl_wf=scl_wf,               sda_wf=sda_wf,
                data_scl_wf=data_scl_wf,     data_sda_wf=data_sda_wf,
                stop_scl_wf=stop_scl_wf,     stop_sda_wf=stop_sda_wf,
                start_scl_wf=start_scl_wf,   start_sda_wf=start_sda_wf,
                bus_free_scl_wf=bus_free_scl_wf, bus_free_sda_wf=bus_free_sda_wf,
            )
            if self._check_stop(): return

            captures = [
                ("Capture 1  —  Waveform  (tLOW · tHIGH · rise/fall)",  scl_wf,          sda_wf),
                ("Capture 2  —  Data Timing  (tSU;DAT · tHD;DAT)",       data_scl_wf,     data_sda_wf),
                ("Capture 3  —  START Timing  (tHD;STA)",                  start_scl_wf,    start_sda_wf),
                ("Capture 4  —  STOP Timing  (tSU;STO · tSU;STA)",       stop_scl_wf,     stop_sda_wf),
                ("Capture 5  —  Bus Free Time  (tBUF)",                  bus_free_scl_wf, bus_free_sda_wf),
            ]
            self.done.emit(captures, measurements)
        except Exception as exc:
            self.error.emit(str(exc))


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):

    _MODE_MAP = {0: "standard", 1: "fast", 2: "fast_plus", 3: "ultra_fast"}
    _FREQ_MAP = {0: 100, 1: 400, 2: 1000, 3: 5000}

    def __init__(self):
        super().__init__()
        self.scope:    Optional[KeysightDSOX3000] = None
        self.analyzer: Optional[I2CAnalyzer]      = None
        self.worker:   Optional[MeasureWorker]    = None

        self._captures:  list                      = []   # [(label, scl_wf, sda_wf), ...]
        self._cap_idx:   int                       = 0
        self._last_meas: Optional[I2CMeasurements] = None

        self._auto_timer = QTimer(self)
        self._auto_timer.timeout.connect(self._start_measurement)

        self.setWindowTitle("I2C Signal Integrity Analyser  –  Keysight DSOX3000")
        self.setMinimumSize(1400, 850)
        self._build_ui()
        self._apply_theme()
        self.canvas.show_placeholder()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        root_layout = QHBoxLayout(root)
        root_layout.setContentsMargins(6, 6, 6, 6)
        root_layout.setSpacing(8)

        root_layout.addWidget(self._build_left_panel(), stretch=0)

        splitter = QSplitter(Qt.Vertical)
        splitter.addWidget(self._build_waveform_panel())
        splitter.addWidget(self._build_results_panel())
        splitter.setSizes([560, 280])
        root_layout.addWidget(splitter, stretch=1)

        self._status = QStatusBar()
        self.setStatusBar(self._status)
        self._status.showMessage("Not connected")

        # Indeterminate progress bar — shown only while a measurement runs
        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 0)          # marquee / indeterminate
        self._progress_bar.setFixedWidth(180)
        self._progress_bar.setFixedHeight(14)
        self._progress_bar.setTextVisible(False)
        self._progress_bar.setVisible(False)
        self._progress_bar.setStyleSheet("""
            QProgressBar {
                border: 1px solid #2a2a50;
                border-radius: 3px;
                background: #0e0e1c;
            }
            QProgressBar::chunk {
                background: qlineargradient(
                    x1:0, y1:0, x2:1, y2:0,
                    stop:0 #1a5c9a, stop:1 #00e5ff);
                border-radius: 3px;
            }
        """)
        self._status.addPermanentWidget(self._progress_bar)

    # --- Left control panel -------------------------------------------

    def _build_left_panel(self) -> QWidget:
        panel = QWidget()
        panel.setFixedWidth(270)
        layout = QVBoxLayout(panel)
        layout.setSpacing(8)
        layout.setContentsMargins(0, 0, 0, 0)

        layout.addWidget(self._grp_connection())
        layout.addWidget(self._grp_channels())
        layout.addWidget(self._grp_i2c_config())
        layout.addWidget(self._grp_measurement())
        layout.addWidget(self._grp_dut())
        layout.addWidget(self._grp_save())
        layout.addStretch()
        return panel

    def _grp_connection(self) -> QGroupBox:
        grp = QGroupBox("Connection")
        lay = QVBoxLayout(grp)

        lay.addWidget(QLabel("VISA Address:"))
        self._visa_combo = QComboBox()
        self._visa_combo.setEditable(True)
        self._visa_combo.setPlaceholderText("e.g. USB0::0x0957::0x17A6::…::INSTR")
        lay.addWidget(self._visa_combo)

        scan_btn = QPushButton("Scan Devices")
        scan_btn.clicked.connect(self._scan_devices)
        lay.addWidget(scan_btn)

        self._connect_btn = QPushButton("Connect")
        self._connect_btn.setObjectName("connect_btn")
        self._connect_btn.clicked.connect(self._toggle_connection)
        lay.addWidget(self._connect_btn)

        self._idn_lbl = QLabel("")
        self._idn_lbl.setWordWrap(True)
        self._idn_lbl.setObjectName("idn_label")
        lay.addWidget(self._idn_lbl)
        return grp

    def _grp_channels(self) -> QGroupBox:
        grp = QGroupBox("Channel Display")
        lay = QVBoxLayout(grp)
        self._ch_checks: dict[int, QCheckBox] = {}
        labels = {1: "CH1 – SCL", 2: "CH2 – SDA",
                  3: "CH3", 4: "CH4"}
        defaults = {1: True, 2: True, 3: False, 4: False}
        for ch, lbl in labels.items():
            cb = QCheckBox(lbl)
            cb.setChecked(defaults[ch])
            cb.stateChanged.connect(lambda state, c=ch: self._set_channel(c, state))
            self._ch_checks[ch] = cb
            lay.addWidget(cb)
        return grp

    def _grp_i2c_config(self) -> QGroupBox:
        grp = QGroupBox("I2C Configuration")
        lay = QVBoxLayout(grp)

        lay.addWidget(QLabel("Mode:"))
        self._mode_combo = QComboBox()
        self._mode_combo.addItems([
            "Standard Mode  (100 kHz)",
            "Fast Mode  (400 kHz)",
            "Fast-Mode Plus  (1 MHz)",
            "Ultra Fast-Mode  (5 MHz)",
        ])
        self._mode_combo.currentIndexChanged.connect(self._on_criteria_changed)
        lay.addWidget(self._mode_combo)

        lay.addWidget(QLabel("Supply voltage VDD (V):"))
        self._vdd_spin = QDoubleSpinBox()
        self._vdd_spin.setRange(1.0, 5.5)
        self._vdd_spin.setValue(3.3)
        self._vdd_spin.setSingleStep(0.1)
        self._vdd_spin.setDecimals(2)
        self._vdd_spin.valueChanged.connect(self._on_criteria_changed)
        lay.addWidget(self._vdd_spin)

        auto_cfg_btn = QPushButton("Auto Configure Scope")
        auto_cfg_btn.clicked.connect(self._auto_configure)
        lay.addWidget(auto_cfg_btn)

        autoscale_btn = QPushButton("Auto Scale")
        autoscale_btn.clicked.connect(self._autoscale)
        lay.addWidget(autoscale_btn)
        return grp

    def _grp_measurement(self) -> QGroupBox:
        grp = QGroupBox("Measurement")
        lay = QVBoxLayout(grp)

        self._measure_btn = QPushButton("▶  Measure Now")
        self._measure_btn.setObjectName("measure_btn")
        self._measure_btn.clicked.connect(self._start_measurement)
        lay.addWidget(self._measure_btn)

        self._stop_btn = QPushButton("⏹  Stop")
        self._stop_btn.setObjectName("stop_btn")
        self._stop_btn.setEnabled(False)
        self._stop_btn.clicked.connect(self._stop_measurement)
        lay.addWidget(self._stop_btn)

        # Tolerance band
        tol_row = QHBoxLayout()
        tol_row.addWidget(QLabel("Tolerance:"))
        self._tol_spin = QSpinBox()
        self._tol_spin.setRange(0, 20)
        self._tol_spin.setValue(5)
        self._tol_spin.setSuffix(" %")
        self._tol_spin.setFixedWidth(65)
        self._tol_spin.setToolTip(
            "Results within this % of the spec limit are shown as WARN\n"
            "instead of FAIL — useful for borderline measurements."
        )
        self._tol_spin.valueChanged.connect(self._on_criteria_changed)
        tol_row.addWidget(self._tol_spin)
        lay.addLayout(tol_row)

        row = QHBoxLayout()
        self._auto_chk = QCheckBox("Auto-refresh every")
        self._auto_chk.stateChanged.connect(self._toggle_auto)
        row.addWidget(self._auto_chk)
        self._interval_spin = QSpinBox()
        self._interval_spin.setRange(1, 60)
        self._interval_spin.setValue(3)
        self._interval_spin.setSuffix(" s")
        self._interval_spin.setFixedWidth(65)
        row.addWidget(self._interval_spin)
        lay.addLayout(row)
        return grp

    def _grp_dut(self) -> QGroupBox:
        grp = QGroupBox("Device Under Test")
        lay = QVBoxLayout(grp)
        for label, attr in (
            ("Device Name:", "_dut_name_edit"),
            ("Revision:",    "_dut_rev_edit"),
            ("Operator:",    "_dut_op_edit"),
        ):
            row = QHBoxLayout()
            lbl = QLabel(label)
            lbl.setFixedWidth(70)
            edit = QLineEdit()
            edit.setPlaceholderText("—")
            setattr(self, attr, edit)
            row.addWidget(lbl)
            row.addWidget(edit)
            lay.addLayout(row)
        return grp

    def _grp_save(self) -> QGroupBox:
        grp = QGroupBox("Save")
        lay = QVBoxLayout(grp)

        btn = QPushButton("Generate PDF Report")
        btn.clicked.connect(self._generate_pdf_report)
        lay.addWidget(btn)
        return grp

    # --- Right panels -------------------------------------------------

    def _build_waveform_panel(self) -> QWidget:
        grp = QGroupBox("Waveform Display")
        lay = QVBoxLayout(grp)

        # Canvas first so zoom buttons can reference it
        self.canvas  = WaveformCanvas()
        self.toolbar = NavigationToolbar2QT(self.canvas, self)

        # --- Capture navigation + zoom bar ---
        nav = QHBoxLayout()

        self._cap_prev_btn = QPushButton("◀")
        self._cap_next_btn = QPushButton("▶")
        self._cap_label    = QLabel("—")
        for btn in (self._cap_prev_btn, self._cap_next_btn):
            btn.setFixedWidth(32)
            btn.setEnabled(False)
        self._cap_label.setAlignment(Qt.AlignCenter)
        self._cap_prev_btn.clicked.connect(self._show_prev_capture)
        self._cap_next_btn.clicked.connect(self._show_next_capture)

        nav.addWidget(self._cap_prev_btn)
        nav.addWidget(self._cap_label, stretch=1)
        nav.addWidget(self._cap_next_btn)
        lay.addLayout(nav)

        lay.addWidget(self.toolbar)
        lay.addWidget(self.canvas)
        return grp

    def _build_results_panel(self) -> QWidget:
        grp = QGroupBox("Measurement Results")
        lay = QVBoxLayout(grp)
        self._table = QTableWidget()
        self._table.setColumnCount(4)
        self._table.setHorizontalHeaderLabels(
            ["Parameter", "Measured", "Spec Limit", "Result"]
        )
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.setAlternatingRowColors(True)
        self._table.setEditTriggers(QTableWidget.NoEditTriggers)
        self._table.verticalHeader().setVisible(False)
        for col, w in enumerate([220, 120, 120, 80]):
            self._table.setColumnWidth(col, w)
        lay.addWidget(self._table)
        return grp

    # ------------------------------------------------------------------
    # Theme
    # ------------------------------------------------------------------

    def _apply_theme(self):
        self.setStyleSheet("""
            QMainWindow, QWidget {
                background-color: #12121e;
                color: #d0d0e8;
                font-family: "Segoe UI", sans-serif;
                font-size: 10pt;
            }
            QGroupBox {
                border: 1px solid #2a2a50;
                border-radius: 5px;
                margin-top: 10px;
                padding-top: 6px;
                font-weight: bold;
                color: #8888cc;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 4px;
            }
            QPushButton {
                background-color: #1e3a6e;
                color: #cce0ff;
                border: 1px solid #2a4a8e;
                border-radius: 4px;
                padding: 5px 10px;
                font-weight: bold;
            }
            QPushButton:hover  { background-color: #2a509a; }
            QPushButton:pressed{ background-color: #142848; }
            QPushButton#measure_btn {
                background-color: #0d5c2e;
                color: #aaffcc;
                border: 1px solid #1a8c4a;
                font-size: 11pt;
                padding: 7px;
            }
            QPushButton#measure_btn:hover    { background-color: #0f7a3c; }
            QPushButton#measure_btn:disabled { background-color: #1a2a20; color: #556655; }
            QPushButton#stop_btn {
                background-color: #5c1a1a;
                color: #ffaaaa;
                border: 1px solid #8c2a2a;
                font-size: 11pt;
                padding: 7px;
            }
            QPushButton#stop_btn:hover   { background-color: #7a2020; }
            QPushButton#stop_btn:disabled { background-color: #1a1212; color: #554444; }
            QPushButton#connect_btn[connected="true"] {
                background-color: #6e1e1e;
                border-color: #aa3333;
            }
            QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {
                background-color: #1a1a30;
                border: 1px solid #2a2a50;
                border-radius: 3px;
                padding: 3px 6px;
                color: #d0d0e8;
            }
            QComboBox::drop-down { border: none; }
            QTableWidget {
                background-color: #0e0e1c;
                alternate-background-color: #121220;
                gridline-color: #1e1e36;
                border: 1px solid #2a2a50;
            }
            QHeaderView::section {
                background-color: #1a1a30;
                border: 1px solid #2a2a50;
                padding: 5px;
                font-weight: bold;
                color: #8888cc;
            }
            QStatusBar { background-color: #0a0a16; color: #666688; }
            QLabel#idn_label { color: #555577; font-size: 8pt; }
        """)

    # ------------------------------------------------------------------
    # Slot implementations
    # ------------------------------------------------------------------

    # --- Connection ---------------------------------------------------

    def _scan_devices(self):
        try:
            resources, backend = KeysightDSOX3000.list_resources()
            self._visa_combo.clear()
            self._visa_combo.addItems(resources)

            if resources:
                # Explicitly set the text field to the first found address
                # (editable QComboBox doesn't always update the line edit automatically)
                self._visa_combo.setCurrentIndex(0)
                self._visa_combo.setEditText(resources[0])
                self._status.showMessage(
                    f"Found {len(resources)} resource(s)  –  backend: {backend}"
                )
            else:
                QMessageBox.warning(
                    self,
                    "No Devices Found",
                    "VISA backend loaded successfully but no instruments were detected.\n\n"
                    f"Backend: {backend}\n\n"
                    "Please check:\n"
                    "  • USB cable is firmly connected\n"
                    "  • Oscilloscope is powered on\n"
                    "  • Keysight Connection Expert shows the device\n\n"
                    "Then click Scan Devices again.",
                )
                self._status.showMessage(f"No devices found  –  backend: {backend}")
        except Exception as exc:
            QMessageBox.critical(
                self,
                "VISA Error",
                f"Could not load any VISA backend.\n\n"
                f"Error: {exc}\n\n"
                "Tried all known Keysight and NI-VISA DLL paths.\n\n"
                "Please run the diagnostic script for details:\n"
                "    python diagnose_visa.py\n\n"
                "Then install Keysight IO Libraries Suite:\n"
                "https://www.keysight.com/find/iosuite"
            )

    def _toggle_connection(self):
        if self.scope is None:
            self._connect()
        else:
            self._disconnect()

    def _connect(self):
        addr = self._visa_combo.currentText().strip()
        if not addr:
            QMessageBox.warning(self, "Missing Address",
                                "Enter or select a VISA address first.")
            return
        try:
            self.scope    = KeysightDSOX3000(addr)
            idn           = self.scope.connect()
            self.analyzer = I2CAnalyzer(self.scope, scl_ch=1, sda_ch=2)
            self._idn_lbl.setText(idn)
            self._connect_btn.setText("Disconnect")
            self._connect_btn.setProperty("connected", "true")
            self._connect_btn.style().unpolish(self._connect_btn)
            self._connect_btn.style().polish(self._connect_btn)
            self._status.showMessage(f"Connected  –  {idn}")
        except Exception as exc:
            self.scope = self.analyzer = None
            QMessageBox.critical(self, "Connection Error", str(exc))

    def _disconnect(self):
        self._auto_timer.stop()
        self._auto_chk.setChecked(False)
        if self.scope:
            try:
                self.scope.disconnect()
            except Exception:
                pass
        self.scope = self.analyzer = None
        self._idn_lbl.setText("")
        self._connect_btn.setText("Connect")
        self._connect_btn.setProperty("connected", "false")
        self._connect_btn.style().unpolish(self._connect_btn)
        self._connect_btn.style().polish(self._connect_btn)
        self._status.showMessage("Disconnected")

    # --- Channel toggles ---------------------------------------------

    def _set_channel(self, ch: int, state: int):
        if self.scope is None:
            return
        try:
            self.scope.set_channel_display(ch, bool(state))
        except Exception as exc:
            self._status.showMessage(f"Channel error: {exc}")

    # --- Scope config -------------------------------------------------

    def _auto_configure(self):
        if not self._require_connection():
            return
        freq_khz = self._FREQ_MAP[self._mode_combo.currentIndex()]
        vdd      = self._vdd_spin.value()
        try:
            self.scope.configure_for_i2c(freq_khz=freq_khz, vdd=vdd)
            self._status.showMessage("Scope configured for I2C")
        except Exception as exc:
            QMessageBox.critical(self, "Configure Error", str(exc))

    def _autoscale(self):
        if not self._require_connection():
            return
        self._status.showMessage("Auto-scaling…")
        try:
            self.scope.auto_scale()
            self._status.showMessage("Auto-scale complete")
        except Exception as exc:
            QMessageBox.critical(self, "Autoscale Error", str(exc))

    # --- Measurement --------------------------------------------------

    def _toggle_auto(self, state: int):
        if state:
            self._auto_timer.start(self._interval_spin.value() * 1000)
        else:
            self._auto_timer.stop()

    def _start_measurement(self):
        if not self._require_connection():
            return
        if self.worker and self.worker.isRunning():
            return   # already in progress

        mode = self._MODE_MAP[self._mode_combo.currentIndex()]
        vdd  = self._vdd_spin.value()
        tol  = float(self._tol_spin.value())

        # Show busy state
        self._measure_btn.setEnabled(False)
        self._measure_btn.setText("⏳  Measuring...")
        self._stop_btn.setEnabled(True)
        self._progress_bar.setVisible(True)
        self._status.showMessage("Preparing measurement — scope is acquiring...")

        freq_khz = self._FREQ_MAP[self._mode_combo.currentIndex()]
        self.worker = MeasureWorker(self.scope, self.analyzer, mode, vdd, tol, freq_khz)
        self.worker.progress.connect(self._status.showMessage)
        self.worker.done.connect(self._on_measurement_done)
        self.worker.error.connect(self._on_measurement_error)
        self.worker.cancelled.connect(self._on_measurement_cancelled)
        self.worker.start()

    def _stop_measurement(self):
        """Request the running worker to abort after its current SCPI call."""
        if self.worker and self.worker.isRunning():
            self._stop_btn.setEnabled(False)
            self._stop_btn.setText("Stopping...")
            self._status.showMessage("Stop requested — waiting for current step to finish...")
            self.worker.request_stop()

    def _reset_measure_ui(self):
        """Restore buttons and progress bar to idle state."""
        self._progress_bar.setVisible(False)
        self._measure_btn.setEnabled(True)
        self._measure_btn.setText("▶  Measure Now")
        self._stop_btn.setEnabled(False)
        self._stop_btn.setText("⏹  Stop")

    def _show_capture(self, idx: int):
        """Display the capture at *idx* and update the nav bar."""
        if not self._captures:
            return
        self._cap_idx = max(0, min(idx, len(self._captures) - 1))
        label, scl_wf, sda_wf = self._captures[self._cap_idx]
        total = len(self._captures)
        self._cap_label.setText(f"{self._cap_idx + 1} / {total}  —  {label}")
        self._cap_prev_btn.setEnabled(self._cap_idx > 0)
        self._cap_next_btn.setEnabled(self._cap_idx < total - 1)

        # Overlay cursor annotations keyed by capture index (0-based)
        _CURSOR_MAP = {
            0: ("t_low", "t_high"),                  # Capture 1 — tLOW, tHIGH
            1: ("setup_data", "hold_data"),          # Capture 2 — tSU;DAT, tHD;DAT
            2: ("hold_start",),                      # Capture 3 — tHD;STA only
            3: ("setup_stop", "setup_start_su"),     # Capture 4 — tSU;STO, tSU;STA
            4: ("bus_free",),                        # Capture 5 — tBUF
        }
        timing_results = None
        if self._cap_idx in _CURSOR_MAP and self._last_meas is not None:
            timing_results = [
                self._last_meas.results[k]
                for k in _CURSOR_MAP[self._cap_idx]
                if k in self._last_meas.results
                and self._last_meas.results[k].cursor_t0 is not None
            ]

        self.canvas.update_waveforms(scl_wf, sda_wf, timing_results=timing_results)

    def _show_prev_capture(self):
        self._show_capture(self._cap_idx - 1)

    def _show_next_capture(self):
        self._show_capture(self._cap_idx + 1)

    def _on_measurement_done(self, captures: list, meas: I2CMeasurements):
        self._captures  = captures
        self._last_meas = meas

        self._status.showMessage("Rendering waveforms...")
        self._show_capture(0)               # always start at capture 1
        self._populate_table(meas)
        self._reset_measure_ui()

        passed = sum(1 for r in meas.results.values() if r.pass_fail is True and not r.marginal)
        warned = sum(1 for r in meas.results.values() if r.marginal)
        failed = sum(1 for r in meas.results.values() if r.pass_fail is False)
        ts     = datetime.now().strftime("%H:%M:%S")
        self._status.showMessage(
            f"[{ts}]  {meas.mode_label}  –  "
            f"{passed} PASS  /  {warned} WARN  /  {failed} FAIL"
        )

    def _on_measurement_cancelled(self):
        """Worker was stopped before completion — leave results blank."""
        self._reset_measure_ui()
        self._status.showMessage("Measurement stopped by user — results not updated")

    def _on_measurement_error(self, msg: str):
        self._reset_measure_ui()
        self._status.showMessage("Measurement failed — see error dialog")
        QMessageBox.critical(self, "Measurement Error", msg)

    def _on_criteria_changed(self):
        """
        Re-evaluate PASS/FAIL instantly when Mode or VDD changes.
        No scope communication — only the spec limits are recalculated.
        """
        if self._last_meas is None:
            return   # no data yet — nothing to re-evaluate

        mode = self._MODE_MAP[self._mode_combo.currentIndex()]
        vdd  = self._vdd_spin.value()
        tol  = float(self._tol_spin.value())

        I2CAnalyzer.reapply_specs(self._last_meas, mode, vdd, tol)
        self._populate_table(self._last_meas)

        passed = sum(1 for r in self._last_meas.results.values() if r.pass_fail is True and not r.marginal)
        warned = sum(1 for r in self._last_meas.results.values() if r.marginal)
        failed = sum(1 for r in self._last_meas.results.values() if r.pass_fail is False)
        spec   = I2C_SPECS[mode]
        self._status.showMessage(
            f"Criteria updated  —  {spec['label']}  |  VDD {vdd:.1f} V  |  "
            f"{passed} PASS  /  {warned} WARN  /  {failed} FAIL"
        )

    # --- Table update -------------------------------------------------

    def _populate_table(self, meas: I2CMeasurements):
        self._table.setRowCount(0)
        for result in meas.results.values():
            row = self._table.rowCount()
            self._table.insertRow(row)

            # Column 0 — Parameter name
            self._table.setItem(row, 0, QTableWidgetItem(result.name))

            # Column 1 — Measured value (with unit embedded)
            if result.error and result.value is None:
                err_item = QTableWidgetItem("Error")
                err_item.setForeground(QColor("#ff5555"))
                err_item.setToolTip(result.error)
                self._table.setItem(row, 1, err_item)
            else:
                self._table.setItem(row, 1,
                    QTableWidgetItem(_fmt_value(result.value, result.unit)))

            # Column 2 — Spec limit (with unit embedded)
            if result.spec_limit is not None:
                prefix = "≤ " if result.spec_type == "max" else "≥ "
                self._table.setItem(row, 2, QTableWidgetItem(
                    prefix + _fmt_value(result.spec_limit, result.unit)
                ))
            else:
                self._table.setItem(row, 2, QTableWidgetItem("—"))

            # Column 3 — Result: PASS / WARN / FAIL / —
            if result.pass_fail is True and result.marginal:
                pf = QTableWidgetItem("WARN")
                pf.setForeground(QColor("#ffaa00"))
                pf.setFont(QFont("", -1, QFont.Bold))
                pf.setToolTip("Marginal: outside spec limit but within tolerance band")
            elif result.pass_fail is True:
                pf = QTableWidgetItem("PASS")
                pf.setForeground(QColor("#00dd66"))
                pf.setFont(QFont("", -1, QFont.Bold))
            elif result.pass_fail is False:
                pf = QTableWidgetItem("FAIL")
                pf.setForeground(QColor("#ff4444"))
                pf.setFont(QFont("", -1, QFont.Bold))
            else:
                pf = QTableWidgetItem("—")
            self._table.setItem(row, 3, pf)

    # --- Save actions -------------------------------------------------

    def _generate_pdf_report(self):
        """Prompt for a file path and generate a multi-page PDF test report."""
        if self._last_meas is None or not self._captures:
            QMessageBox.information(self, "No Data", "Run a measurement first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Generate PDF Report",
            f"i2c_report_{_ts()}.pdf", "PDF Files (*.pdf)"
        )
        if not path:
            return
        try:
            self._status.showMessage("Generating PDF report…")
            QApplication.processEvents()
            self._build_pdf(path)
            self._status.showMessage(f"PDF report saved → {path}")
        except Exception as exc:
            QMessageBox.critical(self, "PDF Error",
                                 f"Could not generate PDF:\n{exc}")
            self._status.showMessage("PDF generation failed.")

    def _build_pdf(self, path: str):
        """Render all pages and write them to a PDF file."""
        from matplotlib.backends.backend_pdf import PdfPages

        meas      = self._last_meas
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        dut = {
            "name":     self._dut_name_edit.text().strip(),
            "revision": self._dut_rev_edit.text().strip(),
            "operator": self._dut_op_edit.text().strip(),
        }

        # Cursor keys must match _show_capture's _CURSOR_MAP exactly
        _CURSOR_MAP = {
            0: ("t_low", "t_high"),
            1: ("setup_data", "hold_data"),
            2: ("hold_start",),
            3: ("setup_stop", "setup_start_su"),
            4: ("bus_free",),
        }

        with PdfPages(path) as pdf:
            # Page 1 — results table (last run) + DUT info + verdict
            fig = self._pdf_results_page(meas, timestamp, dut)
            pdf.savefig(fig, bbox_inches="tight")
            fig.clf()

            # Remaining pages — one per capture
            for idx, (label, scl_wf, sda_wf) in enumerate(self._captures):
                keys   = _CURSOR_MAP.get(idx, ())
                timing = [
                    meas.results[k]
                    for k in keys
                    if k in meas.results
                    and meas.results[k].cursor_t0 is not None
                ]
                fig = self._pdf_waveform_page(label, scl_wf, sda_wf, timing)
                pdf.savefig(fig, bbox_inches="tight")
                fig.clf()

    # ---- PDF page builders -----------------------------------------------

    @staticmethod
    def _overall_verdict(meas: I2CMeasurements) -> tuple[str, str]:
        """Return (verdict_text, hex_color) from evaluated results."""
        evaluated = [r for r in meas.results.values() if r.pass_fail is not None]
        if not evaluated:
            return "N/A", "#555555"
        if any(r.pass_fail is False for r in evaluated):
            return "FAIL", "#b71c1c"
        if any(r.marginal for r in evaluated):
            return "WARN", "#e65100"
        return "PASS", "#1b5e20"

    def _pdf_results_page(self, meas: I2CMeasurements, timestamp: str,
                          dut: dict):
        """
        Return a matplotlib Figure for the cover/results page.
        Portrait A4, white background, dark header, coloured PASS/FAIL column.
        """
        fig = Figure(figsize=(8.27, 11.69), facecolor="white")

        # ── Header ──────────────────────────────────────────────────────────
        fig.text(0.5, 0.978, "I2C Signal Integrity Test Report",
                 ha="center", va="top", fontsize=16, fontweight="bold",
                 color="#1a1a2e")
        fig.text(0.5, 0.954,
                 f"{meas.mode_label}  ·  VDD = {meas.vdd:.2f} V  ·  {timestamp}",
                 ha="center", va="top", fontsize=9, color="#444466")

        # Thin separator line
        sep = fig.add_axes([0.08, 0.940, 0.84, 0.003])
        sep.set_facecolor("#1a1a2e")
        sep.axis("off")

        # ── DUT info block ───────────────────────────────────────────────────
        dut_parts = []
        if dut.get("name"):     dut_parts.append(f"Device: {dut['name']}")
        if dut.get("revision"): dut_parts.append(f"Revision: {dut['revision']}")
        if dut.get("operator"): dut_parts.append(f"Operator: {dut['operator']}")
        if dut_parts:
            fig.text(0.5, 0.926, "   ·   ".join(dut_parts),
                     ha="center", va="top", fontsize=9, color="#1a1a2e")

        # ── Overall verdict banner ───────────────────────────────────────────
        verdict, vclr = self._overall_verdict(meas)
        vax = fig.add_axes([0.30, 0.888, 0.40, 0.030])
        vax.set_facecolor(vclr)
        vax.axis("off")
        vax.text(0.5, 0.5, f"Overall Result:  {verdict}",
                 ha="center", va="center", fontsize=11, fontweight="bold",
                 color="white", transform=vax.transAxes)

        # ── Collect rows ─────────────────────────────────────────────────────
        ROW_ORDER = [
            "scl_freq",
            "scl_rise",   "scl_fall",  "scl_duty",
            "scl_vhigh",  "scl_vlow",
            "sda_rise",   "sda_fall",
            "sda_vhigh",  "sda_vlow",
            "t_low",      "t_high",
            "setup_data", "hold_data",
            "hold_start", "setup_start_su",
            "setup_stop", "bus_free",
        ]

        col_labels  = ["Parameter", "Measured", "Spec Limit", "Result"]
        rows, pf_clr = [], []

        for key in ROW_ORDER:
            r = meas.results.get(key)
            if r is None:
                continue

            measured = _fmt_value(r.value, r.unit)

            if r.spec_limit is None:
                spec_str = "—"
            else:
                prefix   = "≥" if r.spec_type == "min" else "≤"
                spec_str = f"{prefix} {_fmt_value(r.spec_limit, r.unit)}"

            if r.error and r.value is None:
                pf_str, clr = "ERROR",  "#b71c1c"
            elif r.pass_fail is True and r.marginal:
                pf_str, clr = "WARN",   "#e65100"
            elif r.pass_fail is True:
                pf_str, clr = "PASS",   "#1b5e20"
            elif r.pass_fail is False:
                pf_str, clr = "FAIL",   "#b71c1c"
            else:
                pf_str, clr = "—",      "#555555"

            rows.append([r.name, measured, spec_str, pf_str])
            pf_clr.append(clr)

        # ── Render table ─────────────────────────────────────────────────────
        ax = fig.add_axes([0.05, 0.05, 0.90, 0.825])
        ax.axis("off")

        col_widths = [0.42, 0.18, 0.22, 0.18]
        tbl = ax.table(
            cellText=rows,
            colLabels=col_labels,
            colWidths=col_widths,
            loc="upper center",
            cellLoc="left",
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8)
        tbl.scale(1, 1.55)

        # Header row style
        for col in range(len(col_labels)):
            cell = tbl[(0, col)]
            cell.set_facecolor("#1a1a2e")
            cell.set_edgecolor("#cccccc")
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
            cell.get_text().set_fontsize(8.5)

        # Data rows
        for row_i, (_, clr) in enumerate(zip(rows, pf_clr)):
            bg = "#f2f2ff" if row_i % 2 == 0 else "white"
            for col in range(4):
                cell = tbl[(row_i + 1, col)]
                cell.set_facecolor(bg)
                cell.set_edgecolor("#dddddd")
                if col == 3:
                    cell.get_text().set_color(clr)
                    cell.get_text().set_fontweight("bold")
                    cell.get_text().set_ha("center")
                else:
                    cell.get_text().set_color("#1a1a1a")

        return fig
    def _pdf_waveform_page(self, label: str,
                           scl_wf, sda_wf, timing_results):
        """
        Return a matplotlib Figure for one capture page.
        Landscape A4, dark oscilloscope theme, cursors annotated.
        """
        from matplotlib.transforms import blended_transform_factory

        BG      = "#1a1a2e"
        AX_BG   = "#0f0f1a"
        CLR_SCL = "#00bcd4"
        CLR_SDA = "#ff8f00"
        CLR_GRD = "#1e1e3a"

        fig = Figure(figsize=(11.69, 8.27), facecolor=BG)
        fig.suptitle(label, fontsize=11, color="white", y=0.97)

        ax_scl = fig.add_subplot(211)
        ax_sda = fig.add_subplot(212, sharex=ax_scl)

        for ax, ch_title, clr in (
            (ax_scl, "CH1 – SCL", CLR_SCL),
            (ax_sda, "CH2 – SDA", CLR_SDA),
        ):
            ax.set_facecolor(AX_BG)
            ax.set_title(ch_title, fontsize=9, loc="left", color=clr, pad=3)
            ax.set_ylabel("Voltage (V)", fontsize=7, color="#888888")
            ax.tick_params(colors="#888888", labelsize=7)
            for spine in ax.spines.values():
                spine.set_color("#333366")
            ax.grid(True, color=CLR_GRD, linewidth=0.5)
            ax.set_ylim(-0.5, 4.0)

        ax_sda.set_xlabel("Time (µs)", fontsize=7, color="#888888")
        fig.subplots_adjust(hspace=0.38, left=0.07, right=0.97,
                            top=0.91, bottom=0.08)

        if scl_wf is not None:
            t = scl_wf.time_array * 1e6
            ax_scl.plot(t, scl_wf.voltage_array, color=CLR_SCL, linewidth=0.8)
            ax_scl.set_xlim(t[0], t[-1])

        if sda_wf is not None:
            t = sda_wf.time_array * 1e6
            ax_sda.plot(t, sda_wf.voltage_array, color=CLR_SDA, linewidth=0.8)
            ax_sda.set_xlim(t[0], t[-1])

        y_levels = [0.93, 0.75, 0.57, 0.39]
        for n, r in enumerate(timing_results):
            if r.cursor_t0 is None:
                continue
            t0  = r.cursor_t0 * 1e6
            t1  = r.cursor_t1 * 1e6
            mid = (t0 + t1) / 2
            clr = r.cursor_color

            for ax in (ax_scl, ax_sda):
                ax.axvline(t0, color=clr, linewidth=1.0, linestyle="--", alpha=0.75)
                ax.axvline(t1, color=clr, linewidth=1.0, linestyle="--", alpha=0.75)
                ax.axvspan(t0, t1, alpha=0.07, color=clr)

            trans   = blended_transform_factory(ax_scl.transData, ax_scl.transAxes)
            val_str = _fmt_value(r.value, "s") if r.value is not None else "—"
            short   = (r.name.replace("Setup Time ", "")
                              .replace("Hold Time ", ""))
            y = y_levels[n % len(y_levels)]
            ax_scl.text(
                mid, y, f"{short}\n{val_str}",
                transform=trans,
                ha="center", va="top", fontsize=7, color=clr,
                bbox=dict(boxstyle="round,pad=0.25",
                          fc=AX_BG, ec=clr, alpha=0.88),
            )

        return fig

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _require_connection(self) -> bool:
        if self.scope is None:
            QMessageBox.warning(self, "Not Connected",
                                "Please connect to the oscilloscope first.")
            return False
        return True

    def closeEvent(self, event):
        self._disconnect()
        super().closeEvent(event)


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def _fmt_value(value: Optional[float], unit: str) -> str:
    if value is None:
        return "—"
    if unit == "Hz":
        if value >= 1e6:   return f"{value / 1e6:.3f} MHz"
        if value >= 1e3:   return f"{value / 1e3:.3f} kHz"
        return f"{value:.1f} Hz"
    if unit == "s":
        av = abs(value)
        if av < 1e-9:  return f"{value * 1e12:.2f} ps"
        if av < 1e-6:  return f"{value * 1e9:.2f} ns"
        if av < 1e-3:  return f"{value * 1e6:.2f} µs"
        return f"{value * 1e3:.2f} ms"
    if unit == "V":
        return f"{value:.4f} V"
    if unit == "%":
        return f"{value:.2f} %"
    return f"{value:.4f}"


def _ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")
