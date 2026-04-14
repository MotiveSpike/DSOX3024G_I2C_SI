"""
I2C Signal Integrity Analyser
Entry point – launches the PyQt5 application.

Usage
-----
    python main.py

Prerequisites (install once)
------------------------------
    pip install -r requirements.txt
"""

import sys

# ── VISA MUST be initialised before PyQt5 is imported ─────────────────────
# PyQt5 calls CoInitializeEx() for COM, which changes the COM apartment and
# prevents Keysight's ktvisa32.dll sub-libraries from loading (WinError 1114).
# Calling init_visa() here locks a valid VISA session into the correct COM
# state before Qt alters it.  The cached ResourceManager is reused for the
# entire app lifetime.
from scope.keysight_dsox3000 import init_visa
try:
    init_visa()
except Exception:
    pass   # app will surface a clear error when user clicks Scan Devices
# ──────────────────────────────────────────────────────────────────────────

from PyQt5.QtWidgets import QApplication

from ui.main_window import MainWindow


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("I2C Signal Integrity Analyser")
    app.setOrganizationName("ScopeTools")

    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
