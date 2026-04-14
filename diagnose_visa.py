"""
VISA diagnostics — run this from the terminal:
    python diagnose_visa.py

Applies the same DLL directory fix as the main app so results are accurate.
"""

import os
import pyvisa

# ── Step 1: register Keysight dependency dirs (the key fix) ───────────────────
KEYSIGHT_DEPENDENCY_DIRS = [
    r"C:\Program Files\Keysight\IO Libraries Suite",
    r"C:\Program Files\Keysight\IO Libraries Suite\bin",
    r"C:\Program Files (x86)\Keysight\IO Libraries Suite",
    r"C:\Program Files (x86)\Keysight\IO Libraries Suite\bin",
]

print("=" * 60)
print(" PyVISA Diagnostic  (with DLL directory fix applied)")
print("=" * 60)
print(f"\npyvisa version : {pyvisa.__version__}")

print("\n[Step 1] Registering Keysight dependency directories:")
for d in KEYSIGHT_DEPENDENCY_DIRS:
    if os.path.isdir(d):
        try:
            os.add_dll_directory(d)
            print(f"  [OK]  Registered : {d}")
        except Exception as e:
            print(f"  [!!]  Failed     : {d}  ({e})")
    else:
        print(f"  [--]  Not found  : {d}")

# ── Step 2: try default backend ───────────────────────────────────────────────
print("\n[Step 2] Default ResourceManager (after DLL fix):")
try:
    rm = pyvisa.ResourceManager()
    resources = list(rm.list_resources())
    print(f"  Backend : {rm.visalib}")
    print(f"  Devices : {resources if resources else '(none — check USB cable & power)'}")
except Exception as exc:
    print(f"  ERROR   : {exc}")

# ── Step 3: try ktvisa32.dll explicitly ───────────────────────────────────────
KT_DLL = r"C:\Windows\System32\ktvisa32.dll"
print(f"\n[Step 3] Explicit ktvisa32.dll  ({KT_DLL}):")
if os.path.exists(KT_DLL):
    try:
        rm = pyvisa.ResourceManager(KT_DLL)
        resources = list(rm.list_resources())
        print(f"  Backend : {rm.visalib}")
        print(f"  Devices : {resources if resources else '(none — check USB cable & power)'}")
    except Exception as exc:
        print(f"  ERROR   : {exc}")
else:
    print("  Not found — Keysight IO Libraries Suite may not be installed.")

# ── Step 4: pyvisa-py fallback ────────────────────────────────────────────────
print("\n[Step 4] pyvisa-py pure-Python backend:")
try:
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rm = pyvisa.ResourceManager("@py")
        resources = list(rm.list_resources())
    print(f"  Backend : {rm.visalib}")
    print(f"  Devices : {resources if resources else '(none)'}")
except Exception as exc:
    print(f"  ERROR   : {exc}")

print("\n" + "=" * 60)
print(" Paste the output above when reporting issues.")
print("=" * 60)
