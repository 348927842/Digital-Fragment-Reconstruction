"""Prefer installed Windows C++ libraries over an older Conda copy in this venv."""

import os, sys
from pathlib import Path


def configure():
    if os.name != "nt" or sys.prefix == sys.base_prefix:
        raise RuntimeError("Run with project virtual environment on Windows")
    site = Path(sys.prefix) / "Lib/site-packages"
    prefix = "import ctypes, os; _cv_runtime=[ctypes.WinDLL(os.path.join(os.environ['SystemRoot'],'System32',s+'.dll')) for s in ('msvcp140','msvcp140_1','vcruntime140_1')]"
    (site / "00_cv_runtime.pth").write_text(prefix + "\n", encoding="ascii")


if __name__ == "__main__":
    configure()
