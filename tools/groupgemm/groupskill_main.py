"""Compatibility entry: all operator and validation logic lives in one file."""

from pathlib import Path
import runpy

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parents[2] / "examples/gemm/groupskill.py"), run_name="__main__")
