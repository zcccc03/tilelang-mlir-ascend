"""Compatibility WSL entry; prefer examples/gemm/groupskill.py --docker."""

from pathlib import Path
import runpy
import sys

if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        sys.argv[1:2] = ["--output", sys.argv[1]]
    if "--seconds" in sys.argv:
        sys.argv[sys.argv.index("--seconds")] = "--timeout"
    if "--docker" not in sys.argv:
        sys.argv.append("--docker")
    runpy.run_path(str(Path(__file__).resolve().parents[2] / "examples/gemm/groupskill.py"), run_name="__main__")
