#!/usr/bin/env python3
"""
ONE COMMAND TO RUN EVERYTHING (works on macOS, Linux and Windows):

    python3 run_all.py            full run: setup -> data -> tests -> experiment -> charts (~15 min)
    python3 run_all.py --quick    small run to check everything works (~2 min)

What it does, in order:
  1. creates a private Python environment in .venv/ and installs requirements.txt
  2. downloads the NSL-KDD dataset and checks its fingerprint
  3. runs the automated tests
  4. runs the experiment and draws the charts
"""

import argparse
import shutil
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
PYTHON = VENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def step(title: str, command: list[str]) -> None:
    print(f"\n=== {title} ===", flush=True)
    result = subprocess.run(command, cwd=ROOT)
    if result.returncode != 0:
        sys.exit(f"\nStopped: '{title}' failed (exit code {result.returncode}). See the messages above.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="small, fast run")
    args = parser.parse_args()

    if sys.version_info < (3, 10):
        sys.exit("Python 3.10 or newer is needed. You have " + sys.version.split()[0])

    if not PYTHON.exists():
        print("=== 1. Creating the Python environment (.venv) ===")
        venv.create(VENV, with_pip=shutil.which("uv") is None)
    if shutil.which("uv"):
        step("1. Installing requirements (uv)", ["uv", "pip", "install", "--python", str(PYTHON), "-r", "requirements.txt"])
    else:
        step("1. Installing requirements (pip)", [str(PYTHON), "-m", "pip", "install", "-r", "requirements.txt"])

    step("2. Downloading and checking the dataset", [str(PYTHON), "-m", "poisonguard.data"])
    step("3. Running the automated tests", [str(PYTHON), "-m", "pytest"])

    experiment = [str(PYTHON), "-m", "poisonguard.experiment"]
    charts = [str(PYTHON), "-m", "poisonguard.charts"]
    if args.quick:
        experiment.append("--quick")
        charts.append("--quick")
    step("4. Running the experiment", experiment)
    step("5. Drawing the charts", charts)

    folder = "results/quick" if args.quick else "results"
    print(f"\nDone. Results: {folder}/summary.md   Charts: {folder}/charts/")
    print(f"Live demo:      {PYTHON.relative_to(ROOT)} -m poisonguard.demo")


if __name__ == "__main__":
    main()
