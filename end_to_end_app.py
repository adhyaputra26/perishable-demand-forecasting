#!/usr/bin/env python
"""
Run the whole case study with one command:

    python end_to_end_app.py

Steps: check packages and data -> unit tests -> forecast (baselines vs LightGBM) -> ordering-policy
simulation -> open the Streamlit dashboard in your browser (Ctrl+C in this window stops it).

Data: the Kaggle "Store Sales - Time Series Forecasting" files must be in data/raw/ (see README). If you
downloaded the competition zip, just drop it into data/raw/ and this script unpacks it.

Options:
    --no-dashboard   run the analysis only, do not start the dashboard
    --skip-tests     skip the unit tests
    --port N         dashboard port (default 8501)
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
COMPETITION_URL = "https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data"
NEEDED = ["train.csv", "stores.csv", "holidays_events.csv"]  # the files the code reads
KNOWN = NEEDED + ["oil.csv", "transactions.csv", "test.csv", "sample_submission.csv"]
PACKAGES = {"numpy": "numpy", "pandas": "pandas", "lightgbm": "lightgbm", "yaml": "PyYAML",
            "matplotlib": "matplotlib", "plotly": "plotly", "streamlit": "streamlit"}


def fail(message: str) -> None:
    print(f"\nSTOPPED: {message}", file=sys.stderr)
    raise SystemExit(1)


def check_packages() -> None:
    missing = [pip for mod, pip in PACKAGES.items() if importlib.util.find_spec(mod) is None]
    if missing:
        fail("missing Python packages: " + ", ".join(missing) + "\n"
             "Install the project environment, then run this again:\n"
             "    conda env create -f environment.yml && conda activate pd-forecast\n"
             "or: pip install -r requirements.txt")


def have_data() -> bool:
    return all((RAW / name).is_file() for name in NEEDED)


def unpack_zip_if_present() -> bool:
    """Unpack a Kaggle competition zip found in data/raw/ or the repo root (known file names only)."""
    for zpath in sorted(list(RAW.glob("*.zip")) + list(ROOT.glob("*.zip"))):
        try:
            with zipfile.ZipFile(zpath) as zf:
                names = {Path(n).name: n for n in zf.namelist() if Path(n).name in KNOWN}
                if "train.csv" not in names:
                    continue
                print(f"Unpacking {zpath.name} into data/raw/ ...")
                RAW.mkdir(parents=True, exist_ok=True)
                for short, member in names.items():
                    with zf.open(member) as src, open(RAW / short, "wb") as out:  # flat target, no path tricks
                        out.write(src.read())
                return True
        except zipfile.BadZipFile:
            continue
    return False


def check_data() -> None:
    if have_data():
        return
    if unpack_zip_if_present() and have_data():
        return
    missing = [n for n in NEEDED if not (RAW / n).is_file()]
    fail("data not found in data/raw/: " + ", ".join(missing) + "\n"
         "1. Sign in to Kaggle and accept the competition rules, then download the files from\n"
         f"       {COMPETITION_URL}\n"
         "2. Put the CSV files (or the downloaded zip) into the data/raw/ folder and run this again.\n"
         "   With the Kaggle CLI: kaggle competitions download -c store-sales-time-series-forecasting -p data/raw")


def run_step(index: int, total: int, label: str, cmd: list[str], env: dict) -> None:
    print(f"\n[{index}/{total}] {label}\n" + "-" * 70, flush=True)
    start = time.time()
    result = subprocess.run(cmd, cwd=ROOT, env=env)
    if result.returncode != 0:
        fail(f"'{label}' failed (exit code {result.returncode}). See the messages above.")
    print(f"-> done in {time.time() - start:.0f}s", flush=True)


def launch_dashboard(port: int, env: dict, smoke_test: bool) -> None:
    cmd = [sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py", "--server.port", str(port),
           "--server.headless", "true", "--browser.gatherUsageStats", "false"]
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env)
    url = f"http://localhost:{port}"
    deadline = time.time() + 60
    while time.time() < deadline:
        if proc.poll() is not None:
            fail(f"the dashboard exited right away. Is port {port} already in use? Try --port {port + 1}.")
        try:
            with urllib.request.urlopen(f"{url}/_stcore/health", timeout=2) as resp:
                if resp.status == 200:
                    break
        except (urllib.error.URLError, OSError):
            time.sleep(1)
    else:
        proc.terminate()
        fail("the dashboard did not start within 60 seconds.")

    if smoke_test:
        print(f"dashboard is up at {url} (smoke test), stopping it.")
        proc.terminate()
        proc.wait(timeout=20)
        return
    print(f"\nDashboard running at {url}  (opening your browser; press Ctrl+C here to stop)")
    webbrowser.open(url)
    try:
        proc.wait()
    except KeyboardInterrupt:
        print("\nStopping the dashboard ...")
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> int:
    ap = argparse.ArgumentParser(description="Run the whole case study with one command.")
    ap.add_argument("--no-dashboard", action="store_true", help="skip starting the dashboard")
    ap.add_argument("--skip-tests", action="store_true", help="skip the unit tests")
    ap.add_argument("--port", type=int, default=8501, help="dashboard port (default 8501)")
    ap.add_argument("--smoke-test-dashboard", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if sys.version_info < (3, 10):
        fail(f"Python 3.10+ is required (this is {sys.version.split()[0]}). Use the project environment.")
    print(f"Python {sys.version.split()[0]} | repo: {ROOT}")
    check_packages()
    check_data()
    print("Packages and data found.")

    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"}
    py = sys.executable
    steps = []
    if not args.skip_tests:
        steps.append(("Unit tests (leakage and simulation checks)", [py, "-m", "unittest", "discover", "-s", "tests"]))
    steps.append(("Forecast: baselines vs LightGBM on 3 hold-outs", [py, str(Path("src/codes/run_forecast.py"))]))
    steps.append(("Ordering policy simulation (simulated rupiah)", [py, str(Path("src/codes/run_policy.py"))]))
    total = len(steps) + (0 if args.no_dashboard else 1)
    t0 = time.time()
    for i, (label, cmd) in enumerate(steps, 1):
        run_step(i, total, label, cmd, env)

    print(f"\nAnalysis finished in {time.time() - t0:.0f}s. Results: reports/*.csv and reports/figures/*.png")
    if args.no_dashboard:
        return 0
    print(f"\n[{total}/{total}] Dashboard\n" + "-" * 70, flush=True)
    dash_env = {k: v for k, v in env.items() if k != "MPLBACKEND"}
    launch_dashboard(args.port, dash_env, args.smoke_test_dashboard)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
