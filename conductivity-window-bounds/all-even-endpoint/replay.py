"""Replay the finite checks and regressions in the proof chain.
Only runs the named local scripts and a temporary C++17 build.
"""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def run():
    base = Path(__file__).resolve().parents[1]
    # The lower-bound construction and optional --eight search are separate.
    cases = [
        "anchor-recovery/check.py",
        "folded-correlations/check.py",
        "column-corners/check.py",
        "shift-closure/check.py",
        "third-endpoint/check.py",
        "dyadic-endpoint/check.py",
        "odd-half-period/check.py",
        "one-extra-prime/check.py",
        "thin-markers/check.py",
        "diamond-markers/check.py",
        "diamond-markers/duals.py",
        "unit-branch/gram.py",
        "unit-branch/profiles.py",
        "double-branch/invariant.py",
        "double-branch/quotient.py",
        "all-even-strict/projection.py",
        "all-even-strict/consistency.py",
        "axis-endpoint/check.py",
        "marker-endpoint/check.py",
        "period-endpoint/check.py",
        "diamond-endpoint/check.py",
        "all-even-endpoint/closed.py",
        "all-even-endpoint/projection_closed.py",
    ]
    with TemporaryDirectory() as tmp:
        exe = Path(tmp)/"expansion"
        print("== all-even-strict/expansion.cpp ==", flush=True)
        subprocess.run(["c++", "-std=c++17", "-O3", "-Wall", "-Wextra",
                        "-pedantic", str(base/"all-even-strict"/"expansion.cpp"),
                        "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)
    for rel in cases:
        print("==", rel, "==", flush=True)
        path = base/rel
        subprocess.run([sys.executable, "-B", path.name], cwd=path.parent, check=True)
    print("PASS:", len(cases), "Python checks and one C++ enumeration.")
    print("This does not verify the analytic arguments or cited theorems.")


if __name__ == "__main__":
    run()
