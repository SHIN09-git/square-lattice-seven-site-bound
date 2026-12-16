"""Offline replay of the frozen proofs' finite certificates."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GROUPS = {
    "full": {"full-six-deck", "binary-deck-rank", "three-prime-decks"},
    "local": {"five-site-minimax", "five-site-transport", "five-site-finite", "preprint.tex"},
}
SCRIPTS = {
    "full": (
        "manuscripts/five-deck-six-deck/verify_examples.py",
        "full-six-deck/verify_square.py",
        "binary-deck-rank/check_rank.py",
        "binary-deck-rank/check_connectivity.py",
        "three-prime-decks/check_factors.py",
        "three-prime-decks/verify_thirty.py",
    ),
    "local": (
        "manuscripts/fixed-window-minimax/verify_certificates.py",
        "five-site-minimax/verify.py",
        "five-site-transport/verify_cycles.py",
        "five-site-finite/verify_speed.py",
    ),
}
GRIDS = ("five-site-transport/direct_grids.py", "five-site-finite/direct_speed.py")


def checked_inputs(group):
    manifest = HERE / "frozen-inputs.sha256"
    n = 0
    for line in manifest.read_text(encoding="ascii").splitlines():
        expected, path = line.split("  ", 1)
        f = Path(path)
        if f.parts[0] not in GROUPS[group]:
            continue
        got = sha256((ROOT / f).read_bytes()).hexdigest()
        if got != expected:
            raise SystemExit(f"Frozen input changed: {path}\nexpected {expected}\nfound    {got}")
        n += 1
    if n != {"full": 8, "local": 10}[group]:
        raise SystemExit(f"Incomplete {group} manifest: {n} files")
    print(f"{group}: {n} frozen inputs match SHA-256", flush=True)


def run(script):
    p = ROOT / script
    print(f"\n$ python -B {script}", flush=True)
    subprocess.run([sys.executable, "-B", p.name], cwd=p.parent, check=True)


def main():
    if not __debug__:
        raise SystemExit("Assertions must be enabled.")
    if sys.version_info < (3, 10):
        raise SystemExit("Python 3.10 or newer is required.")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("full", "local", "all"), nargs="?", default="all")
    parser.add_argument("--grids", action="store_true", help="also check the full local grids (requires NumPy)")
    args = parser.parse_args()
    selected = ("full", "local") if args.group == "all" else (args.group,)
    if args.grids and "local" not in selected:
        parser.error("--grids requires local or all")
    if args.grids and find_spec("numpy") is None:
        parser.error("--grids requires NumPy; the finite certificate suites run without it")
    for group in selected:
        checked_inputs(group)
        for script in SCRIPTS[group]:
            run(script)
    if args.grids:
        for script in GRIDS:
            run(script)
    print("\nAll requested finite checks passed. These runs do not certify general theorems.")


if __name__ == "__main__":
    main()
