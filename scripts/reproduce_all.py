"""Single-command deterministic reproduction of all Ex4 experiments, figures, and audits."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

STEPS = [
    [sys.executable, "scripts/download_data.py"],
    [sys.executable, "-m", "src.preprocessing"],
    [sys.executable, "-m", "src.audit_lexicon_dev"],
    [sys.executable, "-m", "src.run_ex4_experiments"],
    [sys.executable, "-m", "src.run_robustness"],
    [sys.executable, "-m", "src.run_exploratory_checks"],
    [sys.executable, "-m", "src.generate_figures"],
    [sys.executable, "-m", "src.build_coding_html"],
    [sys.executable, "-m", "src.verify_all_numbers"],
]


def main() -> int:
    for cmd in STEPS:
        print(f"\n>>> Running: {' '.join(cmd)}")
        res = subprocess.run(cmd, cwd=ROOT)
        if res.returncode != 0:
            print(f"FAILED at step: {' '.join(cmd)} (exit {res.returncode})", file=sys.stderr)
            return res.returncode
    print("\nALL REPRODUCTION STEPS COMPLETED SUCCESSFULLY.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
