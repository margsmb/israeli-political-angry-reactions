"""
Download and verify the ILElectionData posts CSV.

Source repository: https://github.com/jschler/ILElectionData
Citation: Schler, J., Bonchek-Dokow, E., Vainstein, T., Gotam, M., & Teplitsky, M. (2020).
Profiling Astroturfing Facebook Users During Three Contiguous Israeli Election Periods.
IEEE Big Data, 4331-4340. DOI: 10.1109/BigData50022.2020.9378207.

NEVER commit data/raw/AllPosts201811_202003.csv to Git.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
RAW_CSV = RAW_DIR / "AllPosts201811_202003.csv"
OUTPUT_JSON = ROOT / "outputs" / "dataset_provenance.json"

REPO_URL = "https://github.com/jschler/ILElectionData"
DEFAULT_REF = "master"
ZIP_REL_PATH = "dataset/posts/AllPosts201811_202003.csv.zip"
EXPECTED_ROWS = 13570


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_csv_rows(path: Path) -> int:
    import pandas as pd

    df = pd.read_csv(path, low_memory=False)
    return int(len(df))


def fetch_latest_commit_hash(ref: str) -> str | None:
    api_url = f"https://api.github.com/repos/jschler/ILElectionData/commits/{ref}"
    req = urllib.request.Request(api_url, headers={"User-Agent": "nlp-seminar-repro/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            return payload.get("sha")
    except Exception:
        return None


def download_dataset(ref: str) -> str | None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    commit_hash = fetch_latest_commit_hash(ref)
    target_ref = commit_hash or ref
    zip_url = (
        f"https://raw.githubusercontent.com/jschler/ILElectionData/{target_ref}/{ZIP_REL_PATH}"
    )
    print(f"Downloading {zip_url} ...")
    req = urllib.request.Request(zip_url, headers={"User-Agent": "nlp-seminar-repro/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw_bytes = resp.read()
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        csv_members = [m for m in zf.namelist() if m.endswith("AllPosts201811_202003.csv")]
        if not csv_members:
            raise FileNotFoundError(f"Expected CSV not found inside zip: {zf.namelist()}")
        with zf.open(csv_members[0]) as src, RAW_CSV.open("wb") as dst:
            dst.write(src.read())
    print(f"Extracted CSV to {RAW_CSV}")
    return commit_hash


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and checksum ILElectionData posts CSV.")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download AllPosts201811_202003.csv.zip from GitHub if missing or to overwrite.",
    )
    parser.add_argument(
        "--ref",
        default=DEFAULT_REF,
        help="GitHub branch, tag, or commit hash for jschler/ILElectionData (default: master).",
    )
    parser.add_argument(
        "--commit-hash",
        default=None,
        help="Optional manually supplied commit hash to record in dataset_provenance.json.",
    )
    args = parser.parse_args()

    commit_hash = args.commit_hash
    if args.download:
        commit_hash = download_dataset(args.ref) or commit_hash
    elif not RAW_CSV.exists():
        print(
            f"Dataset not found at {RAW_CSV}.\n"
            f"Run: python scripts/download_data.py --download\n"
            f"Or manually download {ZIP_REL_PATH} from {REPO_URL} and extract to data/raw/.",
            file=sys.stderr,
        )
        return 1

    checksum = sha256_file(RAW_CSV)
    file_size = RAW_CSV.stat().st_size
    n_rows = count_csv_rows(RAW_CSV)
    if n_rows != EXPECTED_ROWS:
        raise AssertionError(f"Expected {EXPECTED_ROWS} rows, found {n_rows}.")

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "repository": REPO_URL,
        "archive_file": ZIP_REL_PATH,
        "local_path": "data/raw/AllPosts201811_202003.csv",
        "git_ref": args.ref,
        "commit_hash": commit_hash if commit_hash else "unverified_local_copy_set_via_--commit-hash_or_--download",
        "sha256": checksum,
        "size_bytes": file_size,
        "row_count": n_rows,
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    OUTPUT_JSON.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {RAW_CSV.name}: {n_rows} rows, {file_size:,} bytes, SHA-256={checksum[:16]}...")
    print(f"Wrote provenance record to {OUTPUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
