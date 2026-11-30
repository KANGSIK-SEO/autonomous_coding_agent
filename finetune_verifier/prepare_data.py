#!/usr/bin/env python3
"""
prepare_data.py -- build a balanced vulnerable/safe training set from
Denash/cevud-training-dataset (a function-level Python vulnerability
corpus derived from CVEfixes).

This dataset needed real fixing before it was usable, confirmed by hand
(not assumed):
  - Its "train.parquet" file is actually JSON, not Parquet. `datasets.
    load_dataset()` fails on it outright (ArrowInvalid: magic bytes not
    found). We download and parse it as JSON instead.
  - As published, every one of its 488 samples is labeled 1
    (vulnerable) -- there are no negative examples in the file at all.
    Every sample does carry a `fixed_code` field (the patched version of
    the same function), so this script builds the negative class itself:
    source_code -> label 1, fixed_code -> label 0, for every sample that
    has both non-empty (all 488 did, in the snapshot checked here).

That gives 976 labeled examples (488 vulnerable + 488 fixed) across 95
distinct CWE categories -- small, but real and balanced by construction.

Usage:
    pip install huggingface_hub
    python prepare_data.py --out ./data
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "Denash/cevud-training-dataset"
REPO_FILE = "data/train.parquet"  # actually JSON despite the extension -- see module docstring
MIN_CODE_LEN = 20  # drop trivially short fragments that carry no real signal


def load_raw() -> list[dict]:
    path = hf_hub_download(repo_id=REPO_ID, filename=REPO_FILE, repo_type="dataset")
    with open(path) as f:
        return json.load(f)


def build_pairs(raw: list[dict]) -> list[dict]:
    rows = []
    for project in raw:
        for sample in project.get("samples", []):
            vuln = (sample.get("source_code") or "").strip()
            fixed = (sample.get("fixed_code") or "").strip()
            if len(vuln) >= MIN_CODE_LEN and vuln != fixed:
                rows.append({
                    "text": vuln,
                    "label": 1,
                    "cwe": sample.get("vulnerability_type"),
                    "sample_id": sample.get("sample_id"),
                })
            if len(fixed) >= MIN_CODE_LEN and vuln != fixed:
                rows.append({
                    "text": fixed,
                    "label": 0,
                    "cwe": sample.get("vulnerability_type"),
                    "sample_id": sample.get("sample_id") + "::fixed",
                })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="./data")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[prepare_data] downloading {REPO_ID} ...")
    raw = load_raw()
    rows = build_pairs(raw)
    print(f"[prepare_data] built {len(rows)} labeled rows "
          f"({sum(r['label'] for r in rows)} vulnerable, "
          f"{sum(1 - r['label'] for r in rows)} fixed/safe)")

    random.Random(args.seed).shuffle(rows)
    n_val = max(1, int(len(rows) * args.val_fraction))
    val, train = rows[:n_val], rows[n_val:]

    for name, split in (("train", train), ("validation", val)):
        path = out_dir / f"{name}.jsonl"
        with path.open("w") as f:
            for row in split:
                f.write(json.dumps(row) + "\n")
        print(f"[prepare_data] wrote {len(split)} rows to {path}")


if __name__ == "__main__":
    main()
