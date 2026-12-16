#!/usr/bin/env python3
"""Slice one LoCoMo conversation out of the official locomo10.json.

The dataset is the official LoCoMo test set, downloaded from the same URL
MemEval uses (agents_memory/locomo.py LOCOMO_URL). Slicing only selects
conversations by index so CI matrix shards each run one conversation via
MemEval's ``--data-file``; conversation content is never modified.

Usage:
    python3 adapters/slice_locomo.py --index 0 --out data/conv-0.json
    python3 adapters/slice_locomo.py --index 0,1,2 --out data/subset.json
    python3 adapters/slice_locomo.py --list   # sample_ids + QA counts only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request

# Same official URL as MemEval agents_memory/locomo.py (pinned 807ae6d).
LOCOMO_URL = (
    "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
)


def load_locomo(cache_path: str | None = None) -> list:
    """Load locomo10.json from cache if present, else download it."""
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            return json.load(f)
    print(f"Downloading LoCoMo dataset from {LOCOMO_URL}...", file=sys.stderr)
    raw = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(LOCOMO_URL, timeout=120) as resp:
                raw = resp.read()
            break
        except Exception as err:  # transient network failure: retry
            print(f"download attempt {attempt + 1} failed: {err}",
                  file=sys.stderr)
            if attempt == 2:
                raise
    data = json.loads(raw.decode("utf-8"))
    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        with open(cache_path, "wb") as f:
            f.write(raw)
    return data


def slice_conversations(data: list, indexes: list[int]) -> list:
    if not isinstance(data, list):
        raise ValueError("locomo10.json is expected to be a list of conversations")
    out = []
    for i in indexes:
        if not 0 <= i < len(data):
            raise IndexError(
                f"index {i} out of range: dataset has {len(data)} conversations")
        out.append(data[i])
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", default="0",
                    help="comma-separated conversation indexes (default 0)")
    ap.add_argument("--out", help="output data file (JSON list, LoCoMo format)")
    ap.add_argument("--cache", default="data/locomo10.json",
                    help="cache path for the full official file")
    ap.add_argument("--list", action="store_true",
                    help="print index/sample_id/QA count and exit")
    args = ap.parse_args(argv)

    data = load_locomo(args.cache)
    if args.list:
        for i, conv in enumerate(data):
            print(f"{i}\t{conv.get('sample_id', '?')}\t{len(conv.get('qa', []))} QA")
        return 0
    if not args.out:
        ap.error("--out is required unless --list is given")
    indexes = [int(x) for x in args.index.split(",") if x.strip() != ""]
    sliced = slice_conversations(data, indexes)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sliced, f, ensure_ascii=False)
    digest = hashlib.sha256(
        json.dumps(sliced, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()[:16]
    print(f"wrote {args.out}: indexes={indexes} "
          f"sample_ids={[c.get('sample_id') for c in sliced]} "
          f"qa={[len(c.get('qa', [])) for c in sliced]} sha256[:16]={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
