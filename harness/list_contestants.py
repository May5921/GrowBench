"""Print the CI matrix as JSON: python -m harness.list_contestants [subset]

subset: comma-separated anon ids or contestant ids; empty/all = everyone.
Used by .github/workflows/growbench.yml prepare job.
"""
import json
import sys

from .config import load_contestants


def select(subset):
    contestants = load_contestants()
    if not subset or subset.strip().lower() in ("all", "*"):
        return [c["anon"] for c in contestants]
    wanted = [s.strip() for s in subset.split(",") if s.strip()]
    by_key = {}
    for c in contestants:
        by_key[c["anon"]] = c["anon"]
        by_key[c["id"]] = c["anon"]
    unknown = [w for w in wanted if w not in by_key]
    if unknown:
        raise SystemExit("unknown contestants: %s" % unknown)
    return [by_key[w] for w in wanted]


if __name__ == "__main__":
    print(json.dumps({"contestant": select(sys.argv[1] if len(sys.argv) > 1 else "")}))
