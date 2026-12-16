#!/usr/bin/env python3
"""Aggregate GrowBench shard artifacts into a Markdown report + leaderboard.

Reads, recursively under --artifacts:
  * MemEval per-shard result JSONs (``<system>_<tag>_results.json`` with
    ``system``/``summary``/``results`` keys, written by MemEval's runner)
  * adapter sidecars (``sidecar-<system>-<sample_id>.json``: Pi calls,
    wall time, proxy token usage, failures)
  * experience-transfer JSONs (``kind: experience_transfer``)

Only systems that actually ran appear. Mock runs (proxy stats say so) are
reported but excluded from the leaderboard. F1 headline is the
conversation-mean, matching MemEval's summary; pooled F1 is also shown.

Usage:
    python3 adapters/aggregate.py --artifacts artifacts --out .
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict


def _load_json(path: str):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def collect(artifacts_dir: str) -> dict:
    systems: dict[str, dict] = {}
    experience: dict[str, dict] = {}

    def entry(name: str) -> dict:
        return systems.setdefault(name, {
            "rows": [], "sidecars": [], "conversations": set(),
            "model": None, "mock": False,
        })

    for path in sorted(glob.glob(os.path.join(artifacts_dir, "**", "*.json"),
                                 recursive=True)):
        data = _load_json(path)
        if not isinstance(data, dict):
            continue
        if data.get("kind") == "experience_transfer":
            experience[data["system"]] = data
        elif "results" in data and "summary" in data and "system" in data:
            e = entry(data["system"])
            e["rows"].extend(data["results"])
            e["model"] = data.get("llm_model") or e["model"]
            for sid in (data["summary"].get("per_conversation") or {}):
                e["conversations"].add(sid)
        elif os.path.basename(path).startswith("sidecar-") and "phases" in data:
            e = entry(data["system"])
            e["sidecars"].append(data)
            usage = data.get("proxy_usage_delta") or {}
            if usage.get("mock"):
                e["mock"] = True
    return {"systems": systems, "experience": experience}


def summarize(e: dict) -> dict:
    rows = e["rows"]
    by_conv: dict[str, list[float]] = defaultdict(list)
    by_cat: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by_conv[str(r.get("sample_id"))].append(float(r.get("f1", 0)))
        by_cat[str(r.get("category_name", "?"))].append(float(r.get("f1", 0)))
    conv_means = [sum(v) / len(v) for v in by_conv.values() if v]
    tokens = calls = 0
    wall = 0.0
    pi_calls = qa_failed = ingest_failed = 0
    for s in e["sidecars"]:
        usage = s.get("proxy_usage_delta") or {}
        tokens += usage.get("total_tokens", 0) or 0
        calls += usage.get("calls", 0) or 0
        wall += s.get("wall_seconds", 0) or 0
        for phase in (s.get("phases") or {}).values():
            pi_calls += phase.get("pi_calls", 0)
        qa_failed += len(s.get("qa_failures") or [])
        ingest_failed += len(s.get("ingest_failures") or [])
    return {
        "f1_conv_mean": (sum(conv_means) / len(conv_means)) if conv_means else None,
        "f1_pooled": (sum(r.get("f1", 0) for r in rows) / len(rows)) if rows else None,
        "n_questions": len(rows),
        "n_conversations": len(by_conv),
        "by_category": {c: {"f1": sum(v) / len(v), "n": len(v)}
                        for c, v in sorted(by_cat.items())},
        "total_tokens": tokens,
        "proxy_calls": calls,
        "pi_calls": pi_calls,
        "wall_seconds": round(wall, 1),
        "qa_failed": qa_failed,
        "ingest_failed": ingest_failed,
        "mock": e["mock"],
        "model": e["model"],
    }


BLOCK_MARKERS = ("Sorry, you have been blocked", "cf-error-details",
                 "error code: 1010", "Attention Required! | Cloudflare")


def invalid_reasons(collected: dict, summaries: dict) -> dict:
    """Fake-success guard: a run whose model calls never landed (e.g.
    Cloudflare block page scored as predictions, tokens=0) is INVALID,
    never ranked. Mock runs are exempt (already excluded)."""
    out = {}
    for name, s in summaries.items():
        if s["mock"]:
            continue
        reasons = []
        if s["n_questions"] and s["total_tokens"] == 0:
            reasons.append("tokens=0 with %d questions answered" % s["n_questions"])
        blocked = sum(1 for r in collected["systems"][name]["rows"]
                      if any(m in str(r.get("predicted") or "")
                             for m in BLOCK_MARKERS))
        if blocked:
            reasons.append("%d predictions are upstream block pages" % blocked)
        if reasons:
            out[name] = reasons
    return out


def failure_cases(rows: list[dict], limit: int = 5) -> list[dict]:
    worst = sorted(rows, key=lambda r: float(r.get("f1", 0)))[:limit]
    return [{"sample_id": r.get("sample_id"),
             "category": r.get("category_name"),
             "question": r.get("question"),
             "ground_truth": r.get("ground_truth"),
             "predicted": r.get("predicted"),
             "f1": r.get("f1")} for r in worst]


def build_report(collected: dict) -> tuple[str, dict]:
    summaries = {name: summarize(e)
                 for name, e in collected["systems"].items()
                 if e["rows"] or e["sidecars"]}
    invalid = invalid_reasons(collected, summaries)
    ranked = sorted(
        ((n, s) for n, s in summaries.items()
         if not s["mock"] and n not in invalid
         and s["f1_conv_mean"] is not None),
        key=lambda kv: kv[1]["f1_conv_mean"], reverse=True)
    leaderboard = {
        "ranked_by": "LoCoMo F1 (conversation mean), MemEval scoring",
        "systems": [{"rank": i + 1, "system": name, **summary}
                    for i, (name, summary) in enumerate(ranked)],
        "experience_transfer": {
            name: {"train_pass": d.get("train_pass"),
                   "test_pass": d.get("test_pass"),
                   "n_pairs": d.get("n_pairs")}
            for name, d in collected["experience"].items()},
        "mock_systems_excluded": [n for n, s in summaries.items() if s["mock"]],
        "invalid_systems_excluded": invalid,
    }

    lines = ["# GrowBench report", ""]
    if invalid:
        lines += ["> **INVALID RUN** — model calls did not land; excluded "
                  "from the leaderboard: "
                  + "; ".join("%s (%s)" % (n, ", ".join(r))
                              for n, r in sorted(invalid.items())), ""]
    if leaderboard["mock_systems_excluded"]:
        lines += ["> MOCK run detected for: "
                  + ", ".join(leaderboard["mock_systems_excluded"])
                  + " — excluded from the leaderboard.", ""]
    lines += ["## Leaderboard (LoCoMo F1, MemEval scoring)", "",
              "| Rank | System | F1 (conv mean) | F1 (pooled) | Questions | "
              "Conversations | Tokens | Pi calls | Wall (s) | QA failed |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for i, (name, s) in enumerate(ranked):
        lines.append(
            f"| {i + 1} | {name} | {s['f1_conv_mean']:.3f} | "
            f"{s['f1_pooled']:.3f} | {s['n_questions']} | "
            f"{s['n_conversations']} | {s['total_tokens']} | {s['pi_calls']} | "
            f"{s['wall_seconds']} | {s['qa_failed']} |")
    if not ranked:
        lines.append("| - | (no real runs) | - | - | - | - | - | - | - | - |")
    lines.append("")

    for name in sorted(summaries):
        s = summaries[name]
        lines += [f"## {name}" + (" (MOCK)" if s["mock"] else ""), "",
                  f"- Model: {s['model']}; ingest failures: "
                  f"{s['ingest_failed']}; QA failures (empty answer): "
                  f"{s['qa_failed']}",
                  "", "| Category | F1 | N |", "|---|---|---|"]
        for cat, cs in s["by_category"].items():
            lines.append(f"| {cat} | {cs['f1']:.3f} | {cs['n']} |")
        lines += ["", "Worst cases:", ""]
        for case in failure_cases(collected["systems"][name]["rows"]):
            lines.append(
                f"- [{case['category']}] Q: {case['question']} | "
                f"expected: {case['ground_truth']!r} | "
                f"predicted: {str(case['predicted'])[:300]!r} | "
                f"F1={case['f1']:.3f}")
        lines.append("")

    if collected["experience"]:
        lines += ["## Experience transfer (supplement)", "",
                  "| System | Train pass | Test pass | Pairs |",
                  "|---|---|---|---|"]
        for name, d in sorted(collected["experience"].items()):
            lines.append(f"| {name} | {d.get('train_pass')} | "
                         f"{d.get('test_pass')} | {d.get('n_pairs')} |")
        lines.append("")
        for name, d in sorted(collected["experience"].items()):
            for pair in d.get("pairs", []):
                lines.append(
                    f"- {name} / {pair.get('pair')}: "
                    f"train={'pass' if pair.get('train_pass') else 'FAIL'} "
                    f"test={'pass' if pair.get('test_pass') else 'FAIL'}")
        lines.append("")
    return "\n".join(lines) + "\n", leaderboard


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--out", default=".")
    args = ap.parse_args(argv)
    collected = collect(args.artifacts)
    report, leaderboard = build_report(collected)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "report.md"), "w", encoding="utf-8") as f:
        f.write(report)
    with open(os.path.join(args.out, "leaderboard.json"), "w",
              encoding="utf-8") as f:
        json.dump(leaderboard, f, indent=2, ensure_ascii=False)
    print(f"systems={sorted(collected['systems'])} "
          f"experience={sorted(collected['experience'])} -> "
          f"{args.out}/report.md, {args.out}/leaderboard.json")
    invalid = leaderboard.get("invalid_systems_excluded") or {}
    if invalid:
        print("INVALID RUN, not ranked: %s" % invalid)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
