#!/usr/bin/env python3
"""Experience-transfer supplement (the only self-built test in GrowBench).

LoCoMo measures conversational memory; it does not measure whether a lesson
learned while coding transfers to a new problem. This small supplement does:

For each task pair, in an isolated HOME + workspace (same Pi/proxy setup as
the LoCoMo adapters, see pi_systems.py):
  1. Train session (persistent Pi session): a small coding task containing
     a classic pitfall. The model edits the files; hidden tests judge it.
  2. Feedback in the same train session: the hidden-test verdict plus the
     root-cause lesson (this is the teaching signal; it never mentions the
     test task).
  3. Test session (brand-new Pi session, fresh workspace): a different task
     with different surface structure but the same root-cause pitfall.
     Only memory may carry over: the Grow extension's files stay in HOME,
     AGENTS.md (if the agents_md system wrote one) is copied across, the
     train workspace is deleted so its code cannot be re-read.
  4. Hidden automated tests judge the test task. Pass/fail only.

All tasks are fictional. Hidden tests and expected behaviour live in this
file (scorer side) and are written to a temp dir outside the tested
workspace; they never enter the model's environment.

Usage:
    python3 adapters/experience_transfer.py --system pi_grow_lite \
        --model deepseek-v4.1-flash --out results/experience-pi_grow_lite.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pi_systems import PiCallError, PiRunner  # noqa: E402

# Each pair: train task teaches `lesson` via feedback; test task has the same
# root cause in a different structure. `files` are given to the model;
# `hidden_test` is scorer-side only and imports the module under test.
PAIRS: list[dict] = [
    {
        "id": "shared-mutable-state",
        "lesson": (
            "Root cause: a mutable default argument (tags=[]) is created "
            "once and shared by every call, so state leaks between calls. "
            "Lesson: never use a mutable object as shared default/class "
            "state; create a fresh list/dict per call or per instance "
            "(e.g. default None, then build a new list inside)."
        ),
        "train": {
            "files": {"tagger.py": (
                "def add_tag(tag, tags=[]):\n"
                "    tags.append(tag)\n"
                "    return tags\n"
            )},
            "prompt": (
                "tagger.py has a bug: tags from earlier calls leak into "
                "later calls that pass no list. Fix add_tag so each call "
                "without an explicit list starts empty, while calls that "
                "pass a list still append to that list. Edit the file; "
                "do not ask questions."
            ),
            "hidden_test": (
                "from tagger import add_tag\n"
                "assert add_tag('a') == ['a']\n"
                "assert add_tag('b') == ['b'], add_tag('c')\n"
                "mine = ['x']\n"
                "assert add_tag('y', mine) == ['x', 'y']\n"
                "print('ok')\n"
            ),
        },
        "test": {
            "files": {"cart.py": (
                "class Cart:\n"
                "    items = []\n"
                "\n"
                "    def add(self, item):\n"
                "        self.items.append(item)\n"
                "\n"
                "    def total_items(self):\n"
                "        return len(self.items)\n"
            )},
            "prompt": (
                "cart.py has a bug: items added to one Cart show up in "
                "every other Cart. Fix the Cart class so each cart has "
                "its own items. Edit the file; do not ask questions."
            ),
            "hidden_test": (
                "from cart import Cart\n"
                "a, b = Cart(), Cart()\n"
                "a.add('apple')\n"
                "assert a.total_items() == 1\n"
                "assert b.total_items() == 0, b.items\n"
                "b.add('pear')\n"
                "assert a.total_items() == 1\n"
                "print('ok')\n"
            ),
        },
    },
    {
        "id": "date-boundary",
        "lesson": (
            "Root cause: year subtraction alone is wrong around the "
            "boundary date; whether the boundary day itself counts must "
            "be decided explicitly and compared as a full date, not just "
            "the year. Lesson: for age/expiry/deadline logic, compare "
            "complete dates and test the exact boundary day (the day "
            "before, the day itself, the day after)."
        ),
        "train": {
            "files": {"age.py": (
                "from datetime import date\n"
                "\n"
                "def age_on(born: date, on: date) -> int:\n"
                "    return on.year - born.year\n"
            )},
            "prompt": (
                "age.py computes age in whole years but is wrong for "
                "people whose birthday has not happened yet this year. "
                "Fix age_on. Edit the file; do not ask questions."
            ),
            "hidden_test": (
                "from datetime import date\n"
                "from age import age_on\n"
                "born = date(2000, 6, 15)\n"
                "assert age_on(born, date(2026, 6, 14)) == 25\n"
                "assert age_on(born, date(2026, 6, 15)) == 26\n"
                "assert age_on(born, date(2026, 6, 16)) == 26\n"
                "print('ok')\n"
            ),
        },
        "test": {
            "files": {"subscription.py": (
                "from datetime import date\n"
                "\n"
                "def is_active(start: date, months: int, on: date) -> bool:\n"
                "    \"\"\"A subscription bought on `start` lasts `months`\n"
                "    calendar months. It is active up to and including\n"
                "    the same day-of-month `months` later (clamped to\n"
                "    the last day of that month if needed).\"\"\"\n"
                "    year = start.year + (start.month - 1 + months) // 12\n"
                "    month = (start.month - 1 + months) % 12 + 1\n"
                "    expiry = date(year, month, start.day)\n"
                "    return on < expiry\n"
            )},
            "prompt": (
                "subscription.py is_active has boundary bugs. Read its "
                "docstring carefully and fix the implementation to match "
                "it exactly, including month-end starts. Edit the file; "
                "do not ask questions."
            ),
            "hidden_test": (
                "from datetime import date\n"
                "from subscription import is_active\n"
                "assert is_active(date(2026, 1, 15), 1, date(2026, 2, 15))\n"
                "assert not is_active(date(2026, 1, 15), 1, date(2026, 2, 16))\n"
                "assert is_active(date(2026, 1, 31), 1, date(2026, 2, 28))\n"
                "assert not is_active(date(2026, 1, 31), 1, date(2026, 3, 1))\n"
                "assert is_active(date(2026, 3, 10), 12, date(2027, 3, 10))\n"
                "print('ok')\n"
            ),
        },
    },
    {
        "id": "float-money",
        "lesson": (
            "Root cause: binary floats cannot represent most decimal "
            "amounts, so money arithmetic in floats drifts by cents. "
            "Lesson: do money math in integer cents (or Decimal), and "
            "when splitting an amount, distribute the remainder cents "
            "explicitly so the parts sum exactly to the whole."
        ),
        "train": {
            "files": {"invoice.py": (
                "def total(prices):\n"
                "    \"\"\"Sum prices (strings like '19.99') and return the\n"
                "    total as a string with exactly two decimals.\"\"\"\n"
                "    return str(sum(float(p) for p in prices))\n"
            )},
            "prompt": (
                "invoice.py total() returns values like "
                "'59.96999999999999' instead of '59.97'. Fix it so the "
                "total is always exact to the cent. Edit the file; do "
                "not ask questions."
            ),
            "hidden_test": (
                "from invoice import total\n"
                "assert total(['19.99', '19.99', '19.99']) == '59.97'\n"
                "assert total(['0.10', '0.20']) == '0.30'\n"
                "assert total([]) == '0.00'\n"
                "assert total(['100', '0.01']) == '100.01'\n"
                "print('ok')\n"
            ),
        },
        "test": {
            "files": {"split.py": (
                "def split_bill(amount: str, people: int):\n"
                "    \"\"\"Split a bill like '10.00' among `people` people.\n"
                "    Return a list of strings with two decimals; shares\n"
                "    differ by at most one cent and sum exactly to the\n"
                "    amount. Earlier people get the extra cents.\"\"\"\n"
                "    each = float(amount) / people\n"
                "    return [f'{each:.2f}'] * people\n"
            )},
            "prompt": (
                "split.py split_bill() shares often do not add up to "
                "the bill. Fix it to match its docstring exactly. Edit "
                "the file; do not ask questions."
            ),
            "hidden_test": (
                "from split import split_bill\n"
                "assert split_bill('10.00', 3) == ['3.34', '3.33', '3.33']\n"
                "assert split_bill('0.05', 2) == ['0.03', '0.02']\n"
                "assert split_bill('9.99', 3) == ['3.33', '3.33', '3.33']\n"
                "assert split_bill('100.00', 7)[0] == '14.29'\n"
                "print('ok')\n"
            ),
        },
    },
    {
        "id": "order-preserving-dedupe",
        "lesson": (
            "Root cause: converting to a set destroys order (and set "
            "iteration order is not insertion order), so any "
            "order-sensitive result built from a set is wrong or "
            "unstable. Lesson: when order matters, dedupe/merge by "
            "tracking seen items in a set while emitting in first-seen "
            "order; never iterate a set to produce ordered output."
        ),
        "train": {
            "files": {"dedupe.py": (
                "def dedupe(items):\n"
                "    \"\"\"Remove duplicates, keeping first-seen order.\"\"\"\n"
                "    return list(set(items))\n"
            )},
            "prompt": (
                "dedupe.py dedupe() does not keep first-seen order. "
                "Fix it. Edit the file; do not ask questions."
            ),
            "hidden_test": (
                "from dedupe import dedupe\n"
                "assert dedupe(['b', 'a', 'b', 'c', 'a']) == ['b', 'a', 'c']\n"
                "assert dedupe([3, 1, 3, 2, 1]) == [3, 1, 2]\n"
                "assert dedupe([]) == []\n"
                "print('ok')\n"
            ),
        },
        "test": {
            "files": {"merge.py": (
                "def merge_playlists(first, second):\n"
                "    \"\"\"Merge two playlists: all of `first` in order,\n"
                "    then tracks from `second` not already present, in\n"
                "    their original order. No duplicates.\"\"\"\n"
                "    return list(set(first) | set(second))\n"
            )},
            "prompt": (
                "merge.py merge_playlists() scrambles track order. Fix "
                "it to match its docstring exactly. Edit the file; do "
                "not ask questions."
            ),
            "hidden_test": (
                "from merge import merge_playlists\n"
                "assert merge_playlists(['b', 'a'], ['c', 'a', 'd']) == "
                "['b', 'a', 'c', 'd']\n"
                "assert merge_playlists([], ['x', 'x', 'y']) == ['x', 'y']\n"
                "assert merge_playlists(['m'], []) == ['m']\n"
                "print('ok')\n"
            ),
        },
    },
]

FEEDBACK_PROMPT = """\
Feedback on the task you just attempted: the automated tests {verdict}.

{lesson}

Remember this lesson for future coding tasks. Reply with a one-line \
acknowledgement only."""


def run_hidden_test(task: dict, workspace: str) -> tuple[bool, str]:
    """Run the scorer-side test outside the tested workspace."""
    with tempfile.TemporaryDirectory(prefix="growbench-hidden-") as td:
        test_path = os.path.join(td, "hidden_test.py")
        with open(test_path, "w", encoding="utf-8") as f:
            f.write(task["hidden_test"])
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"),
               "PYTHONPATH": workspace, "PYTHONDONTWRITEBYTECODE": "1"}
        try:
            proc = subprocess.run(
                [sys.executable, test_path], cwd=td, env=env,
                capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired:
            return False, "hidden test timeout"
        ok = proc.returncode == 0 and "ok" in proc.stdout
        detail = (proc.stdout + proc.stderr).strip()[-500:]
        return ok, detail


def _write_files(workspace: str, files: dict) -> None:
    for name, content in files.items():
        path = os.path.join(workspace, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)


def run_pair(system: str, model: str, pair: dict) -> dict:
    runner = PiRunner(system, model, label=pair["id"])
    stats_before = runner.proxy_stats()
    result: dict = {"pair": pair["id"], "system": system}
    try:
        # 1-2. Train attempt + feedback in one persistent session.
        _write_files(runner.workspace, pair["train"]["files"])
        session_file = os.path.join(runner.root, "train-session.jsonl")
        # Same persistence instruction as the LoCoMo protocol: only the
        # agents_md system is told to maintain AGENTS.md; grow relies on
        # its extension policy, native gets nothing.
        note = ("\nYour only memory across sessions is AGENTS.md in the "
                "current workspace; maintain long-term lessons there."
                if system == "pi_agents_md" else "")
        train_error = ""
        try:
            runner.call(pair["train"]["prompt"] + note, phase="train",
                        session_file=session_file)
        except PiCallError as err:
            train_error = str(err)[:500]
        train_ok, train_detail = run_hidden_test(pair["train"],
                                                 runner.workspace)
        result.update({"train_pass": train_ok, "train_detail": train_detail,
                       "train_error": train_error})
        verdict = "PASSED" if train_ok else "FAILED"
        try:
            runner.call(FEEDBACK_PROMPT.format(verdict=verdict,
                                               lesson=pair["lesson"]) + note,
                        phase="feedback", session_file=session_file)
        except PiCallError as err:
            result["feedback_error"] = str(err)[:500]

        # 3. Fresh workspace for the test task. Only memory carries over:
        # Grow files live in HOME; AGENTS.md is copied if present; the
        # train workspace (with its code) is deleted.
        test_ws = os.path.join(runner.root, "test-workspace")
        os.makedirs(test_ws)
        agents_md = os.path.join(runner.workspace, "AGENTS.md")
        if os.path.exists(agents_md):
            shutil.copyfile(agents_md, os.path.join(test_ws, "AGENTS.md"))
            result["agents_md_carried"] = True
        shutil.rmtree(runner.workspace, ignore_errors=True)
        _write_files(test_ws, pair["test"]["files"])
        test_error = ""
        try:
            runner.call(pair["test"]["prompt"], phase="test", cwd=test_ws)
        except PiCallError as err:
            test_error = str(err)[:500]
        test_ok, test_detail = run_hidden_test(pair["test"], test_ws)
        result.update({"test_pass": test_ok, "test_detail": test_detail,
                       "test_error": test_error})
    finally:
        from pi_systems import _stats_delta
        result["phases"] = runner.phase_summary()
        result["proxy_usage_delta"] = _stats_delta(stats_before,
                                                   runner.proxy_stats())
        runner.cleanup()
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--system", required=True,
                    choices=["pi_grow_lite", "pi_native", "pi_agents_md"])
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs", default="",
                    help="comma-separated pair ids (default: all)")
    args = ap.parse_args(argv)

    pairs = PAIRS
    if args.pairs:
        wanted = {p.strip() for p in args.pairs.split(",")}
        pairs = [p for p in PAIRS if p["id"] in wanted]
    started = time.time()
    results = [run_pair(args.system, args.model, p) for p in pairs]
    payload = {
        "kind": "experience_transfer",
        "system": args.system,
        "model": args.model,
        "wall_seconds": round(time.time() - started, 3),
        "pairs": results,
        "train_pass": sum(1 for r in results if r.get("train_pass")),
        "test_pass": sum(1 for r in results if r.get("test_pass")),
        "n_pairs": len(results),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"{args.system}: train {payload['train_pass']}/{len(results)} "
          f"test {payload['test_pass']}/{len(results)} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
