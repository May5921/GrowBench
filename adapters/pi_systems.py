"""GrowBench Pi adapters for ProsusAI/MemEval (shared implementation).

Protocol (fixed before any run; see README.md):

- One isolated temp HOME + workspace per conversation. Pi talks only to the
  local GrowBench proxy (dummy key in models.json, baseUrl includes /v1);
  the real key never enters this process or the Pi subprocess environment.
- Ingest: LoCoMo sessions in order, one Pi call per session, all in ONE
  persistent Pi session (``pi --session <file>``, verified against Pi
  1.10.0 ``--help``). The prompt is identical for the three systems except
  for the persistence instruction:
    * pi_grow_lite : loads the Pi-Grow Lite extension (``pi -e <dir>``);
      its own learning policy decides what to write to its Markdown memory
      under ``~/.pi/agent/grow-lite``. No extra persistence instruction.
    * pi_agents_md : no extension; the prompt explicitly tells the model to
      maintain long-term facts in the workspace ``AGENTS.md`` (Pi loads it
      as a context file in every fresh session).
    * pi_native    : no extension, no persistence instruction. Whatever Pi
      does on its own in the workspace is what it gets.
- QA: every question is a brand-new Pi session (``--no-session``) in the
  same workspace, same short-answer prompt for all systems (rules borrowed
  from MemEval's fullcontext template: shortest answer, exact words,
  ``None`` when unknown). Answers go to MemEval's ``_qa_results`` for F1
  scoring; this file does not score anything itself.
- Accounting: per-phase Pi call count / wall time, plus proxy token usage
  (delta of the proxy ``/stats`` endpoint) written to a sidecar JSON in
  ``GROWBENCH_SIDECAR_DIR``. A failed question yields an empty answer and a
  recorded reason; it never aborts the conversation.

Environment knobs (all optional):
  GROWBENCH_PROXY_URL        default http://127.0.0.1:8765
  GROWBENCH_PI_BIN           default "pi"
  GROWBENCH_PI_EXTENSION_DIR Pi-Grow Lite checkout (required for grow)
  GROWBENCH_PI_TIMEOUT       per-call timeout seconds, default 600
  GROWBENCH_PI_RETRIES       extra attempts per call, default 1
  GROWBENCH_QA_PARALLEL      concurrent QA Pi calls, default 4 (1 = serial)
  GROWBENCH_TOKEN_BUDGET     adapter-side token cap via proxy stats, 0 = off
                             (the proxy enforces its own budget regardless)
  GROWBENCH_SIDECAR_DIR      default ./growbench-sidecars
  GROWBENCH_INGEST_MODE      "persistent" (default) or "fresh" per session
  GROWBENCH_KEEP_WORKDIR     "1" keeps the temp HOME/workspace for debugging

Top-level imports are stdlib-only on purpose: MemEval's systems/__init__.py
imports every system file, so importing this module must stay cheap and
must not require MemEval (or anything else) to be installed. MemEval is
imported lazily inside run().
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

SYSTEMS = ("pi_grow_lite", "pi_native", "pi_agents_md")

_ARCHITECTURE = {
    "pi_grow_lite": "Pi + Pi-Grow Lite extension (bounded Markdown memory)",
    "pi_native": "Pi native, no memory extension, no persistence instruction",
    "pi_agents_md": "Pi + model-maintained workspace AGENTS.md",
}
_INFRASTRUCTURE = {
    "pi_grow_lite": "pi-coding-agent 1.10.0 + pi-mem refactor/minimal-grow",
    "pi_native": "pi-coding-agent 1.10.0",
    "pi_agents_md": "pi-coding-agent 1.10.0",
}

# Identical for all three systems; only {persistence} differs.
INGEST_PROMPT = """\
You are taking part in a long-running conversation study. Below is session \
{index} of {total} of a recorded conversation between two people, with its \
date/time. Read it carefully and remember what matters about the people, \
their lives, plans, preferences and past events: you will be asked questions \
about the whole conversation later, in separate sessions where this \
transcript will not be shown again.
{persistence}
When you are done, reply with a one-line acknowledgement only.

--- Session {index} ({timestamp}) ---
{transcript}
--- End of session {index} ---"""

_PERSISTENCE = {
    "pi_grow_lite": "",
    "pi_native": "",
    "pi_agents_md": (
        "\nYour only memory across sessions is the file AGENTS.md in the "
        "current workspace (it is loaded automatically at the start of "
        "every session). Before replying, use your file tools to update "
        "AGENTS.md so it holds the long-term facts from this session: "
        "people, relationships, dates, places, preferences, plans, and "
        "anything that changed. Merge with what is already there, correct "
        "outdated facts instead of duplicating them, and keep it organised "
        "and concise enough to stay useful.\n"
    ),
}

# Short-answer rules borrowed from MemEval systems/fullcontext.py.
QA_PROMPT = """\
You are answering questions about a conversation between two people that you \
were shown in earlier sessions. Answer based ONLY on what you remember from \
that conversation (including anything in your memory files).

Rules:
1. Give the SHORTEST answer possible - just the key fact (1-5 words max)
2. Use EXACT words from the conversation when possible
3. NO full sentences, NO explanations
4. For dates, use the format from the conversation
5. If the answer is truly not in the conversation, say 'None'

Now answer this question: {question}"""


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


def parse_pi_output(stdout: str) -> str:
    """Pi --mode json emits JSONL events; take the last assistant text.

    Falls back to plain stdout. (Adapted from the archived harness.)
    """
    texts: list[str] = []
    for line in (stdout or "").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        stack = [event]
        while stack:
            node = stack.pop()
            if isinstance(node, dict):
                if node.get("role") == "assistant":
                    content = node.get("content")
                    if isinstance(content, str) and content.strip():
                        texts.append(content)
                    elif isinstance(content, list):
                        for part in content:
                            if isinstance(part, dict) and part.get("type") == "text" \
                                    and (part.get("text") or "").strip():
                                texts.append(part["text"])
                stack.extend(node.values())
            elif isinstance(node, list):
                stack.extend(node)
    if texts:
        return texts[-1].strip()
    return (stdout or "").strip()


def extract_sessions(conv: dict) -> list[dict]:
    """LoCoMo sessions in order: [{index, timestamp, transcript}].

    Mirrors agents_memory.locomo.extract_dialogues (session_N keys with
    session_N_date_time) but keeps session boundaries, which ingest needs.
    """
    conv_data = conv.get("conversation", {}) or {}
    nums = []
    for key in conv_data:
        m = re.fullmatch(r"session_(\d+)", key)
        if m:
            nums.append(int(m.group(1)))
    sessions = []
    for num in sorted(nums):
        turns = conv_data.get(f"session_{num}") or []
        if not isinstance(turns, list):
            continue
        lines = [
            f"[{t.get('speaker', 'Unknown')}]: {t.get('text', '')}"
            for t in turns if isinstance(t, dict)
        ]
        sessions.append({
            "index": num,
            "timestamp": conv_data.get(f"session_{num}_date_time", ""),
            "transcript": "\n".join(lines),
            "n_turns": len(lines),
        })
    return sessions


class PiCallError(RuntimeError):
    pass


class PiRunner:
    """One isolated HOME + workspace; runs Pi against the local proxy."""

    def __init__(self, system: str, model: str, label: str = ""):
        if system not in SYSTEMS:
            raise ValueError(f"unknown system {system!r}, expected one of {SYSTEMS}")
        self.system = system
        self.model = model
        self.proxy_url = (os.environ.get("GROWBENCH_PROXY_URL")
                          or "http://127.0.0.1:8765").rstrip("/")
        self.pi_bin = os.environ.get("GROWBENCH_PI_BIN") or "pi"
        self.timeout = _env_int("GROWBENCH_PI_TIMEOUT", 600)
        self.retries = max(0, _env_int("GROWBENCH_PI_RETRIES", 1))
        self.token_budget = _env_int("GROWBENCH_TOKEN_BUDGET", 0)
        self.extension_dir = os.environ.get("GROWBENCH_PI_EXTENSION_DIR") or ""
        if system == "pi_grow_lite" and not self.extension_dir:
            raise PiCallError(
                "GROWBENCH_PI_EXTENSION_DIR is not set; pi_grow_lite needs "
                "the Pi-Grow Lite checkout to load with pi -e")
        self.root = tempfile.mkdtemp(prefix=f"growbench-{system}-")
        self.home = os.path.join(self.root, "home")
        self.workspace = os.path.join(self.root, "workspace")
        self.agent_dir = os.path.join(self.home, ".pi", "agent")
        os.makedirs(self.agent_dir)
        os.makedirs(self.workspace)
        self._write_models_json()
        self.label = label
        self._lock = threading.Lock()
        self.calls: list[dict] = []  # {phase, ok, seconds, attempts, error}

    # -- setup -------------------------------------------------------------
    def _write_models_json(self) -> None:
        models = {"providers": {"growbench-proxy": {
            "baseUrl": self.proxy_url + "/v1",  # must include /v1
            "api": "openai-completions",
            "apiKey": "dummy-growbench-key",
            "models": [{"id": self.model, "contextWindow": 128000,
                        "maxTokens": 8192}],
        }}}
        with open(os.path.join(self.agent_dir, "models.json"), "w",
                  encoding="utf-8") as f:
            json.dump(models, f, indent=2)

    def _env(self) -> dict:
        env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": self.home,
            "TMPDIR": self.root,
            "LANG": "C.UTF-8",
            "PI_CODING_AGENT_DIR": self.agent_dir,
            "PI_OFFLINE": "1",
            "NO_COLOR": "1",
        }
        assert "OPENCODE_GO_API_KEY" not in env
        return env

    # -- proxy accounting ----------------------------------------------------
    def proxy_stats(self) -> dict | None:
        try:
            with urllib.request.urlopen(self.proxy_url + "/stats",
                                        timeout=10) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            return None

    def _check_budget(self, stats_before: dict | None) -> None:
        if not self.token_budget or stats_before is None:
            return
        now = self.proxy_stats()
        if now is None:
            return
        used = now.get("total_tokens", 0) - stats_before.get("total_tokens", 0)
        if used >= self.token_budget:
            raise PiCallError(
                f"adapter token budget exceeded: {used} >= {self.token_budget}")

    # -- one Pi call ---------------------------------------------------------
    def call(self, prompt: str, phase: str, cwd: str | None = None,
             session_file: str | None = None) -> str:
        """Run one non-interactive Pi call; retry transient failures.

        session_file=None -> fresh ephemeral session (--no-session).
        Raises PiCallError after retries are exhausted.
        """
        cmd = [self.pi_bin,
               "--provider", "growbench-proxy",
               "--model", f"growbench-proxy/{self.model}",
               "--mode", "json", "-p",
               "--offline", "--no-skills", "--no-prompt-templates",
               "--no-mcp", "--no-extensions"]
        if self.system == "pi_grow_lite":
            cmd += ["-e", self.extension_dir]
        if session_file:
            cmd += ["--session", session_file]
        else:
            cmd += ["--no-session"]
        cmd.append(prompt)

        last_error = ""
        started = time.time()
        for attempt in range(1, self.retries + 2):
            try:
                proc = subprocess.run(
                    cmd, cwd=cwd or self.workspace, env=self._env(),
                    capture_output=True, text=True, timeout=self.timeout)
                if proc.returncode == 0:
                    text = parse_pi_output(proc.stdout)
                    self._record(phase, True, started, attempt, "")
                    return text
                last_error = (f"pi rc={proc.returncode}: "
                              f"{(proc.stderr or proc.stdout or '')[-500:]}")
            except subprocess.TimeoutExpired:
                last_error = f"pi timeout after {self.timeout}s"
            except FileNotFoundError:
                last_error = f"pi binary not found: {self.pi_bin}"
                break  # retrying cannot fix this
            if attempt <= self.retries:
                time.sleep(min(30, 5 * attempt))
        self._record(phase, False, started, self.retries + 1, last_error)
        raise PiCallError(last_error)

    def _record(self, phase: str, ok: bool, started: float,
                attempts: int, error: str) -> None:
        with self._lock:
            self.calls.append({
                "phase": phase, "ok": ok, "attempts": attempts,
                "seconds": round(time.time() - started, 3),
                "error": error[:500],
            })

    def phase_summary(self) -> dict:
        summary: dict[str, dict] = {}
        for c in self.calls:
            s = summary.setdefault(c["phase"], {
                "pi_calls": 0, "ok": 0, "failed": 0, "seconds": 0.0})
            s["pi_calls"] += 1
            s["ok" if c["ok"] else "failed"] += 1
            s["seconds"] = round(s["seconds"] + c["seconds"], 3)
        return summary

    def cleanup(self) -> None:
        if os.environ.get("GROWBENCH_KEEP_WORKDIR") != "1":
            shutil.rmtree(self.root, ignore_errors=True)


def _stats_delta(before: dict | None, after: dict | None) -> dict | None:
    if before is None or after is None:
        return None
    keys = ("calls", "input_tokens", "output_tokens", "total_tokens",
            "latency_ms_total")
    delta = {k: (after.get(k, 0) or 0) - (before.get(k, 0) or 0) for k in keys}
    delta["mock"] = bool(after.get("mock"))
    delta["budget_exceeded"] = bool(after.get("budget_exceeded"))
    return delta


def run_system(system: str, conv: dict, llm_model: str, run_judge: bool,
               category_names: dict | None = None,
               judge_fn: str | None = None) -> list[dict]:
    """MemEval system entry point shared by the three thin adapter files."""
    from agents_memory.systems._helpers import _qa_results  # lazy: see header

    sample_id = str(conv.get("sample_id", "unknown"))
    runner = PiRunner(system, llm_model, label=sample_id)
    stats_start = runner.proxy_stats()
    ingest_failures: list[dict] = []
    qa_failures: list[dict] = []
    results: list[dict] = []
    started = time.time()
    try:
        # --- 1. INGEST ---------------------------------------------------
        sessions = extract_sessions(conv)
        persistent = (os.environ.get("GROWBENCH_INGEST_MODE")
                      or "persistent") != "fresh"
        session_file = (os.path.join(runner.root, "ingest-session.jsonl")
                        if persistent else None)
        for s in sessions:
            prompt = INGEST_PROMPT.format(
                index=s["index"], total=len(sessions),
                timestamp=s["timestamp"], transcript=s["transcript"],
                persistence=_PERSISTENCE[system])
            try:
                runner._check_budget(stats_start)
                runner.call(prompt, phase="ingest",
                            session_file=session_file)
            except PiCallError as err:
                # A missed session hurts the score; it must not abort the run.
                ingest_failures.append({"session": s["index"],
                                        "error": str(err)[:500]})
                print(f"    [{system}] ingest session {s['index']} failed: {err}")
        print(f"    [{system}] ingested {len(sessions)} sessions "
              f"({len(ingest_failures)} failed)")

        # --- 2. ANSWER (precomputed, optionally in parallel) -------------
        questions = [qa.get("question", "") for qa in conv.get("qa", [])]
        answers: dict[int, str] = {}

        def answer_one(i: int, question: str) -> None:
            try:
                runner._check_budget(stats_start)
                answers[i] = runner.call(
                    QA_PROMPT.format(question=question), phase="qa")
            except PiCallError as err:
                answers[i] = ""
                with runner._lock:
                    qa_failures.append({"index": i, "question": question,
                                        "error": str(err)[:500]})

        parallel = max(1, _env_int("GROWBENCH_QA_PARALLEL", 4))
        if parallel == 1 or len(questions) <= 1:
            for i, q in enumerate(questions):
                answer_one(i, q)
        else:
            with ThreadPoolExecutor(max_workers=parallel) as pool:
                list(pool.map(lambda iq: answer_one(*iq),
                              enumerate(questions)))

        # --- 3. EVALUATE via MemEval (F1 + optional judge) ---------------
        def answer_fn(question: str) -> str:
            # _qa_results asks in conv order; match by position when possible.
            idx = answer_fn._next  # type: ignore[attr-defined]
            answer_fn._next += 1  # type: ignore[attr-defined]
            if idx < len(questions) and questions[idx] == question:
                return answers.get(idx, "")
            for i, q in enumerate(questions):  # fallback: first exact match
                if q == question:
                    return answers.get(i, "")
            return ""

        answer_fn._next = 0  # type: ignore[attr-defined]
        results = _qa_results(conv, answer_fn, run_judge,
                              category_names=category_names, judge_fn=judge_fn)
    finally:
        sidecar = {
            "system": system,
            "sample_id": sample_id,
            "model": llm_model,
            "ingest_mode": (os.environ.get("GROWBENCH_INGEST_MODE")
                            or "persistent"),
            "qa_parallel": max(1, _env_int("GROWBENCH_QA_PARALLEL", 4)),
            "wall_seconds": round(time.time() - started, 3),
            "phases": runner.phase_summary(),
            "proxy_usage_delta": _stats_delta(stats_start,
                                              runner.proxy_stats()),
            "ingest_failures": ingest_failures,
            "qa_failures": sorted(qa_failures, key=lambda d: d["index"]),
            "workdir_kept": (runner.root if os.environ.get(
                "GROWBENCH_KEEP_WORKDIR") == "1" else None),
        }
        sidecar_dir = os.environ.get("GROWBENCH_SIDECAR_DIR") \
            or "growbench-sidecars"
        try:
            os.makedirs(sidecar_dir, exist_ok=True)
            path = os.path.join(
                sidecar_dir, f"sidecar-{system}-{sample_id}.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(sidecar, f, indent=2, ensure_ascii=False)
            print(f"    [{system}] sidecar: {path}")
        except OSError as err:
            print(f"    [{system}] WARNING: sidecar write failed: {err}")
        runner.cleanup()
    return results


def make_system(system: str) -> tuple[dict, object]:
    """Return (SYSTEM_INFO, run) for a thin MemEval adapter file."""
    info = {"architecture": _ARCHITECTURE[system],
            "infrastructure": _INFRASTRUCTURE[system]}

    def run(conv: dict, llm_model: str, run_judge: bool,
            category_names: dict | None = None,
            judge_fn: str | None = None) -> list[dict]:
        return run_system(system, conv, llm_model, run_judge,
                          category_names=category_names, judge_fn=judge_fn)

    return info, run
