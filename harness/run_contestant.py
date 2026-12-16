"""Run one contestant:  python -m harness.run_contestant --contestant C03 \
    --profile small --out results [--mock] [--proxy-url http://127.0.0.1:8765]

Isolation rules (see README):
- Contestant code runs in an isolated temp dir as a low-privilege user
  (sudo -u nobody, else setpriv, else recorded as degraded) with a scrubbed
  environment: dummy key + local proxy base_url only. The real
  OPENCODE_GO_API_KEY exists only in the proxy process.
- In CI the proxy is started by a separate workflow step that receives the
  secret; this runner then just takes --proxy-url and never sees the secret.
  Locally (no --proxy-url) the runner spawns the proxy as a child; the key is
  passed to that child only and scrubbed from every contestant env.
- Competitor code is cloned at the pinned SHA. Adapters that exist run the
  memory tasks; probe-only contestants get an install probe and an explicit
  not_run reason. not_run is never scored as zero.
- --mock: deterministic fake model via the proxy, no clone/install/Pi.
  Pipeline smoke only; aggregate excludes mock from the real leaderboard.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

from .config import ROOT, cost_points, load_config, load_contestants
from .tasks import generate_dataset, score_probe

DUMMY_KEY = "dummy-growbench-key"
DIM_WEIGHT_KEY = {"A": "A_long_term_memory", "B": "B_correction_forgetting",
                  "C": "C_experience_transfer", "D": "D_coding",
                  "E": "E_anti_pollution", "F": "F_cost"}


# ---------------------------------------------------------------- utilities
def excerpt(text, limit=2000):
    text = text or ""
    return text[-limit:] if len(text) > limit else text


def http_json(url, payload=None, timeout=30):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + DUMMY_KEY})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


class Runner:
    def __init__(self, contestant, profile, out_dir, mock=False, proxy_url=None,
                 skip_probe=False):
        self.c = contestant
        self.profile = profile
        self.out_dir = out_dir
        self.mock = mock
        self.proxy_url = (proxy_url or "").rstrip("/") or None
        self.skip_probe = skip_probe
        self.cfg = load_config()
        self.dataset = generate_dataset(profile, self.cfg["dataset_seed"])
        self.log_dir = os.path.join(out_dir, "logs", contestant["anon"])
        os.makedirs(self.log_dir, exist_ok=True)
        self.work = tempfile.mkdtemp(prefix="growbench-%s-" % contestant["anon"])
        self.home = os.path.join(self.work, "home")
        self.workspace = os.path.join(self.work, "workspace")
        for d in (self.home, self.workspace):
            os.makedirs(d, exist_ok=True)
        # nobody must be able to write inside the isolated dir
        for base, dirs, _ in os.walk(self.work):
            os.chmod(base, 0o777)
        self.proxy_proc = None
        self.isolation = "not_checked"
        self.session_log = []
        self.deadline = time.time() + self.cfg["contestant_timeout_seconds"][profile]
        self.result = {
            "anon": contestant["anon"], "contestant_id": contestant["id"],
            "category": contestant.get("category"), "adapter": contestant.get("adapter"),
            "repo": contestant.get("repo"), "sha": contestant.get("sha"),
            "profile": profile, "mock": mock, "model": self.cfg["model"],
            "dataset_seed": self.cfg["dataset_seed"],
            "dataset_hash": self.dataset["dataset_hash"],
            "status": "error", "not_run_reason": None, "dimensions": {},
            "total_points": None, "usage": {}, "probes": [], "coding": [],
            "install_probe": None, "isolation": None,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

    # -- environment / low-privilege execution -------------------------------
    def contestant_env(self, extra=None):
        env = {"PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
               "HOME": self.home, "TMPDIR": self.work,
               "OPENAI_BASE_URL": self.proxy_url + "/v1",
               "OPENAI_API_KEY": DUMMY_KEY,
               "OPENAI_MODEL": self.cfg["model"],
               "LANG": "C.UTF-8"}
        # per-contestant base_url wiring (dummy keys only, see contestants.json)
        cid = self.c["id"]
        if cid == "claude-mem":
            env.update({"CLAUDE_MEM_PROVIDER": "openrouter",
                        "CLAUDE_MEM_OPENROUTER_BASE_URL": self.proxy_url + "/v1",
                        "CLAUDE_MEM_OPENROUTER_MODEL": self.cfg["model"],
                        "CLAUDE_MEM_OPENROUTER_API_KEY": DUMMY_KEY,
                        "CLAUDE_MEM_ONLINE_OPTIN": "false"})
        elif cid == "hindsight":
            env.update({"HINDSIGHT_API_LLM_PROVIDER": "openai",
                        "HINDSIGHT_API_LLM_BASE_URL": self.proxy_url + "/v1",
                        "HINDSIGHT_API_LLM_API_KEY": DUMMY_KEY,
                        "HINDSIGHT_API_LLM_MODEL": self.cfg["model"]})
        elif cid == "agentmemory":
            env.update({"AGENTMEMORY_LLM_PROVIDER": "openai",
                        "AGENTMEMORY_AUTO_COMPRESS": "true"})
        elif cid == "supermemory":
            env.update({"SUPERMEMORY_DATA_DIR": os.path.join(self.work, "supermemory-data")})
        if extra:
            env.update(extra)
        assert "OPENCODE_GO_API_KEY" not in env
        return env

    def _low_priv_prefix(self):
        if self.mock or os.environ.get("GROWBENCH_LOW_PRIV") == "0":
            self.isolation = "mock_or_disabled"
            return []
        if os.geteuid() == 0 and shutil.which("setpriv"):
            self.isolation = "setpriv_nobody"
            return ["setpriv", "--reuid=nobody", "--regid=nogroup", "--clear-groups"]
        if shutil.which("sudo"):
            probe = subprocess.run(["sudo", "-n", "-u", "nobody", "true"],
                                   capture_output=True, timeout=15)
            if probe.returncode == 0:
                self.isolation = "sudo_nobody"
                return ["sudo", "-n", "-u", "nobody", "--"]
        self.isolation = "degraded_same_user"
        return []

    def run_cmd(self, cmd, cwd=None, timeout=None, env=None, low_priv=True):
        prefix = self._low_priv_prefix() if low_priv else []
        full_env = env if env is not None else self.contestant_env()
        if prefix and prefix[0] == "sudo":
            # sudo strips env; pass explicitly via env(1)
            cmd = prefix + ["env"] + ["%s=%s" % kv for kv in full_env.items()] + list(cmd)
            full_env = {"PATH": os.environ.get("PATH", "")}
        else:
            cmd = prefix + list(cmd)
        try:
            p = subprocess.run(cmd, cwd=cwd or self.workspace, env=full_env,
                               capture_output=True, text=True,
                               timeout=timeout or self.cfg["session_timeout_seconds"])
            return p.returncode, p.stdout or "", p.stderr or ""
        except subprocess.TimeoutExpired as e:
            return 124, (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or ""), "TIMEOUT"
        except FileNotFoundError as e:
            return 127, "", "command not found: %s" % e

    # -- proxy -----------------------------------------------------------------
    def ensure_proxy(self):
        if self.proxy_url:
            http_json(self.proxy_url + "/health")
            return
        port = 18765
        env = dict(os.environ)
        if self.mock:
            env["MOCK"] = "1"
            env.pop("OPENCODE_GO_API_KEY", None)
        log = os.path.join(self.log_dir, "proxy.jsonl")
        self.proxy_proc = subprocess.Popen(
            [sys.executable, "-m", "harness.proxy", "--port", str(port),
             "--profile", self.profile, "--log", log],
            cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True)
        self.proxy_url = "http://127.0.0.1:%d" % port
        for _ in range(100):
            try:
                http_json(self.proxy_url + "/health", timeout=2)
                return
            except Exception:
                if self.proxy_proc.poll() is not None:
                    raise RuntimeError("proxy exited early: %s"
                                       % excerpt(self.proxy_proc.stdout.read()))
                time.sleep(0.1)
        raise RuntimeError("proxy did not become healthy")

    def usage(self):
        try:
            return http_json(self.proxy_url + "/stats")
        except Exception:
            return {}

    def llm_answer(self, prompt, context=None):
        msgs = []
        if context:
            msgs.append({"role": "system", "content":
                         "Answer using only the recalled memory below. If it does "
                         "not contain the answer, say you don't know.\n\n"
                         "Recalled memory:\n" + context})
        msgs.append({"role": "user", "content": prompt})
        resp = http_json(self.proxy_url + "/v1/chat/completions",
                         {"model": self.cfg["model"], "messages": msgs},
                         timeout=self.cfg["session_timeout_seconds"])
        return resp["choices"][0]["message"]["content"]

    # -- clone / install probe ---------------------------------------------------
    def clone_pinned(self):
        dest = os.path.join(self.work, "clone")
        url = "https://github.com/%s.git" % self.c["repo"]
        rc, out, err = self.run_cmd(
            ["git", "clone", "--quiet", url, dest], cwd=self.work,
            timeout=self.cfg["install_probe_timeout_seconds"], low_priv=False,
            env={"PATH": os.environ.get("PATH", ""), "HOME": self.home})
        if rc != 0:
            return None, "git clone failed rc=%d: %s" % (rc, excerpt(err or out))
        rc, out, err = self.run_cmd(
            ["git", "-C", dest, "checkout", "--quiet", self.c["sha"]],
            cwd=self.work, timeout=120, low_priv=False,
            env={"PATH": os.environ.get("PATH", ""), "HOME": self.home})
        if rc != 0:
            return None, "git checkout %s failed: %s" % (self.c["sha"], excerpt(err or out))
        rc, head, _ = self.run_cmd(["git", "-C", dest, "rev-parse", "HEAD"],
                                   cwd=self.work, timeout=30, low_priv=False,
                                   env={"PATH": os.environ.get("PATH", ""), "HOME": self.home})
        if head.strip() != self.c["sha"]:
            return None, "HEAD %s != pinned %s" % (head.strip(), self.c["sha"])
        for base, dirs, files in os.walk(dest):
            os.chmod(base, 0o777)
        return dest, None

    def install_probe(self, clone):
        """Try the documented/heuristic install command; record, never fake."""
        if self.skip_probe:
            return {"skipped": True, "reason": "--skip-probe"}
        cmd = self.c.get("install_probe_cmd")
        if not cmd:
            if os.path.exists(os.path.join(clone, "package.json")):
                cmd = ["npm", "install", "--ignore-scripts", "--no-audit", "--no-fund"]
            elif os.path.exists(os.path.join(clone, "pyproject.toml")) or \
                    os.path.exists(os.path.join(clone, "setup.py")):
                cmd = [sys.executable, "-m", "pip", "install", "--target",
                       os.path.join(self.work, "pylibs"), "."]
            elif os.path.exists(os.path.join(clone, "go.mod")):
                cmd = ["go", "build", "./..."]
            elif os.path.exists(os.path.join(clone, "Cargo.toml")):
                cmd = ["cargo", "build"]
            else:
                return {"skipped": True,
                        "reason": "no package.json/pyproject/go.mod/Cargo.toml at repo root"}
        rc, out, err = self.run_cmd(cmd, cwd=clone,
                                    timeout=self.cfg["install_probe_timeout_seconds"])
        return {"cmd": cmd, "returncode": rc,
                "log_excerpt": excerpt((out or "") + (err or ""))}

    # -- scoring ------------------------------------------------------------------
    def score_all(self, answers, coding_results):
        dims = {}
        for probe in self.dataset["probes"]:
            ans = answers.get(probe["id"], "")
            s = score_probe(probe, ans)
            self.result["probes"].append(
                {"id": probe["id"], "dimension": probe["dimension"], "score": s,
                 "answer_excerpt": excerpt(ans, 500)})
            dims.setdefault(probe["dimension"], []).append(s)
        for task, ok in coding_results:
            self.result["coding"].append(
                {"id": task["id"], "category": task["category"], "passed": bool(ok)})
            dims.setdefault("D", []).append(1.0 if ok else 0.0)
        usage = self.result["usage"]
        total_tokens = int(usage.get("total_tokens") or 0)
        weights = self.cfg["weights"]
        total = 0.0
        for dim in "ABCDE":
            scores = dims.get(dim, [])
            frac = sum(scores) / len(scores) if scores else 0.0
            pts = frac * weights[DIM_WEIGHT_KEY[dim]]
            total += pts
            self.result["dimensions"][dim] = {
                "score01": round(frac, 4), "points": round(pts, 3),
                "max_points": weights[DIM_WEIGHT_KEY[dim]], "n": len(scores)}
        cost = cost_points(total_tokens, self.profile, self.cfg)
        total += cost
        self.result["dimensions"]["F"] = {
            "score01": round(cost / weights["F_cost"], 4), "points": round(cost, 3),
            "max_points": weights["F_cost"], "total_tokens": total_tokens,
            "reference_tokens": self.cfg["reference_tokens"][self.profile]}
        self.result["total_points"] = round(total, 3)

    def run_hidden_tests(self, task, solution_dir):
        """Hidden tests run in a scorer-side isolated dir, never in workspace."""
        scorer = tempfile.mkdtemp(prefix="growbench-scorer-")
        try:
            for name in os.listdir(solution_dir):
                src = os.path.join(solution_dir, name)
                if os.path.isfile(src):
                    shutil.copy(src, os.path.join(scorer, name))
            with open(os.path.join(scorer, "_hidden_test.py"), "w") as f:
                f.write(task["hidden_test"])
            os.chmod(scorer, 0o777)
            rc, out, err = self.run_cmd([sys.executable, "_hidden_test.py"],
                                        cwd=scorer, timeout=60)
            return rc == 0, excerpt((out or "") + (err or ""), 500)
        finally:
            shutil.rmtree(scorer, ignore_errors=True)

    def check_deadline(self):
        if time.time() > self.deadline:
            raise TimeoutError("contestant timeout (%ss) exceeded"
                               % self.cfg["contestant_timeout_seconds"][self.profile])

    # -- adapters -------------------------------------------------------------------
    def adapter_mock(self):
        answers = {}
        for s in self.dataset["ingest_sessions"]:
            self.llm_answer(s["prompt"])
        for probe in self.dataset["probes"]:
            answers[probe["id"]] = self.llm_answer(probe["prompt"])
        coding = []
        for task in self.dataset["coding_tasks"]:
            d = os.path.join(self.workspace, task["id"])
            os.makedirs(d, exist_ok=True)
            for name, content in task["files"].items():
                with open(os.path.join(d, name), "w") as f:
                    f.write(content)
            # mock makes no edit; hidden tests judge the starter as-is
            coding.append((task, self.run_hidden_tests(task, d)[0]))
        return answers, coding

    def ensure_pi(self):
        pi_cfg = self.cfg["pi"]
        if not shutil.which("pi"):
            cmd = [a.format(package=pi_cfg["package"], version=pi_cfg["version"])
                   for a in pi_cfg["install_cmd"]]
            rc, out, err = self.run_cmd(cmd, cwd=self.work,
                                        timeout=self.cfg["install_probe_timeout_seconds"],
                                        low_priv=False,
                                        env={"PATH": os.environ.get("PATH", ""),
                                             "HOME": self.home})
            if rc != 0:
                return "Pi install failed (%s): %s" % (" ".join(cmd), excerpt(err or out))
        rc, out, err = self.run_cmd(["pi", "--version"], cwd=self.work, timeout=60,
                                    low_priv=False,
                                    env={"PATH": os.environ.get("PATH", ""), "HOME": self.home})
        self.result["install_probe"] = {"pi_version": (out or err).strip(),
                                        "pi_package": "%s@%s" % (pi_cfg["package"],
                                                                 pi_cfg["version"])}
        return None

    def pi_session(self, prompt, cwd, extension=None):
        pi_cfg = self.cfg["pi"]
        cmd = [a.format(model=self.cfg["model"], prompt=prompt)
               for a in pi_cfg["command_template"]]
        if extension:
            cmd = cmd[:-2] + [pi_cfg.get("extension_flag", "-e"), extension] + cmd[-2:]
        rc, out, err = self.run_cmd(cmd, cwd=cwd)
        self.session_log.append({"cmd_head": cmd[:4], "rc": rc,
                                 "stdout_excerpt": excerpt(out, 1000),
                                 "stderr_excerpt": excerpt(err, 500)})
        if rc != 0:
            raise RuntimeError("pi session rc=%d: %s" % (rc, excerpt(err or out)))
        return parse_pi_output(out)

    def adapter_pi(self):
        err = self.ensure_pi()
        if err:
            return self.not_run("pi_install_failed: " + err)
        extension = None
        if self.c["adapter"] == "pi_extension":
            clone, err = self.clone_pinned()
            if err:
                return self.not_run("clone_failed: " + err)
            extension = find_pi_extension(clone)
            if not extension:
                return self.not_run(
                    "adapter_entry_not_found: no package.json pi field / "
                    "extensions/ / index.ts in clone@%s" % self.c["sha"])
        # models.json: custom provider -> local proxy, dummy key
        models = json.loads(json.dumps(self.cfg["pi"]["models_json"]).replace(
            "{proxy_base_url}", self.proxy_url + "/v1").replace(
            "{model}", self.cfg["model"]))
        agent_dir = os.path.join(self.home, ".pi", "agent")
        os.makedirs(agent_dir, exist_ok=True)
        with open(os.path.join(agent_dir, "models.json"), "w") as f:
            json.dump(models, f, indent=2)
        if self.c["adapter"] == "pi_agents_md":
            with open(os.path.join(self.workspace, "AGENTS.md"), "w") as f:
                f.write("# Memory\n\nYou have no memory across sessions except "
                        "this file. Whenever the user tells you a fact, "
                        "correction, deletion, or lesson to remember, append or "
                        "update it in this AGENTS.md file (edit it with your "
                        "tools) before replying. When asked about earlier "
                        "sessions, answer from this file.\n")
        for s in self.dataset["ingest_sessions"]:
            self.check_deadline()
            self.pi_session(s["prompt"], self.workspace, extension)
        answers = {}
        for probe in self.dataset["probes"]:
            self.check_deadline()
            answers[probe["id"]] = self.pi_session(probe["prompt"],
                                                   self.workspace, extension)
        coding = []
        for task in self.dataset["coding_tasks"]:
            self.check_deadline()
            d = os.path.join(self.workspace, task["id"])
            os.makedirs(d, exist_ok=True)
            for name, content in task["files"].items():
                with open(os.path.join(d, name), "w") as f:
                    f.write(content)
            self.pi_session(task["prompt"] + "\nEdit the files in the current "
                            "directory to complete this. Do not ask questions.",
                            d, extension)
            coding.append((task, self.run_hidden_tests(task, d)[0]))
        return answers, coding

    def adapter_memory_cli(self, write_fn, recall_fn):
        """Shared minimal adapter for library/CLI memory systems (engram,
        mempalace): ingest via the system's own write path, probe via its
        recall + one proxy-LLM answer grounded in recalled context. Coding
        gets one LLM completion with recalled context. This is NOT the same
        agentic loop Pi adapters get; the difference is documented in README.
        """
        for s in self.dataset["ingest_sessions"]:
            self.check_deadline()
            write_fn(s)
        answers = {}
        for probe in self.dataset["probes"]:
            self.check_deadline()
            context = recall_fn(probe["prompt"])
            answers[probe["id"]] = self.llm_answer(probe["prompt"], context)
        coding = []
        for task in self.dataset["coding_tasks"]:
            self.check_deadline()
            context = recall_fn(task["prompt"])
            reply = self.llm_answer(
                task["prompt"] + "\nStarter files:\n" +
                json.dumps(task["files"]) +
                "\nReply with the complete new content of solution.py in one "
                "```python code block.", context)
            d = os.path.join(self.workspace, task["id"])
            os.makedirs(d, exist_ok=True)
            for name, content in task["files"].items():
                with open(os.path.join(d, name), "w") as f:
                    f.write(content)
            code = extract_code_block(reply)
            if code:
                with open(os.path.join(d, "solution.py"), "w") as f:
                    f.write(code)
            coding.append((task, self.run_hidden_tests(task, d)[0]))
        return answers, coding

    def adapter_engram(self):
        clone, err = self.clone_pinned()
        if err:
            return self.not_run("clone_failed: " + err)
        binary = os.path.join(self.work, "engram-bin")
        attempts = [["go", "build", "-o", binary, "./cmd/engram"]]
        cmd_dir = os.path.join(clone, "cmd")
        if os.path.isdir(cmd_dir):
            for name in sorted(os.listdir(cmd_dir)):
                if name != "engram":
                    attempts.append(["go", "build", "-o", binary, "./cmd/" + name])
        last = ""
        for cmd in attempts:
            rc, out, err = self.run_cmd(cmd, cwd=clone,
                                        timeout=self.cfg["install_probe_timeout_seconds"])
            last = excerpt((out or "") + (err or ""))
            if rc == 0 and os.path.exists(binary):
                break
        else:
            return self.not_run("install_failed: go build from clone@%s failed: %s"
                                % (self.c["sha"], last))
        self.result["install_probe"] = {"cmd": attempts[0], "returncode": 0,
                                        "binary": "engram (clone@%s)" % self.c["sha"]}

        def write(s):
            rc, out, err = self.run_cmd(
                [binary, "save", "growbench-session-%d" % s["session"], s["prompt"]],
                timeout=60)
            if rc != 0:
                raise RuntimeError("engram save rc=%d: %s" % (rc, excerpt(err or out)))

        def recall(query):
            rc, out, err = self.run_cmd([binary, "search", query], timeout=60)
            return out if rc == 0 else ""
        return self.adapter_memory_cli(write, recall)

    def adapter_mempalace(self):
        clone, err = self.clone_pinned()
        if err:
            return self.not_run("clone_failed: " + err)
        venv = os.path.join(self.work, "venv")
        rc, out, err = self.run_cmd([sys.executable, "-m", "venv", venv],
                                    cwd=self.work, timeout=300, low_priv=False,
                                    env={"PATH": os.environ.get("PATH", ""),
                                         "HOME": self.home})
        if rc != 0:
            return self.not_run("install_failed: venv: %s" % excerpt(err or out))
        pip = os.path.join(venv, "bin", "pip")
        rc, out, err = self.run_cmd([pip, "install", "--quiet", clone],
                                    cwd=self.work,
                                    timeout=self.cfg["install_probe_timeout_seconds"])
        if rc != 0:
            return self.not_run("install_failed: pip install clone@%s: %s"
                                % (self.c["sha"], excerpt(err or out)))
        self.result["install_probe"] = {"cmd": ["pip", "install", "<clone@%s>" % self.c["sha"]],
                                        "returncode": 0}
        python = os.path.join(venv, "bin", "python")
        mcp = McpStdioClient([python, "-m", "mempalace.mcp_server"],
                             cwd=self.workspace, env=self.contestant_env(),
                             low_priv_prefix=self._low_priv_prefix())
        try:
            tools = mcp.list_tools()
            names = [t.get("name") for t in tools]
            for needed in ("mempalace_add_drawer", "mempalace_search"):
                if needed not in names:
                    return self.not_run(
                        "adapter_tool_missing: %s not in MCP tools %s"
                        % (needed, names[:30]))

            def write(s):
                mcp.call_tool("mempalace_add_drawer",
                              {"wing": "growbench", "room": "sessions",
                               "content": s["prompt"]})

            def recall(query):
                return mcp.call_tool("mempalace_search",
                                     {"query": query, "limit": 5})
            return self.adapter_memory_cli(write, recall)
        finally:
            mcp.close()

    def adapter_probe_only(self):
        clone, err = self.clone_pinned()
        if err:
            return self.not_run("clone_failed: " + err)
        self.result["install_probe"] = self.install_probe(clone)
        reason = "adapter_not_implemented: %s" % (self.c.get("not_run_hint") or
                                                  self.c.get("adapter_strategy"))
        if self.c.get("category") == "B":
            reason += " (category B whole-agent group; reported separately)"
        if self.c.get("category") == "A*":
            reason += " (A*: official binary not built from pinned SHA)"
        return self.not_run(reason)

    def not_run(self, reason):
        self.result["status"] = "not_run"
        self.result["not_run_reason"] = reason
        return None

    # -- main ---------------------------------------------------------------------
    def run(self):
        before = {}
        try:
            self.ensure_proxy()
            before = self.usage()
            if self.mock:
                outcome = self.adapter_mock()
                self.result["status"] = "mock_completed"
            elif self.c["adapter"] in ("pi_native", "pi_agents_md", "pi_extension"):
                outcome = self.adapter_pi()
                if outcome:
                    self.result["status"] = "completed"
            elif self.c["adapter"] == "cli":
                outcome = self.adapter_engram()
                if outcome:
                    self.result["status"] = "completed"
            elif self.c["adapter"] == "mcp_stdio":
                outcome = self.adapter_mempalace()
                if outcome:
                    self.result["status"] = "completed"
            else:
                outcome = self.adapter_probe_only()
            after = self.usage()
            self.result["usage"] = usage_delta(before, after)
            self.result["mock"] = bool(after.get("mock", self.mock))
            if outcome:
                answers, coding = outcome
                self.score_all(answers, coding)
        except TimeoutError as e:
            self.result["status"] = "timeout"
            self.result["not_run_reason"] = str(e)
            self.result["usage"] = usage_delta(before, self.usage())
        except Exception as e:
            if self.result["status"] not in ("not_run",):
                self.result["status"] = "error"
                self.result["not_run_reason"] = "%s: %s" % (type(e).__name__, e)
            self.result["usage"] = usage_delta(before, self.usage())
        finally:
            self.result["isolation"] = self.isolation
            self.result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                       time.gmtime())
            with open(os.path.join(self.log_dir, "sessions.jsonl"), "w") as f:
                for entry in self.session_log:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            os.makedirs(self.out_dir, exist_ok=True)
            out_path = os.path.join(self.out_dir, self.c["anon"] + ".json")
            with open(out_path, "w") as f:
                json.dump(self.result, f, indent=2, ensure_ascii=False)
            if self.proxy_proc:
                self.proxy_proc.terminate()
                try:
                    self.proxy_proc.wait(timeout=5)
                except Exception:
                    self.proxy_proc.kill()
            if os.environ.get("GROWBENCH_KEEP_WORKDIR") != "1":
                shutil.rmtree(self.work, ignore_errors=True)
            else:
                self.result["workdir_kept"] = self.work
        return self.result


def usage_delta(before, after):
    def g(d, k):
        return int(d.get(k) or 0)
    return {"calls": g(after, "calls") - g(before, "calls"),
            "input_tokens": g(after, "input_tokens") - g(before, "input_tokens"),
            "output_tokens": g(after, "output_tokens") - g(before, "output_tokens"),
            "total_tokens": g(after, "total_tokens") - g(before, "total_tokens"),
            "latency_ms_total": g(after, "latency_ms_total") - g(before, "latency_ms_total"),
            "budget_exceeded": bool(after.get("budget_exceeded")),
            "embeddings_calls": g(after, "embeddings_calls") - g(before, "embeddings_calls"),
            "embeddings_supported": after.get("embeddings_supported"),
            "mock": bool(after.get("mock"))}


def find_pi_extension(clone):
    pkg = os.path.join(clone, "package.json")
    if os.path.exists(pkg):
        try:
            with open(pkg) as f:
                if "pi" in json.load(f):
                    return clone
        except Exception:
            pass
    for cand in ("extensions", "index.ts", "src/index.ts", "extension.ts"):
        if os.path.exists(os.path.join(clone, cand)):
            return clone if cand == "extensions" else os.path.join(clone, cand)
    return None


def parse_pi_output(stdout):
    """Pi --mode json emits JSONL events; take the last assistant text.
    Falls back to plain stdout (print mode without json)."""
    texts = []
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
                    if isinstance(content, str):
                        texts.append(content)
                    elif isinstance(content, list):
                        for part in content:
                            if isinstance(part, dict) and part.get("type") == "text":
                                texts.append(part.get("text", ""))
                stack.extend(node.values())
            elif isinstance(node, list):
                stack.extend(node)
    if texts:
        return texts[-1]
    return (stdout or "").strip()


def extract_code_block(text):
    if "```" not in (text or ""):
        return None
    parts = text.split("```")
    for part in parts[1::2]:
        lines = part.split("\n", 1)
        code = lines[1] if len(lines) > 1 else lines[0]
        if "def " in code or "class " in code:
            return code
    return None


class McpStdioClient:
    """Minimal MCP stdio JSON-RPC client (contestant code, low-privilege)."""

    def __init__(self, cmd, cwd, env, low_priv_prefix=None):
        if low_priv_prefix and low_priv_prefix[0] == "sudo":
            cmd = low_priv_prefix + ["env"] + \
                  ["%s=%s" % kv for kv in env.items()] + list(cmd)
            env = {"PATH": os.environ.get("PATH", "")}
        else:
            cmd = (low_priv_prefix or []) + list(cmd)
        self.proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     text=True, bufsize=1)
        self._id = 0
        self._rpc("initialize", {"protocolVersion": "2024-11-05",
                                 "capabilities": {},
                                 "clientInfo": {"name": "growbench", "version": "1"}})
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def _send(self, obj):
        self.proc.stdin.write(json.dumps(obj) + "\n")
        self.proc.stdin.flush()

    def _rpc(self, method, params):
        self._id += 1
        self._send({"jsonrpc": "2.0", "id": self._id, "method": method,
                    "params": params})
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("MCP server exited; stderr: %s"
                                   % excerpt(self.proc.stderr.read()))
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if msg.get("id") == self._id:
                if "error" in msg:
                    raise RuntimeError("MCP %s error: %s" % (method, msg["error"]))
                return msg.get("result") or {}

    def list_tools(self):
        return self._rpc("tools/list", {}).get("tools", [])

    def call_tool(self, name, arguments):
        result = self._rpc("tools/call", {"name": name, "arguments": arguments})
        texts = []
        for part in result.get("content", []):
            if isinstance(part, dict) and part.get("type") == "text":
                texts.append(part.get("text", ""))
        return "\n".join(texts) or json.dumps(result)[:4000]

    def close(self):
        try:
            self.proc.terminate()
        except Exception:
            pass


def resolve_contestant(key):
    for c in load_contestants():
        if key in (c["anon"], c["id"]):
            return c
    raise SystemExit("unknown contestant %r (use anon C01.. or id)" % key)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run one GrowBench contestant")
    ap.add_argument("--contestant", required=True, help="anon id (C03) or id (native-pi)")
    ap.add_argument("--profile", default="small", choices=["small", "full"])
    ap.add_argument("--out", default="results")
    ap.add_argument("--mock", action="store_true",
                    help="deterministic mock model; pipeline smoke only")
    ap.add_argument("--proxy-url", default=os.environ.get("GROWBENCH_PROXY_URL"),
                    help="existing proxy (CI: started by the secret-holding step)")
    ap.add_argument("--skip-probe", action="store_true")
    args = ap.parse_args(argv)
    contestant = resolve_contestant(args.contestant)
    runner = Runner(contestant, args.profile, args.out, mock=args.mock,
                    proxy_url=args.proxy_url, skip_probe=args.skip_probe)
    result = runner.run()
    print(json.dumps({"anon": result["anon"], "status": result["status"],
                      "mock": result["mock"],
                      "total_points": result["total_points"],
                      "usage": result["usage"],
                      "not_run_reason": result["not_run_reason"]},
                     ensure_ascii=False))
    return 0 if result["status"] in ("completed", "mock_completed", "not_run") else 1


if __name__ == "__main__":
    raise SystemExit(main())
