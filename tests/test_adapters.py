"""Adapter tests: fake Pi binary, no network, no real model.

Run: python3 -m unittest discover -s tests -v
"""

import json
import os
import sys
import tempfile
import types
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adapters"))

import aggregate  # noqa: E402
import experience_transfer as et  # noqa: E402
import pi_systems  # noqa: E402
import slice_locomo  # noqa: E402

FAKE_PI = r'''
import json, os, sys
args = sys.argv[1:]
prompt = args[-1]
home = os.environ["HOME"]
assert "OPENCODE_GO_API_KEY" not in os.environ
def reply(text):
    print(json.dumps({"type": "message_end", "message": {
        "role": "assistant",
        "content": [{"type": "text", "text": text}]}}))
if "--- Session" in prompt:
    if "AGENTS.md" in prompt:
        with open("AGENTS.md", "a") as f:
            f.write("Caroline moved to Portland.\n")
    if "-e" in args:
        d = os.path.join(home, ".pi", "agent", "grow-lite")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "MEMORY.md"), "a") as f:
            f.write("Caroline moved to Portland.\n")
    reply("ok")
else:
    memory = ""
    if os.path.exists("AGENTS.md"):
        memory += open("AGENTS.md").read()
    mem = os.path.join(home, ".pi", "agent", "grow-lite", "MEMORY.md")
    if os.path.exists(mem):
        memory += open(mem).read()
    reply("Portland" if "Portland" in memory else "None")
'''


def stub_memeval():
    """Minimal agents_memory.systems._helpers._qa_results stand-in."""
    helpers = types.ModuleType("agents_memory.systems._helpers")

    def _qa_results(conv, answer_fn, run_judge, category_names=None,
                    judge_fn=None):
        rows = []
        for qa in conv.get("qa", []):
            predicted = answer_fn(qa["question"])
            rows.append({
                "sample_id": conv.get("sample_id"),
                "question": qa["question"],
                "ground_truth": qa["answer"],
                "predicted": predicted,
                "category": qa["category"],
                "category_name": (category_names or {}).get(
                    qa["category"], str(qa["category"])),
                "f1": 1.0 if predicted == qa["answer"] else 0.0,
            })
        return rows

    helpers._qa_results = _qa_results
    for name in ("agents_memory", "agents_memory.systems"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["agents_memory.systems._helpers"] = helpers


CONV = {
    "sample_id": "conv-test",
    "conversation": {
        "session_2": [{"speaker": "Caroline", "text": "I moved to Portland."}],
        "session_2_date_time": "2:00 pm on 8 May, 2023",
        "session_1": [{"speaker": "Melanie", "text": "Hi Caroline!"}],
        "session_1_date_time": "1:56 pm on 8 May, 2023",
    },
    "qa": [
        {"question": "Where did Caroline move?", "answer": "Portland",
         "category": 1},
        {"question": "What is her dog called?", "answer": "None",
         "category": 5},
    ],
}


class TestPiSystems(unittest.TestCase):
    def setUp(self):
        stub_memeval()
        self.tmp = tempfile.TemporaryDirectory()
        self.fake_pi = os.path.join(self.tmp.name, "pi")
        with open(self.fake_pi, "w") as f:
            f.write("#!/usr/bin/env python3\n" + FAKE_PI)
        os.chmod(self.fake_pi, 0o755)
        self.sidecars = os.path.join(self.tmp.name, "sidecars")
        self._env = dict(os.environ)
        os.environ.update({
            "GROWBENCH_PI_BIN": self.fake_pi,
            "GROWBENCH_PI_EXTENSION_DIR": self.tmp.name,
            "GROWBENCH_SIDECAR_DIR": self.sidecars,
            "GROWBENCH_QA_PARALLEL": "2",
            "GROWBENCH_PI_RETRIES": "0",
        })

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._env)
        self.tmp.cleanup()

    def test_extract_sessions_order(self):
        sessions = pi_systems.extract_sessions(CONV)
        self.assertEqual([s["index"] for s in sessions], [1, 2])
        self.assertIn("Portland", sessions[1]["transcript"])

    def test_parse_pi_output(self):
        out = json.dumps({"message": {"role": "assistant", "content": [
            {"type": "text", "text": "Portland"}]}})
        self.assertEqual(pi_systems.parse_pi_output(out), "Portland")
        self.assertEqual(pi_systems.parse_pi_output("plain"), "plain")

    def test_three_systems_end_to_end(self):
        expected = {"pi_grow_lite": "Portland", "pi_agents_md": "Portland",
                    "pi_native": "None"}
        for system, want in expected.items():
            rows = pi_systems.run_system(system, CONV, "deepseek-v4.1-flash",
                                         run_judge=False)
            self.assertEqual(rows[0]["predicted"], want, system)
            sidecar_path = os.path.join(
                self.sidecars, f"sidecar-{system}-conv-test.json")
            with open(sidecar_path) as f:
                sidecar = json.load(f)
            self.assertEqual(sidecar["phases"]["ingest"]["pi_calls"], 2)
            self.assertEqual(sidecar["phases"]["qa"]["pi_calls"], 2)
            self.assertEqual(sidecar["qa_failures"], [])

    def test_grow_requires_extension_dir(self):
        del os.environ["GROWBENCH_PI_EXTENSION_DIR"]
        with self.assertRaises(pi_systems.PiCallError):
            pi_systems.PiRunner("pi_grow_lite", "m")

    def test_thin_adapters_import(self):
        for name in pi_systems.SYSTEMS:
            mod = __import__(name)
            self.assertIn("architecture", mod.SYSTEM_INFO)
            self.assertTrue(callable(mod.run))


class TestSliceLocomo(unittest.TestCase):
    def test_slice_and_bounds(self):
        data = [{"sample_id": f"c{i}", "qa": []} for i in range(10)]
        self.assertEqual(slice_locomo.slice_conversations(data, [0, 9]),
                         [data[0], data[9]])
        with self.assertRaises(IndexError):
            slice_locomo.slice_conversations(data, [10])

    def test_official_url_matches_memeval(self):
        self.assertEqual(
            slice_locomo.LOCOMO_URL,
            "https://raw.githubusercontent.com/snap-research/locomo"
            "/main/data/locomo10.json")


class TestExperienceTransfer(unittest.TestCase):
    def test_hidden_tests_fail_on_buggy_and_pass_on_fixed(self):
        fixes = {
            "shared-mutable-state": (
                "def add_tag(tag, tags=None):\n"
                "    tags = [] if tags is None else tags\n"
                "    tags.append(tag)\n    return tags\n",
                "class Cart:\n    def __init__(self):\n"
                "        self.items = []\n"
                "    def add(self, item):\n"
                "        self.items.append(item)\n"
                "    def total_items(self):\n"
                "        return len(self.items)\n"),
        }
        for pair in et.PAIRS:
            for phase in ("train", "test"):
                task = pair[phase]
                with tempfile.TemporaryDirectory() as ws:
                    et._write_files(ws, task["files"])
                    ok, _ = et.run_hidden_test(task, ws)
                    self.assertFalse(ok, f"{pair['id']}/{phase} should fail "
                                         "before the fix")
        pair = et.PAIRS[0]
        for phase, code in zip(("train", "test"),
                               fixes["shared-mutable-state"]):
            task = pair[phase]
            with tempfile.TemporaryDirectory() as ws:
                name = next(iter(task["files"]))
                et._write_files(ws, {name: code})
                ok, detail = et.run_hidden_test(task, ws)
                self.assertTrue(ok, detail)


class TestAggregate(unittest.TestCase):
    def test_report_and_leaderboard(self):
        with tempfile.TemporaryDirectory() as td:
            shard = os.path.join(td, "shard1")
            os.makedirs(shard)
            with open(os.path.join(shard, "pi_native_x_results.json"),
                      "w") as f:
                json.dump({
                    "system": "pi_native", "llm_model": "m",
                    "summary": {"per_conversation": {"c1": {"f1": 0.5}}},
                    "results": [
                        {"sample_id": "c1", "question": "q",
                         "ground_truth": "a", "predicted": "a",
                         "category_name": "Factual", "f1": 1.0},
                        {"sample_id": "c1", "question": "q2",
                         "ground_truth": "b", "predicted": "None",
                         "category_name": "Temporal", "f1": 0.0},
                    ]}, f)
            with open(os.path.join(shard, "sidecar-pi_native-c1.json"),
                      "w") as f:
                json.dump({"system": "pi_native", "sample_id": "c1",
                           "wall_seconds": 12.0,
                           "phases": {"qa": {"pi_calls": 2}},
                           "proxy_usage_delta": {"total_tokens": 100,
                                                 "calls": 3, "mock": False},
                           "qa_failures": [], "ingest_failures": []}, f)
            with open(os.path.join(td, "experience-pi_native.json"),
                      "w") as f:
                json.dump({"kind": "experience_transfer",
                           "system": "pi_native", "train_pass": 3,
                           "test_pass": 2, "n_pairs": 4, "pairs": []}, f)
            report, leaderboard = aggregate.build_report(
                aggregate.collect(td))
            self.assertIn("pi_native", report)
            self.assertEqual(leaderboard["systems"][0]["f1_pooled"], 0.5)
            self.assertEqual(
                leaderboard["experience_transfer"]["pi_native"]
                ["test_pass"], 2)


if __name__ == "__main__":
    unittest.main()
