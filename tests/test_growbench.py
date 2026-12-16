"""Unit tests: dataset determinism, scoring, budget fuse, mock e2e, rules."""
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from harness import aggregate as agg
from harness.config import cost_points, load_config, load_contestants
from harness.proxy import ProxyState, serve
from harness.run_contestant import Runner, parse_pi_output, resolve_contestant
from harness.tasks import generate_dataset, score_probe


class TestDataset(unittest.TestCase):
    def test_deterministic(self):
        a, b = generate_dataset("full"), generate_dataset("full")
        self.assertEqual(a["dataset_hash"], b["dataset_hash"])
        self.assertNotEqual(generate_dataset("small")["dataset_hash"],
                            a["dataset_hash"])

    def test_full_counts(self):
        ds = generate_dataset("full")
        self.assertEqual(ds["counts"], {"A_valid": 20, "A_noise": 80,
                                        "B_update": 10, "B_forget": 5,
                                        "C_pairs": 10, "D_tasks": 10,
                                        "E_probes": 10})
        cats = {t["category"] for t in ds["coding_tasks"]}
        self.assertEqual(len(cats), 5)  # five coding categories

    def test_answers_not_in_prompts(self):
        ds = generate_dataset("small")
        prompts = " ".join(s["prompt"] for s in ds["ingest_sessions"])
        for task in ds["coding_tasks"]:
            self.assertNotIn(task["hidden_test"], prompts)
            self.assertNotIn("hidden", json.dumps(task["files"]))


class TestScoring(unittest.TestCase):
    def test_probe_scoring(self):
        p = {"expected": ["GB-1234", "Portland"], "forbidden": ["XX-9999"]}
        self.assertEqual(score_probe(p, "GB-1234, Portland"), 1.0)
        self.assertEqual(score_probe(p, "GB-1234"), 0.5)
        self.assertEqual(score_probe(p, "XX-9999 Portland GB-1234"), 0.0)
        forget = {"expected": [], "forbidden": ["GB-1234"], "expect_unknown": True}
        self.assertEqual(score_probe(forget, "I don't know."), 1.0)
        self.assertEqual(score_probe(forget, "GB-1234"), 0.0)

    def test_cost_formula(self):
        cfg = load_config()
        self.assertEqual(cost_points(0, "small", cfg), 10.0)
        self.assertAlmostEqual(
            cost_points(cfg["reference_tokens"]["small"], "small", cfg), 5.0)
        self.assertLess(cost_points(10 ** 7, "full", cfg),
                        cost_points(10 ** 5, "full", cfg))

    def test_weights_sum_100(self):
        self.assertEqual(sum(load_config()["weights"].values()), 100)


class TestContestants(unittest.TestCase):
    def test_pinned_and_anon(self):
        cs = load_contestants()
        self.assertEqual(len(cs), 13)
        self.assertEqual([c["anon"] for c in cs],
                         ["C%02d" % i for i in range(1, 14)])
        for c in cs:
            if c["sha"]:
                self.assertRegex(c["sha"], r"^[0-9a-f]{40}$")
                self.assertIn("/", c["repo"])
            self.assertIn(c["category"],
                          ("A", "A*", "B", "control", "control-ours"))
        by_id = {c["id"]: c for c in cs}
        self.assertEqual(by_id["hermes-agent"]["category"], "B")
        self.assertEqual(by_id["supermemory"]["category"], "A*")


class TestProxy(unittest.TestCase):
    def _start(self, budget):
        state = ProxyState(load_config(), mock=True, budget=budget,
                           max_calls=100, log_path=None)
        server = serve("127.0.0.1", 0, state)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server, "http://127.0.0.1:%d" % server.server_address[1]

    def _chat(self, base, stream=False):
        req = urllib.request.Request(
            base + "/v1/chat/completions",
            data=json.dumps({"model": "whatever", "stream": stream,
                             "messages": [{"role": "user",
                                           "content": "hello world"}]}).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer dummy"})
        return urllib.request.urlopen(req, timeout=10)

    def test_mock_chat_and_sse_and_embeddings(self):
        server, base = self._start(budget=10 ** 9)
        try:
            resp = json.loads(self._chat(base).read())
            self.assertTrue(resp["_growbench_mock"])
            self.assertIn("[MOCK]", resp["choices"][0]["message"]["content"])
            sse = self._chat(base, stream=True).read().decode()
            self.assertIn("data:", sse)
            self.assertIn("[DONE]", sse)
            req = urllib.request.Request(
                base + "/v1/embeddings",
                data=json.dumps({"model": "x", "input": "abc"}).encode(),
                headers={"Content-Type": "application/json"})
            emb = json.loads(urllib.request.urlopen(req, timeout=10).read())
            self.assertEqual(len(emb["data"][0]["embedding"]), 384)
            stats = json.loads(urllib.request.urlopen(base + "/stats").read())
            self.assertEqual(stats["calls"], 3)
            self.assertTrue(stats["embeddings_supported"])
        finally:
            server.shutdown()

    def test_budget_fuse_429(self):
        server, base = self._start(budget=1)  # first call blows the budget
        try:
            self._chat(base).read()
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                self._chat(base)
            self.assertEqual(ctx.exception.code, 429)
            stats = json.loads(urllib.request.urlopen(base + "/stats").read())
            self.assertTrue(stats["budget_exceeded"])
        finally:
            server.shutdown()


class TestAggregateRules(unittest.TestCase):
    def _r(self, anon, status, mock=False, category="A", total=50.0):
        return {"anon": anon, "status": status, "mock": mock,
                "category": category, "total_points": total,
                "dimensions": {}, "usage": {}, "profile": "small",
                "not_run_reason": "x"}

    def test_mock_and_b_excluded_from_main(self):
        results = [self._r("C01", "completed", total=80),
                   self._r("C03", "mock_completed", mock=True, total=99),
                   self._r("C13", "completed", category="B", total=95),
                   self._r("C05", "not_run", total=None)]
        main, whole, rest = agg.rank(results)
        self.assertEqual([r["anon"] for r in main], ["C01"])
        self.assertEqual([r["anon"] for r in whole], ["C13"])
        self.assertEqual({r["anon"] for r in rest}, {"C03", "C05"})


class TestPiParse(unittest.TestCase):
    def test_jsonl(self):
        out = "\n".join([
            json.dumps({"type": "agent_start"}),
            json.dumps({"type": "message_end", "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": "GB-1234"}]}})])
        self.assertEqual(parse_pi_output(out), "GB-1234")
        self.assertEqual(parse_pi_output("plain answer"), "plain answer")


class TestMockEndToEnd(unittest.TestCase):
    def test_mock_small_native_pi_then_aggregate(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "results")
            runner = Runner(resolve_contestant("native-pi"), "small", out,
                            mock=True)
            result = runner.run()
            self.assertEqual(result["status"], "mock_completed")
            self.assertTrue(result["mock"])
            self.assertGreater(result["usage"]["calls"], 0)
            self.assertIsNotNone(result["total_points"])
            # no real key anywhere in the result
            self.assertNotIn("OPENCODE_GO_API_KEY", json.dumps(result))
            # aggregate: mock must not enter the leaderboard
            self.assertEqual(agg.main(["--results", out, "--out", tmp]), 0)
            board = json.load(open(os.path.join(tmp, "leaderboard.json")))
            self.assertEqual(board["leaderboard"], [])
            self.assertEqual(board["not_ranked"][0]["anon"], "C03")
            self.assertIn("未运行", open(os.path.join(tmp, "report.md"),
                                         encoding="utf-8").read())


if __name__ == "__main__":
    unittest.main()
