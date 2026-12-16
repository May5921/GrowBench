"""Shared config loading. Stdlib only."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config(path=None):
    path = path or os.environ.get("GROWBENCH_CONFIG") or os.path.join(ROOT, "config.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_contestants(path=None):
    path = path or os.path.join(ROOT, "contestants.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)["contestants"]


def cost_points(total_tokens, profile, cfg):
    """Pre-registered cost formula (see config.json / README).

    cost_points = 10 / (1 + total_tokens / reference_tokens[profile])
    Independent of other contestants; 0 tokens -> 10, reference -> 5.
    """
    ref = float(cfg["reference_tokens"][profile])
    return 10.0 / (1.0 + max(0, int(total_tokens)) / ref)
