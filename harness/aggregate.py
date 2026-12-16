"""Aggregate per-contestant results into report.md + leaderboard.json.

Scoring/ranking uses anonymous ids and dimension scores only; project names
appear solely in the version table. Rules:
- Main leaderboard: status=completed, mock=false, category != B.
- Category B (whole-agent, e.g. hermes-agent): separate table, never mixed.
- Mock, not_run, timeout, error: listed with reasons, never ranked, never 0.
"""
import argparse
import glob
import json
import os

from .config import load_config, load_contestants

DIMS = [("A", "长期记忆"), ("B", "纠错/遗忘"), ("C", "经验迁移"),
        ("D", "编程"), ("E", "抗污染"), ("F", "成本")]


def load_results(results_dir):
    results = []
    for path in sorted(glob.glob(os.path.join(results_dir, "C*.json"))):
        with open(path, encoding="utf-8") as f:
            results.append(json.load(f))
    return results


def rank(results):
    main = [r for r in results if r.get("status") == "completed"
            and not r.get("mock") and r.get("category") != "B"]
    whole_agent = [r for r in results if r.get("status") == "completed"
                   and not r.get("mock") and r.get("category") == "B"]
    rest = [r for r in results if r not in main and r not in whole_agent]
    key = lambda r: -(r.get("total_points") or 0)
    return sorted(main, key=key), sorted(whole_agent, key=key), rest


def _table(rows):
    lines = ["| 排名 | 编号 | 总分 | " + " | ".join(
                 "%s" % name for _, name in DIMS) + " | tokens | 调用 |",
             "|---|---|---|" + "---|" * (len(DIMS) + 2)]
    for i, r in enumerate(rows, 1):
        dims = r.get("dimensions", {})
        cells = ["%.2f/%.0f" % (dims.get(d, {}).get("points", 0),
                                dims.get(d, {}).get("max_points", 0))
                 for d, _ in DIMS]
        usage = r.get("usage", {})
        lines.append("| %d | %s | %.2f | %s | %s | %s |" % (
            i, r["anon"], r.get("total_points") or 0, " | ".join(cells),
            usage.get("total_tokens", ""), usage.get("calls", "")))
    return lines


def build_report(results, contestants, cfg):
    main, whole_agent, rest = rank(results)
    profiles = sorted({r.get("profile") for r in results if r.get("profile")})
    lines = ["# GrowBench 评测报告", "",
             "- 模型：`%s`（统一经本地代理，OpenCode Go 通道）" % cfg["model"],
             "- profile：%s" % (", ".join(profiles) or "无结果"),
             "- 权重：长期记忆 15 / 纠错 15 / 经验迁移 25 / 编程 20 / "
             "抗污染 15 / 成本 10（满分 100）",
             "- 成本公式（事先写死）：`%s`" % cfg["cost_formula"],
             "- 规则：mock / not_run / timeout / error 不进排行榜、不记零分；"
             "B 类整机组单独列示、不与主榜混排。评分只看匿名编号与维度分。",
             "", "## 综合排行榜（真实运行）", ""]
    lines += _table(main) if main else ["_无真实运行结果（mock 与未运行不进榜）。_"]
    lines += ["", "## 整机组（B 类，单独标注，不混排）", ""]
    lines += _table(whole_agent) if whole_agent else ["_无。_"]
    lines += ["", "## 未运行 / 未进榜清单及原因", ""]
    if rest:
        lines += ["| 编号 | 类别 | 状态 | mock | 原因 |", "|---|---|---|---|---|"]
        for r in sorted(rest, key=lambda x: x["anon"]):
            reason = (r.get("not_run_reason") or
                      ("mock 冒烟，不进实测排行榜" if r.get("mock") else ""))
            lines.append("| %s | %s | %s | %s | %s |" % (
                r["anon"], r.get("category") or "", r.get("status"),
                r.get("mock"), str(reason).replace("|", "\\|")[:300]))
    else:
        lines.append("_无。_")
    lines += ["", "## 成本原始数据", "",
              "| 编号 | 状态 | input tokens | output tokens | total | 调用 | "
              "耗时(ms) | 预算熔断 | embeddings |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(results, key=lambda x: x["anon"]):
        u = r.get("usage", {})
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            r["anon"], r.get("status"), u.get("input_tokens", ""),
            u.get("output_tokens", ""), u.get("total_tokens", ""),
            u.get("calls", ""), u.get("latency_ms_total", ""),
            u.get("budget_exceeded", ""), u.get("embeddings_supported", "")))
    lines += ["", "## 版本表（固定 SHA）", "",
              "| 编号 | 项目 | 类别 | 仓库 | SHA | adapter | 状态 |",
              "|---|---|---|---|---|---|---|"]
    by_anon = {r["anon"]: r for r in results}
    for c in contestants:
        r = by_anon.get(c["anon"], {})
        lines.append("| %s | %s | %s | %s | `%s` | %s | %s |" % (
            c["anon"], c["id"], c.get("category") or "", c.get("repo") or
            "(Pi 对照，版本见 config.json pi.version)",
            (c.get("sha") or "-")[:12], c.get("adapter"),
            r.get("status", "no_result")))
    lines += ["", "_注：supermemory 为 A*——官方本地 server 二进制非开源、"
              "非由固定 SHA 构建，只能 pin server 版本；hermes-agent 为 B 类"
              "整机组。包管理器 latest 与固定 SHA 的对应关系未核实，竞品以 "
              "clone@SHA 本地构建/安装为准。_", ""]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Aggregate GrowBench results")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=".", help="dir for report.md/leaderboard.json")
    args = ap.parse_args(argv)
    cfg = load_config()
    contestants = load_contestants()
    results = load_results(args.results)
    main_rows, whole_agent, rest = rank(results)
    os.makedirs(args.out, exist_ok=True)
    report = build_report(results, contestants, cfg)
    with open(os.path.join(args.out, "report.md"), "w", encoding="utf-8") as f:
        f.write(report)
    leaderboard = {
        "model": cfg["model"], "weights": cfg["weights"],
        "cost_formula": cfg["cost_formula"],
        "leaderboard": [{"rank": i + 1, "anon": r["anon"],
                         "total_points": r.get("total_points"),
                         "dimensions": r.get("dimensions"),
                         "usage": r.get("usage")}
                        for i, r in enumerate(main_rows)],
        "whole_agent_group_B": [{"anon": r["anon"],
                                 "total_points": r.get("total_points")}
                                for r in whole_agent],
        "not_ranked": [{"anon": r["anon"], "status": r.get("status"),
                        "mock": r.get("mock"), "category": r.get("category"),
                        "reason": r.get("not_run_reason")} for r in rest],
    }
    with open(os.path.join(args.out, "leaderboard.json"), "w", encoding="utf-8") as f:
        json.dump(leaderboard, f, indent=2, ensure_ascii=False)
    print("report.md + leaderboard.json written: %d ranked, %d whole-agent, "
          "%d not ranked" % (len(main_rows), len(whole_agent), len(rest)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
