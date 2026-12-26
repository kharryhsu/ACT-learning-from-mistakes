#!/usr/bin/env python3
"""Sync finished RoboTwin eval rollouts.jsonl and cuts.csv into poster/data/results.json.

Usage:
    python3 poster/scripts/sync_from_logs.py \
        --task place_burger_fries \
        --eval-dir eval_result/place_burger_fries \
        --cuts-csv runs/place_burger_fries/cuts.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def mcnemar_exact_two_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))


def load_rollouts(jsonl_path: Path) -> dict[int, dict]:
    rows: dict[int, dict] = {}
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("skipped"):
                continue
            rows[int(rec["seed"])] = rec
    return rows


def find_jsonl(eval_dir: Path, prefix: str) -> Path | None:
    matches = sorted(eval_dir.glob(f"{prefix}-*/rollouts.jsonl"))
    if matches:
        return matches[0]
    direct = eval_dir / prefix / "rollouts.jsonl"
    return direct if direct.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync eval logs and cuts.csv into poster results.json")
    parser.add_argument("--task", default="place_burger_fries")
    parser.add_argument("--eval-dir", type=Path, default=None)
    parser.add_argument("--cuts-csv", type=Path, default=None)
    parser.add_argument(
        "--results-json",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data" / "results.json",
    )
    args = parser.parse_args()

    data = json.loads(args.results_json.read_text(encoding="utf-8"))
    task_node = data["tasks"][args.task]
    updated = []

    if args.eval_dir and args.eval_dir.exists():
        base_file = find_jsonl(args.eval_dir, "demo_clean")
        base_rows = load_rollouts(base_file) if base_file else {}
        if base_rows:
            succ_steps = [r.get("steps", r.get("step", 0)) for r in base_rows.values() if r.get("success")]
            task_node["eval"]["base"] = {
                "success": sum(1 for r in base_rows.values() if r.get("success")),
                "n": len(base_rows),
                "avg_steps": round(sum(succ_steps) / len(succ_steps), 1) if succ_steps else None,
            }
            updated.append(f"base: {task_node['eval']['base']['success']}/{len(base_rows)}")

        for unit in ("frames", "takeovers", "rollouts"):
            methods = ("uniform", "moredemos", "disagreement", "risk") if unit == "frames" else ("uniform", "disagreement", "risk")
            for method in methods:
                jsonl = find_jsonl(args.eval_dir, f"cut_{method}_{unit}")
                if not jsonl:
                    continue
                rows = load_rollouts(jsonl)
                if len(rows) < 100:
                    entry = task_node["eval"][unit].setdefault(method, {})
                    entry["partial"] = {
                        "success": sum(1 for r in rows.values() if r.get("success")),
                        "n": len(rows),
                    }
                    updated.append(f"{unit}/{method} (partial): {entry['partial']['success']}/{len(rows)}")
                    continue
                common = sorted(set(rows) & set(base_rows))
                fixed = sum(1 for s in common if rows[s].get("success") and not base_rows[s].get("success"))
                broke = sum(1 for s in common if not rows[s].get("success") and base_rows[s].get("success"))
                succ_steps = [r.get("steps", r.get("step", 0)) for r in rows.values() if r.get("success")]
                succ = sum(1 for r in rows.values() if r.get("success"))
                task_node["eval"][unit][method] = {
                    "success": succ,
                    "n": len(rows),
                    "avg_steps": round(sum(succ_steps) / len(succ_steps), 1) if succ_steps else None,
                    "fixed": fixed,
                    "broke": broke,
                    "p_vs_base": round(mcnemar_exact_two_sided(fixed, broke), 4),
                }
                updated.append(f"{unit}/{method}: {succ}/{len(rows)} (+{fixed}/-{broke})")

    if args.cuts_csv and args.cuts_csv.exists():
        with args.cuts_csv.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                unit = row.get("unit", "").strip()
                method = row.get("method", "").strip()
                if unit in task_node["cuts"] and method in task_node["cuts"][unit]:
                    task_node["cuts"][unit][method] = {
                        "rollouts": int(row["rollouts"]),
                        "takeovers": int(row["takeovers"]),
                        "frames": int(row["frames"]),
                        "failed": int(row.get("failed_takeovers", row.get("failed", 0))),
                    }
                    updated.append(f"cut {unit}/{method}: F={row['frames']} T={row['takeovers']} R={row['rollouts']}")

    args.results_json.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print("Updated entries:")
    for item in updated:
        print("  -", item)


if __name__ == "__main__":
    main()
