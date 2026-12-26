#!/usr/bin/env python3
"""Verify internal consistency and exact McNemar p-values in poster/data/results.json."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path


def mcnemar_exact_two_sided(b: int, c: int) -> float:
    """Exact two-sided McNemar test via binomial tail sum."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def verify(data_path: Path) -> None:
    data = json.loads(data_path.read_text(encoding="utf-8"))

    for task_name, task in data["tasks"].items():
        base_succ = task["eval"]["base"]["success"]
        for unit in ("frames", "takeovers", "rollouts"):
            unit_dict = task["eval"].get(unit)
            if not unit_dict:
                continue
            for method, rec in unit_dict.items():
                succ = rec.get("success")
                if succ is None:
                    continue
                fixed = rec["fixed"]
                broke = rec["broke"]
                assert fixed - broke == succ - base_succ, (
                    f"{task_name}/{unit}/{method}: fixed({fixed}) - broke({broke}) "
                    f"!= succ({succ}) - base({base_succ})"
                )
                exact_p = mcnemar_exact_two_sided(fixed, broke)
                recorded_p = rec["p_vs_base"]
                assert abs(exact_p - recorded_p) < 5e-4, (
                    f"{task_name}/{unit}/{method}: exact p={exact_p:.6f} vs recorded {recorded_p}"
                )

        for pair_name, rec in task.get("pairwise_frames", {}).items():
            b, c = rec["discordant"]
            assert abs(c - b) == abs(rec["diff"]), f"{task_name}/{pair_name}: diff mismatch"
            exact_p = mcnemar_exact_two_sided(b, c)
            assert abs(exact_p - rec["p"]) < 5e-4, (
                f"{task_name}/{pair_name}: exact p={exact_p:.6f} vs recorded {rec['p']}"
            )

    # Sanity-check click_bell cuts equal F=1542
    cb = data["tasks"]["click_bell"]
    for m, cut in cb["cuts"]["frames"].items():
        assert cut["frames"] == cb["f_budget"], f"click_bell/{m}: frames != F"

    print(f"[OK] Verified all data invariants and exact McNemar p-values in {data_path}")


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "data" / "results.json"
    verify(path)
