#!/usr/bin/env python3
"""Extract per-episode ACT evaluation results from a RoboTwin log into CSV."""

import argparse
import csv
import re
from pathlib import Path


ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
RESULT_RE = re.compile(r"(Success|Fail)!.*?current seed:\s*(\d+)", re.S)
STEP_RE = re.compile(r"step:\s*(\d+)")


def extract_results(log_path: Path):
    text = ANSI_RE.sub("", log_path.read_text(errors="replace"))
    results = []
    previous_end = 0

    for match in RESULT_RE.finditer(text):
        episode_text = text[previous_end:match.end()]
        steps = STEP_RE.findall(episode_text)

        results.append({
            "Episode": len(results),
            "Success": match.group(1) == "Success",
            "Seed": int(match.group(2)),
            "Steps": int(steps[-1]) if steps else "",
        })
        previous_end = match.end()

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Extract episode results from an evaluation log into CSV."
    )
    parser.add_argument("log", type=Path, help="Path to the evaluation log")
    parser.add_argument("label", help='Round label, e.g. "Round 0"')
    parser.add_argument(
        "--csv-dir",
        type=Path,
        default=Path("eval_result_csv"),
        help="CSV output directory (default: eval_result_csv)",
    )
    args = parser.parse_args()

    if not args.log.is_file():
        parser.error(f"Log file does not exist: {args.log}")

    results = extract_results(args.log)
    if not results:
        parser.error(
            "No episode results found. Check that the log contains "
            "'Success!' or 'Fail!' followed by 'current seed:'."
        )

    # Keep filenames stable and easy to consume from update_manifest.py.
    label_match = re.fullmatch(r"\s*(round|control)\s*[_-]?\s*(\d+)\s*", args.label, re.I)
    if label_match:
        filename = f"{label_match.group(1).lower()}_{label_match.group(2)}.csv"
    else:
        safe_label = re.sub(r"[^a-zA-Z0-9_-]+", "_", args.label.strip()).strip("_")
        filename = f"{safe_label.lower() or 'results'}.csv"

    args.csv_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.csv_dir / filename

    with csv_path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["Episode", "Success", "Seed", "Steps"],
        )
        writer.writeheader()
        writer.writerows(results)

    successes = sum(row["Success"] for row in results)
    total = len(results)
    print(
        f"{args.label}: {successes}/{total} successes "
        f"({successes / total * 100:.1f}%)"
    )
    print(f"CSV saved to {csv_path}")


if __name__ == "__main__":
    main()
