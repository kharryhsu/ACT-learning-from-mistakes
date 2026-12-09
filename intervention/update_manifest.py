#!/usr/bin/env python3
"""Update the auto-generated results section in a Markdown experiment manifest."""

import argparse
import csv
import re
from pathlib import Path


START_MARKER = "<!-- AUTO-GENERATED RESULTS START -->"
END_MARKER = "<!-- AUTO-GENERATED RESULTS END -->"


def load_round(csv_path: Path):
    rows = []
    with csv_path.open(newline="") as file:
        for row in csv.DictReader(file):
            success_value = row["Success"].strip().lower()
            rows.append({
                "episode": int(row["Episode"]),
                "success": success_value in {"true", "1", "yes"},
                "seed": int(row["Seed"]),
                "steps": row.get("Steps", "").strip(),
            })
    return rows


def round_number(path: Path):
    match = re.search(r"round_(\d+)", path.stem, re.I)
    return int(match.group(1)) if match else None


def render_seed_rows(rows, per_row=10):
    lines = [
        "Seeds in run order, 10 per row. **Bold = success.**",
        "",
    ]
    for start in range(0, len(rows), per_row):
        chunk = rows[start:start + per_row]
        end = start + len(chunk) - 1
        seeds = [
            f"**{row['seed']}**" if row["success"] else str(row["seed"])
            for row in chunk
        ]
        lines.append(f"ep {start:>2}-{end:<2}: {' '.join(seeds)}  ")
    return lines


def label_for(path: Path):
    n = round_number(path)
    return f"Round {n}" if n is not None else path.stem.replace("_", " ").capitalize()


def control_of(path: Path):
    match = re.search(r"control_(\d+)", path.stem, re.I)
    return int(match.group(1)) if match else None


def render_results(csv_dir: Path):
    csv_files = sorted(
        csv_dir.glob("*.csv"),
        key=lambda p: (round_number(p) is None, round_number(p) or 0, p.name),
    )
    if not csv_files:
        return [
            "No CSV files found in `eval_result_csv/` yet.",
            "",
        ]

    items = []
    for path in csv_files:
        rows = load_round(path)
        if not rows:
            continue
        successes = sum(row["success"] for row in rows)
        items.append({
            "number": round_number(path),
            "label": label_for(path),
            "path": path,
            "rows": rows,
            "successes": successes,
            "total": len(rows),
            "control_of": control_of(path),
        })

    numbered = [i for i in items if i["number"] is not None]
    extras = [i for i in items if i["number"] is None]

    # order: each control sits right after the round it matches
    ordered = []
    for n in numbered:
        ordered.append(n)
        ordered += [x for x in extras if x["control_of"] == n["number"]]
    matched = {n["number"] for n in numbered}
    ordered += [x for x in extras if x["control_of"] not in matched]

    # pairs: consecutive rounds, plus each control against its matching round
    pairs = [(a, b, "→") for a, b in zip(numbered, numbered[1:])]
    for x in extras:
        target = next((n for n in numbered if n["number"] == x["control_of"]), None)
        if target is None and numbered:
            target = numbered[-1]
        if target is not None:
            pairs.append((target, x, "vs"))

    lines = [
        "## Evaluation summary",
        "",
        "| Run | Episodes | Successes | Success rate | CSV |",
        "|---|---:|---:|---:|---|",
    ]
    for item in items:
        rate = item["successes"] / item["total"] * 100
        lines.append(
            f"| {item['label']} | {item['total']} | "
            f"{item['successes']} | {rate:.1f}% | `{item['path'].as_posix()}` |"
        )

    # Compare by seed, not by episode index. Seeds may be skipped.
    if pairs:
        lines += ["", "## Changes between runs", ""]
        for previous, current, sep in pairs:
            prev_by_seed = {r["seed"]: r["success"] for r in previous["rows"]}
            curr_by_seed = {r["seed"]: r["success"] for r in current["rows"]}
            common = sorted(prev_by_seed.keys() & curr_by_seed.keys())
            improved = [s for s in common if not prev_by_seed[s] and curr_by_seed[s]]
            regressed = [s for s in common if prev_by_seed[s] and not curr_by_seed[s]]
            both_ok = [s for s in common if prev_by_seed[s] and curr_by_seed[s]]
            both_fail = [s for s in common if not prev_by_seed[s] and not curr_by_seed[s]]

            lines += [
                f"### {previous['label']} {sep} {current['label']}",
                "",
                f"- Seeds present in both: {len(common)}",
                f"- Failure → success: {len(improved)}"
                + (f" (`{', '.join(map(str, improved))}`)" if improved else ""),
                f"- Success → failure: {len(regressed)}"
                + (f" (`{', '.join(map(str, regressed))}`)" if regressed else ""),
                f"- Success in both: {len(both_ok)}",
                f"- Failure in both: {len(both_fail)}",
                "",
            ]

    for item in items:
        lines += [
            f"## {item['label']} per-episode results",
            "",
            f"- CSV: `{item['path'].as_posix()}`",
            f"- Success: {item['successes']}/{item['total']} "
            f"({item['successes'] / item['total'] * 100:.1f}%)",
            "",
            *render_seed_rows(item["rows"]),
            "",
        ]

    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "manifest",
        nargs="?",
        type=Path,
        default=Path("data_manifest.md"),
        help="Markdown manifest (default: data_manifest.md)",
    )
    parser.add_argument(
        "--csv-dir",
        type=Path,
        default=Path("eval_result_csv"),
        help="Directory containing round CSV files",
    )
    args = parser.parse_args()

    if not args.manifest.is_file():
        parser.error(f"Manifest does not exist: {args.manifest}")

    markdown = args.manifest.read_text()
    if START_MARKER not in markdown or END_MARKER not in markdown:
        parser.error(
            "Manifest must contain both generated-section markers:\n"
            f"{START_MARKER}\n...\n{END_MARKER}"
        )

    generated = "\n".join([
        START_MARKER,
        "",
        *render_results(args.csv_dir),
        END_MARKER,
    ])

    pattern = re.compile(
        re.escape(START_MARKER) + r".*?" + re.escape(END_MARKER),
        re.S,
    )
    updated, count = pattern.subn(lambda _: generated, markdown, count=1)
    if count != 1:
        parser.error("Could not locate exactly one generated results section.")

    args.manifest.write_text(updated)
    print(f"Updated {args.manifest} from CSV files in {args.csv_dir}")


if __name__ == "__main__":
    main()
