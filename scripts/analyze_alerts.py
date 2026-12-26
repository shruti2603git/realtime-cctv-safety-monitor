"""Summarize outputs/alerts/alerts_log.csv for Phase 3 false-alert analysis.

After running the pipeline, inspect snapshots in outputs/alerts/ and fill the
`manual_label` column in alerts_log.csv with `TP` (true positive) or `FP` (false positive).

Usage:
    python scripts/analyze_alerts.py
    python scripts/analyze_alerts.py --csv outputs/alerts/alerts_log.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze logged CCTV alerts and TP/FP rates.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("outputs/alerts/alerts_log.csv"),
        help="Path to alerts_log.csv",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.csv.exists():
        print(f"[INFO] No alert log found at {args.csv}. Run src.pipeline first.")
        return

    with args.csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    total = len(rows)
    if total == 0:
        print(f"[INFO] {args.csv} exists but has 0 alerts logged.")
        return

    confs = [float(r["confidence"]) for r in rows if r.get("confidence")]
    labels = [r.get("manual_label", "").strip().upper() for r in rows]
    tp = sum(1 for lbl in labels if lbl == "TP")
    fp = sum(1 for lbl in labels if lbl == "FP")
    unlabeled = total - tp - fp

    print("=== Alert Log Summary ===")
    print(f"CSV file        : {args.csv}")
    print(f"Total alerts    : {total}")
    if confs:
        print(f"Confidence avg  : {sum(confs) / len(confs):.3f} (min={min(confs):.3f}, max={max(confs):.3f})")
    print(f"Manual TP       : {tp}")
    print(f"Manual FP       : {fp}")
    print(f"Unlabeled       : {unlabeled}")

    reviewed = tp + fp
    if reviewed > 0:
        precision = (tp / reviewed) * 100.0
        fp_rate = (fp / reviewed) * 100.0
        print(f"Precision       : {precision:.1f}%")
        print(f"False Alert Rate: {fp_rate:.1f}%")
    else:
        print(
            "\nTip: Open outputs/alerts/alerts_log.csv and mark each snapshot as "
            "`TP` or `FP` in the `manual_label` column, then re-run this script."
        )


if __name__ == "__main__":
    main()
