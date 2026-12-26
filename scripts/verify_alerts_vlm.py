"""Run SmolVLM-256M scene verification on saved alert snapshots in alerts_log.csv.

Caches descriptions by snapshot_path so duplicate snapshots are only processed once.

Usage:
    python scripts/verify_alerts_vlm.py
    python scripts/verify_alerts_vlm.py --max-alerts 5
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.vlm_verifier import DEFAULT_VLM_MODEL, SmolVLMVerifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Enrich alerts_log.csv with SmolVLM scene descriptions."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("outputs/alerts/alerts_log.csv"),
        help="Path to alerts_log.csv",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=DEFAULT_VLM_MODEL,
        help="Hugging Face VLM model id.",
    )
    parser.add_argument(
        "--max-alerts",
        type=int,
        default=0,
        help="Optional cap on unique snapshots to process (0 = all pending).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run VLM even if vlm_description is already populated.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.csv.exists():
        print(f"[INFO] No alert log found at {args.csv}. Run src.pipeline first.")
        return

    with args.csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    if not rows:
        print("[INFO] alerts_log.csv has no alerts to verify.")
        return

    if "vlm_description" not in fieldnames:
        fieldnames.append("vlm_description")

    verifier = SmolVLMVerifier(model_name=args.model_name)
    cache: dict[str, str] = {}
    processed_unique = 0

    for row in rows:
        snap = row.get("snapshot_path", "").strip()
        existing = row.get("vlm_description", "").strip()
        if not snap:
            continue
        if existing and not args.overwrite:
            cache.setdefault(snap, existing)
            continue

        if snap in cache:
            row["vlm_description"] = cache[snap]
            continue

        if args.max_alerts > 0 and processed_unique >= args.max_alerts:
            continue

        snap_path = Path(snap)
        if not snap_path.exists():
            print(f"[SKIP] Missing snapshot: {snap_path}")
            continue

        print(f"[VLM] Describing {snap_path} ...")
        desc, elapsed = verifier.describe_file(snap_path)
        cache[snap] = desc
        row["vlm_description"] = desc
        processed_unique += 1
        print(f"      ({elapsed:.2f}s) -> {desc}")

    with args.csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(
        f"\n[DONE] Described {processed_unique} unique alert snapshot(s). "
        f"Updated {args.csv}."
    )


if __name__ == "__main__":
    main()
