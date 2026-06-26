#!/usr/bin/env python3
"""Build cached training tensors from ASAP metadata (composer-filtered)."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

from src.data.pipeline import extract_performance_sample, normalize_targets, save_sample

DEFAULT_COMPOSERS = ("Bach", "Haydn", "Mozart")


def _safe_name(text: str) -> str:
    return re.sub(r"[^\w.-]+", "_", text).strip("_")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ASAP training cache from metadata")
    parser.add_argument(
        "--asap-root",
        type=Path,
        default=Path("asap-dataset-master"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data_root/bhm"),
    )
    parser.add_argument(
        "--composers",
        nargs="+",
        default=list(DEFAULT_COMPOSERS),
        help="Composer names to include (default: Bach Haydn Mozart)",
    )
    parser.add_argument(
        "--min-match-frac",
        type=float,
        default=0.0,
        help="Skip performances below this matched-note fraction",
    )
    args = parser.parse_args()

    composer_set = set(args.composers)
    rows = list(csv.DictReader((args.asap_root / "metadata.csv").open(encoding="utf-8")))
    selected = [r for r in rows if r["composer"] in composer_set]

    manifest: list[dict] = []
    skipped = 0
    for row in selected:
        score_mid = args.asap_root / row["midi_score"]
        perf_mid = args.asap_root / row["midi_performance"]
        score_ann = args.asap_root / row["midi_score_annotations"]
        perf_ann = args.asap_root / row["performance_annotations"]
        if not all(p.exists() for p in (score_mid, perf_mid, score_ann, perf_ann)):
            skipped += 1
            continue

        try:
            raw = extract_performance_sample(score_mid, perf_mid, score_ann, perf_ann)
        except Exception as exc:
            print(f"SKIP {row['folder']}/{perf_mid.name}: {exc}")
            skipped += 1
            continue

        match_frac = raw.num_matched / raw.num_notes if raw.num_notes else 0.0
        if match_frac < args.min_match_frac:
            skipped += 1
            continue

        rel = args.out_dir / _safe_name(row["composer"]) / _safe_name(row["title"])
        out_path = rel / f"{perf_mid.stem}.pt"
        save_sample(normalize_targets(raw), out_path)

        manifest.append(
            {
                "composer": row["composer"],
                "title": row["title"],
                "folder": row["folder"],
                "performance": perf_mid.name,
                "path": str(out_path).replace("\\", "/"),
                "num_notes": raw.num_notes,
                "num_matched": raw.num_matched,
                "match_frac": round(match_frac, 4),
            }
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if manifest:
        avg_match = sum(e["match_frac"] for e in manifest) / len(manifest)
        pieces = len({(e["composer"], e["title"]) for e in manifest})
    else:
        avg_match = 0.0
        pieces = 0

    print(f"Composers: {', '.join(args.composers)}")
    print(f"Saved: {len(manifest)} performances ({pieces} unique pieces)")
    print(f"Skipped: {skipped}")
    print(f"Mean match fraction: {100 * avg_match:.1f}%")
    print(f"Manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
