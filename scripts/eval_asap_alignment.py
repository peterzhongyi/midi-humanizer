#!/usr/bin/env python3
"""Evaluate production note matcher across the full ASAP dataset."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.data.pipeline import align_score_to_performance, build_time_warp, load_beat_times
from src.utils.midi_utils import load_notes


def evaluate_row(root: Path, row: dict) -> dict | None:
    score_path = root / row["midi_score"]
    perf_path = root / row["midi_performance"]
    score_ann = root / row["midi_score_annotations"]
    perf_ann = root / row["performance_annotations"]
    if not all(p.exists() for p in (score_path, perf_path, score_ann, perf_ann)):
        return None

    score = load_notes(str(score_path))
    perf = load_notes(str(perf_path))
    warp = build_time_warp(load_beat_times(score_ann), load_beat_times(perf_ann))
    mapping = align_score_to_performance(score, perf, warp)

    errs = [abs(perf[pi].onset - warp(score[si].onset)) for si, pi in mapping.items()]
    errs_ms = np.array(errs) * 1000.0 if errs else np.array([9999.0])

    return {
        "composer": row["composer"],
        "title": row["title"],
        "folder": row["folder"],
        "perf": perf_path.name,
        "n_score": len(score),
        "n_perf": len(perf),
        "score_cov": len(mapping) / len(score) if score else 0.0,
        "perf_cov": len(set(mapping.values())) / len(perf) if perf else 0.0,
        "med_ms": float(np.median(errs_ms)),
        "p95_ms": float(np.percentile(errs_ms, 95)),
        "gt300": float(np.mean(errs_ms > 300)),
        "gt500": float(np.mean(errs_ms > 500)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ASAP note alignment coverage")
    parser.add_argument(
        "--asap-root",
        type=Path,
        default=Path("asap-dataset-master"),
    )
    parser.add_argument(
        "--min-cov",
        type=float,
        default=0.9,
        help="Coverage threshold for 'good' match reporting",
    )
    args = parser.parse_args()
    root = args.asap_root

    rows = list(csv.DictReader((root / "metadata.csv").open(encoding="utf-8")))
    results: list[dict] = []
    errors: list[tuple[str, str, str]] = []

    for row in rows:
        try:
            r = evaluate_row(root, row)
            if r is None:
                errors.append((row["folder"], row["midi_performance"], "missing files"))
            else:
                results.append(r)
        except Exception as exc:
            errors.append((row["folder"], row["midi_performance"], str(exc)))

    print(f"Evaluated: {len(results)} performances")
    print(f"Errors/skipped: {len(errors)}")
    if not results:
        return

    cov = np.array([r["score_cov"] for r in results])
    med = np.array([r["med_ms"] for r in results])
    gt300 = np.array([r["gt300"] for r in results])

    thresholds = [0.5, 0.7, 0.8, 0.9, 0.95]
    print()
    print("=== SCORE COVERAGE (fraction of score notes matched) ===")
    for t in thresholds:
        n = int((cov >= t).sum())
        print(f"  >= {int(t * 100)}%: {n} / {len(cov)} ({100 * (cov >= t).mean():.1f}%)")

    print()
    print("=== TIMING (on matched pairs, warped clock) ===")
    print(f"  Median of per-piece medians: {np.median(med):.1f} ms")
    print(f"  Mean of per-piece medians:   {np.mean(med):.1f} ms")
    print(f"  Pieces with median > 50ms:   {(med > 50).sum()} ({100 * (med > 50).mean():.1f}%)")
    print(f"  Pieces with median > 100ms:  {(med > 100).sum()} ({100 * (med > 100).mean():.1f}%)")
    print(f"  Pieces with >30% pairs >300ms: {(gt300 > 0.3).sum()} ({100 * (gt300 > 0.3).mean():.1f}%)")

    by_piece: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in results:
        by_piece[(r["composer"], r["title"])].append(r["score_cov"])
    pcov = np.array([np.mean(v) for v in by_piece.values()])

    print()
    print(f"=== UNIQUE PIECES (avg score cov across performances): {len(by_piece)} ===")
    for t in thresholds:
        n = int((pcov >= t).sum())
        print(f"  >= {int(t * 100)}%: {n} / {len(pcov)} ({100 * (pcov >= t).mean():.1f}%)")

    print()
    print(f"=== WORST 15 PERFORMANCES (score coverage) ===")
    for r in sorted(results, key=lambda x: x["score_cov"])[:15]:
        print(
            f"  {r['score_cov'] * 100:5.1f}% med={r['med_ms']:6.1f}ms  "
            f"{r['composer']}/{r['title']}  {r['perf']}"
        )

    print()
    print("=== BY COMPOSER (mean score cov) ===")
    comp: dict[str, list[float]] = defaultdict(list)
    for r in results:
        comp[r["composer"]].append(r["score_cov"])
    for c in sorted(comp, key=lambda k: np.mean(comp[k])):
        vals = comp[c]
        print(
            f"  {c:12s}  n={len(vals):4d}  mean={100 * np.mean(vals):5.1f}%  "
            f"median={100 * np.median(vals):5.1f}%  min={100 * np.min(vals):5.1f}%"
        )

    good = [r for r in results if r["score_cov"] >= args.min_cov and r["med_ms"] <= 50]
    print()
    print(
        f"=== 'GOOD' (score cov >= {args.min_cov:.0%}, median err <= 50ms): "
        f"{len(good)} / {len(results)} ({100 * len(good) / len(results):.1f}%) ==="
    )


if __name__ == "__main__":
    main()
