#!/usr/bin/env python3
"""Diagnose ASAP alignment failure modes."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from src.data.pipeline import align_score_to_performance, build_time_warp, load_beat_times
from src.utils.midi_utils import load_notes


def main() -> None:
    root = Path("asap-dataset-master")
    rows = list(csv.DictReader((root / "metadata.csv").open(encoding="utf-8")))

    data: list[dict] = []
    for row in rows:
        score = load_notes(str(root / row["midi_score"]))
        perf = load_notes(str(root / row["midi_performance"]))
        sb = load_beat_times(root / row["midi_score_annotations"])
        pb = load_beat_times(root / row["performance_annotations"])
        warp = build_time_warp(sb, pb)
        mapping = align_score_to_performance(score, perf, warp)
        cov = len(mapping) / len(score)
        data.append(
            {
                "cov": cov,
                "composer": row["composer"],
                "title": row["title"],
                "n_score": len(score),
                "n_perf": len(perf),
                "note_ratio": len(perf) / len(score),
                "n_sb": len(sb),
                "n_pb": len(pb),
                "beat_mismatch": abs(len(sb) - len(pb)),
            }
        )

    cov = np.array([d["cov"] for d in data])
    note_ratio = np.array([d["note_ratio"] for d in data])
    beat_mm = np.array([d["beat_mismatch"] for d in data])

    good = cov >= 0.9
    bad = cov < 0.5

    print("=== NOTE COUNT RATIO perf/score ===")
    print(f"  Good (cov>=90%): mean={note_ratio[good].mean():.3f} median={np.median(note_ratio[good]):.3f}")
    print(f"  Bad  (cov<50%):  mean={note_ratio[bad].mean():.3f} median={np.median(note_ratio[bad]):.3f}")
    print(f"  All:             mean={note_ratio.mean():.3f} median={np.median(note_ratio):.3f}")

    print()
    print("=== BEAT COUNT MISMATCH |score_beats - perf_beats| ===")
    print(
        f"  Good: mean={beat_mm[good].mean():.1f} median={np.median(beat_mm[good]):.0f} "
        f"zero={100 * (beat_mm[good] == 0).mean():.1f}%"
    )
    print(
        f"  Bad:  mean={beat_mm[bad].mean():.1f} median={np.median(beat_mm[bad]):.0f} "
        f"zero={100 * (beat_mm[bad] == 0).mean():.1f}%"
    )
    print(
        f"  All:  mean={beat_mm.mean():.1f} median={np.median(beat_mm):.0f} "
        f"zero={100 * (beat_mm == 0).mean():.1f}%"
    )

    print()
    print("=== CORRELATIONS with score coverage ===")
    for name, arr in [
        ("note_ratio", note_ratio),
        ("beat_mismatch", beat_mm),
        ("n_score", np.array([d["n_score"] for d in data])),
    ]:
        r = float(np.corrcoef(arr, cov)[0, 1])
        print(f"  {name}: r={r:.3f}")

    print()
    print("=== Bach Italian_concerto detail ===")
    for d in data:
        if d["title"] == "Italian_concerto":
            print(
                f"  cov={d['cov'] * 100:.1f}% score={d['n_score']} perf={d['n_perf']} "
                f"ratio={d['note_ratio']:.3f} beats {d['n_sb']}/{d['n_pb']} "
                f"mm={d['beat_mismatch']}"
            )

    near1 = (note_ratio > 0.95) & (note_ratio < 1.05) & (cov < 0.5)
    print()
    print(f"=== Note ratio ~1.0 but cov<50%: {int(near1.sum())} performances ===")
    if near1.any():
        sub = [data[i] for i in range(len(data)) if near1[i]]
        for d in sorted(sub, key=lambda x: x["cov"])[:10]:
            print(
                f"  cov={d['cov'] * 100:.1f}% {d['composer']}/{d['title']} "
                f"score={d['n_score']} beats mm={d['beat_mismatch']}"
            )


if __name__ == "__main__":
    main()
