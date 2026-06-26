#!/usr/bin/env python3
"""Generate an interactive HTML viewer for score↔performance note alignment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data.pipeline import align_score_to_performance, build_time_warp, load_beat_times
from src.utils.midi_utils import NoteEvent, load_notes

TEMPLATE_PATH = Path(__file__).resolve().parent / "alignment_viewer" / "template.html"


def _note_dict(index: int, note: NoteEvent) -> dict:
    return {
        "index": index,
        "pitch": note.pitch,
        "onset": round(note.onset, 6),
        "offset": round(note.offset, 6),
        "velocity": note.velocity,
    }


def load_mapping(path: Path) -> dict[int, int]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "score_to_perf" in raw:
        raw = raw["score_to_perf"]
    return {int(k): int(v) for k, v in raw.items()}


def build_bundle(
    score_path: Path,
    perf_path: Path,
    mapping: dict[int, int],
    score_ann: Path | None = None,
    perf_ann: Path | None = None,
) -> dict:
    score_notes = load_notes(str(score_path))
    perf_notes = load_notes(str(perf_path))

    warped_onsets: dict[int, float] | None = None
    if score_ann and perf_ann and score_ann.exists() and perf_ann.exists():
        warp = build_time_warp(load_beat_times(score_ann), load_beat_times(perf_ann))
        warped_onsets = {i: round(float(warp(n.onset)), 6) for i, n in enumerate(score_notes)}

    return {
        "meta": {
            "score_label": score_path.name,
            "perf_label": perf_path.name,
        },
        "score": [_note_dict(i, n) for i, n in enumerate(score_notes)],
        "perf": [_note_dict(i, n) for i, n in enumerate(perf_notes)],
        "mapping": {str(si): pi for si, pi in sorted(mapping.items())},
        "warped_onsets": warped_onsets,
    }


def render_html(bundle: dict, template: Path = TEMPLATE_PATH) -> str:
    html = template.read_text(encoding="utf-8")
    embedded = json.dumps(bundle, separators=(",", ":"))
    placeholder = "__EMBEDDED_DATA__"
    if placeholder not in html:
        raise RuntimeError(f"Template missing {placeholder!r}")
    return html.replace(placeholder, embedded)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build interactive HTML alignment viewer for two MIDI files",
    )
    parser.add_argument("--score", type=Path, default=None, help="Score MIDI path")
    parser.add_argument("--perf", type=Path, default=None, help="Performance MIDI path")
    parser.add_argument(
        "--mapping",
        type=Path,
        default=None,
        help='JSON dict of score_idx→perf_idx, or {"score_to_perf": {...}}',
    )
    parser.add_argument(
        "--auto-align",
        action="store_true",
        help="Compute mapping via align_score_to_performance (needs beat annotations)",
    )
    parser.add_argument("--score-ann", type=Path, default=None, help="Score beat annotations TSV")
    parser.add_argument("--perf-ann", type=Path, default=None, help="Performance beat annotations TSV")
    parser.add_argument(
        "--piece-dir",
        type=Path,
        default=None,
        help="ASAP piece folder (sets score/perf/ann paths; first *M.mid performance)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/alignment_viewer.html"),
        help="Output HTML path",
    )
    parser.add_argument(
        "--bundle-json",
        type=Path,
        default=None,
        help="Also write standalone bundle JSON (reloadable in the viewer)",
    )
    args = parser.parse_args()

    score_path = args.score
    perf_path = args.perf
    score_ann = args.score_ann
    perf_ann = args.perf_ann

    if args.piece_dir:
        piece = args.piece_dir
        score_path = piece / "midi_score.mid"
        perf_mids = sorted(piece.glob("*M.mid"))
        if not perf_mids:
            perf_mids = sorted(p for p in piece.glob("*.mid") if p.name != "midi_score.mid")
        if not perf_mids:
            raise SystemExit(f"No performance MIDI in {piece}")
        perf_path = perf_mids[0]
        score_ann = piece / "midi_score_annotations.txt"
        perf_ann = piece / f"{perf_path.stem}_annotations.txt"

    if not score_path.exists():
        raise SystemExit(f"Score MIDI not found: {score_path}")
    if not perf_path.exists():
        raise SystemExit(f"Performance MIDI not found: {perf_path}")
    if args.score is None and args.perf is None and args.piece_dir is None:
        raise SystemExit("Provide --piece-dir or both --score and --perf")

    if args.mapping:
        mapping = load_mapping(args.mapping)
    elif args.auto_align or (score_ann and perf_ann):
        if not score_ann or not perf_ann:
            raise SystemExit("--auto-align requires --score-ann and --perf-ann (or --piece-dir)")
        score_notes = load_notes(str(score_path))
        perf_notes = load_notes(str(perf_path))
        warp = build_time_warp(load_beat_times(score_ann), load_beat_times(perf_ann))
        mapping = align_score_to_performance(score_notes, perf_notes, warp)
        print(f"Auto-aligned: {len(mapping)}/{len(score_notes)} score notes matched")
    else:
        raise SystemExit("Provide --mapping, --auto-align, or beat annotations via --piece-dir")

    bundle = build_bundle(score_path, perf_path, mapping, score_ann, perf_ann)

    if args.bundle_json:
        args.bundle_json.parent.mkdir(parents=True, exist_ok=True)
        args.bundle_json.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
        print(f"Bundle JSON -> {args.bundle_json}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_html(bundle), encoding="utf-8")
    print(f"Viewer HTML -> {args.out}")
    print("Open in a browser. Click mapping rows or notes to highlight pairs.")


if __name__ == "__main__":
    main()
