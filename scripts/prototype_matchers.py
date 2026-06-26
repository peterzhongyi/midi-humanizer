#!/usr/bin/env python3
"""Prototype and compare improved alignment strategies."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import mido
import numpy as np
from scipy.optimize import linear_sum_assignment

from src.data.pipeline import build_time_warp, load_beat_times, score_note_order
from src.utils.midi_utils import NoteEvent, load_notes


def load_score_track_indices(midi_path: str) -> tuple[list[NoteEvent], list[list[int]]]:
    """Return merged score notes and per-track global indices into that list."""
    merged = load_notes(midi_path)
    key_to_indices: dict[tuple[float, int], list[int]] = {}
    for i, n in enumerate(merged):
        key_to_indices.setdefault((round(n.onset, 4), n.pitch), []).append(i)

    mid = mido.MidiFile(midi_path)
    track_indices: list[list[int]] = []
    for track in mid.tracks:
        tempo = 500000
        tick = 0
        abs_t = 0.0
        active: dict[int, tuple[float, int]] = {}
        local: list[tuple[float, int]] = []
        for msg in track:
            tick += msg.time
            if msg.type == "set_tempo":
                tempo = msg.tempo
            abs_t = mido.tick2second(tick, mid.ticks_per_beat, tempo)
            if msg.type == "note_on" and msg.velocity > 0:
                active[msg.note] = (abs_t, msg.velocity)
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                if msg.note in active:
                    onset, _ = active.pop(msg.note)
                    local.append((round(onset, 4), msg.note))
        if not local:
            continue
        indices: list[int] = []
        used: dict[tuple[float, int], int] = {}
        for key in local:
            bucket = key_to_indices.get(key, [])
            take = used.get(key, 0)
            if take < len(bucket):
                indices.append(bucket[take])
                used[key] = take + 1
        if indices:
            track_indices.append(indices)
    return merged, track_indices


def match_windowed_hungarian(
    score: list[NoteEvent],
    perf: list[NoteEvent],
    warp: callable,
    window: int = 80,
    max_cost: float = 1.0,
    allow_reuse: bool = False,
    use_active_window: bool = False,
    active_slack: float = 0.15,
) -> dict[int, int]:
    order = score_note_order(score)
    mapping: dict[int, int] = {}
    used_perf: set[int] = set()

    i = 0
    while i < len(order):
        score_win = order[i : i + window]
        if not score_win:
            break

        t0 = warp(score[score_win[0]].onset) - 0.25
        t1 = warp(score[score_win[-1]].onset) + 1.0
        perf_cand = [
            pi
            for pi, pn in enumerate(perf)
            if (allow_reuse or pi not in used_perf) and t0 <= pn.onset <= t1 + max_cost
        ]
        if perf_cand:
            n_s, n_p = len(score_win), len(perf_cand)
            big = 1e6
            cost = np.full((n_s, n_p), big, dtype=np.float64)
            for ri, si in enumerate(score_win):
                target = warp(score[si].onset)
                for cj, pi in enumerate(perf_cand):
                    pn = perf[pi]
                    if score[si].pitch != pn.pitch:
                        continue
                    if use_active_window:
                        if not (pn.onset - active_slack <= target <= pn.offset + active_slack):
                            continue
                        tc = abs(pn.onset - target)
                    else:
                        tc = abs(pn.onset - target)
                    if tc <= max_cost:
                        cost[ri, cj] = tc

            row_ind, col_ind = linear_sum_assignment(cost)
            for ri, cj in zip(row_ind, col_ind):
                if cost[ri, cj] >= big / 2:
                    continue
                si = score_win[ri]
                pi = perf_cand[cj]
                if not allow_reuse and pi in used_perf:
                    continue
                mapping[si] = pi
                used_perf.add(pi)

        i += window - 10

    return mapping


def match_active_greedy(
    score: list[NoteEvent],
    perf: list[NoteEvent],
    warp: callable,
    active_slack: float = 0.15,
) -> dict[int, int]:
    """Many-to-one: score re-articulations can map to a sustained perf note."""
    mapping: dict[int, int] = {}
    for si in score_note_order(score):
        sn = score[si]
        target = warp(sn.onset)
        best_pi: int | None = None
        best_cost = float("inf")
        for pi, pn in enumerate(perf):
            if pn.pitch != sn.pitch:
                continue
            if not (pn.onset - active_slack <= target <= pn.offset + active_slack):
                continue
            cost = abs(pn.onset - target)
            if cost < best_cost:
                best_cost = cost
                best_pi = pi
        if best_pi is not None:
            mapping[si] = best_pi
    return mapping


def match_track_aware(
    score_path: str,
    perf: list[NoteEvent],
    warp: callable,
    *,
    use_active_window: bool = True,
) -> dict[int, int]:
    """Match each score track separately, then remap to merged score indices."""
    merged_score, track_indices = load_score_track_indices(score_path)

    mapping: dict[int, int] = {}
    for global_indices in track_indices:
        track_notes = [merged_score[i] for i in global_indices]
        local = match_active_greedy(track_notes, perf, warp) if use_active_window else match_windowed_hungarian(
            track_notes, perf, warp, allow_reuse=True
        )
        for li, pi in local.items():
            mapping[global_indices[li]] = pi
    return mapping


def coverage(mapping: dict[int, int], n_score: int) -> float:
    return len(mapping) / n_score if n_score else 0.0


def eval_piece(score_path: Path, perf_path: Path, warp: callable) -> dict[str, float]:
    score = load_notes(str(score_path))
    perf = load_notes(str(perf_path))
    strategies = {
        "current": match_windowed_hungarian(score, perf, warp),
        "active_many_to_one": match_active_greedy(score, perf, warp),
        "track_active": match_track_aware(str(score_path), perf, warp),
        "windowed_reuse_active": match_windowed_hungarian(
            score, perf, warp, allow_reuse=True, use_active_window=True
        ),
    }
    return {name: coverage(m, len(score)) for name, m in strategies.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--piece-dir", type=Path, default=None)
    parser.add_argument("--sample", type=int, default=0, help="Evaluate N random metadata rows")
    args = parser.parse_args()

    if args.piece_dir:
        piece = args.piece_dir
        perf_mids = sorted(piece.glob("*M.mid"))
        warp = build_time_warp(
            load_beat_times(piece / "midi_score_annotations.txt"),
            load_beat_times(piece / f"{perf_mids[0].stem}_annotations.txt"),
        )
        print(args.piece_dir.name, eval_piece(piece / "midi_score.mid", perf_mids[0], warp))
        return

    root = Path("asap-dataset-master")
    rows = list(csv.DictReader((root / "metadata.csv").open(encoding="utf-8")))
    if args.sample:
        rows = rows[:: max(1, len(rows) // args.sample)][: args.sample]

    sums: dict[str, float] = {}
    n = 0
    for row in rows:
        score_path = root / row["midi_score"]
        perf_path = root / row["midi_performance"]
        if not score_path.exists() or not perf_path.exists():
            continue
        warp = build_time_warp(
            load_beat_times(root / row["midi_score_annotations"]),
            load_beat_times(root / row["performance_annotations"]),
        )
        res = eval_piece(score_path, perf_path, warp)
        for k, v in res.items():
            sums[k] = sums.get(k, 0.0) + v
        n += 1

    print(f"Compared {n} performances (mean score coverage):")
    for name, total in sorted(sums.items(), key=lambda kv: kv[1], reverse=True):
        print(f"  {name:24s} {100 * total / n:5.1f}%")


if __name__ == "__main__":
    main()
