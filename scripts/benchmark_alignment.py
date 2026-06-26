#!/usr/bin/env python3
"""Compare score-performance note matching strategies on an ASAP piece."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.data.pipeline import (
    _onset_key,
    build_chord_metadata,
    build_time_warp,
    load_beat_times,
    score_note_order,
)
from src.utils.midi_utils import NoteEvent, load_notes


@dataclass
class MatchResult:
    name: str
    mapping: dict[int, int]  # score_idx -> perf_idx

    @property
    def n_matched(self) -> int:
        return len(self.mapping)


@dataclass
class MatchMetrics:
    name: str
    score_matched: int
    score_total: int
    perf_matched: int
    perf_total: int
    median_err_ms: float
    p95_err_ms: float
    frac_err_gt_300ms: float
    frac_err_gt_500ms: float
    composite: float


def evaluate(
    name: str,
    mapping: dict[int, int],
    score: list[NoteEvent],
    perf: list[NoteEvent],
    warp: callable,
) -> MatchMetrics:
    errs = [
        abs(perf[pi].onset - warp(score[si].onset)) for si, pi in mapping.items()
    ]
    if not errs:
        return MatchMetrics(name, 0, len(score), 0, len(perf), 9999, 9999, 1, 1, -9999)

    errs_ms = np.array(errs) * 1000.0
    score_cov = len(mapping) / len(score)
    perf_cov = len(set(mapping.values())) / len(perf)
    med = float(np.median(errs_ms))
    p95 = float(np.percentile(errs_ms, 95))
    f300 = float(np.mean(errs_ms > 300))
    f500 = float(np.mean(errs_ms > 500))

    # Favor coverage + timing precision; penalize likely wrong pairs.
    composite = (
        100.0 * score_cov
        + 20.0 * perf_cov
        - 0.15 * med
        - 25.0 * f300
        - 50.0 * f500
    )
    return MatchMetrics(
        name=name,
        score_matched=len(mapping),
        score_total=len(score),
        perf_matched=len(set(mapping.values())),
        perf_total=len(perf),
        median_err_ms=med,
        p95_err_ms=p95,
        frac_err_gt_300ms=f300,
        frac_err_gt_500ms=f500,
        composite=composite,
    )


# --- Matchers ----------------------------------------------------------------


def match_greedy_beat_aware(
    score: list[NoteEvent],
    perf: list[NoteEvent],
    warp: callable,
    max_onset_cost: float = 0.75,
) -> dict[int, int]:
    mapping: dict[int, int] = {}
    used_perf: set[int] = set()
    last_perf_onset = -1.0

    for si in score_note_order(score):
        sn = score[si]
        target_t = warp(sn.onset)
        best_pi: int | None = None
        best_cost = float("inf")

        for pi, pn in enumerate(perf):
            if pi in used_perf or pn.pitch != sn.pitch:
                continue
            if pn.onset < last_perf_onset - 0.001:
                continue
            cost = abs(pn.onset - target_t)
            if cost < best_cost and cost <= max_onset_cost:
                best_cost = cost
                best_pi = pi

        if best_pi is not None:
            mapping[si] = best_pi
            used_perf.add(best_pi)
            last_perf_onset = perf[best_pi].onset

    return mapping


def match_needleman_wunsch(
    score: list[NoteEvent],
    perf: list[NoteEvent],
    gap_penalty: float = 0.6,
) -> dict[int, int]:
    s_pitches = [n.pitch for n in score]
    p_pitches = [n.pitch for n in perf]
    n, m = len(s_pitches), len(p_pitches)

    dp = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    bt = np.zeros((n + 1, m + 1), dtype=np.int8)
    dp[0, 0] = 0.0

    for i in range(1, n + 1):
        dp[i, 0] = dp[i - 1, 0] + gap_penalty
        bt[i, 0] = 1
    for j in range(1, m + 1):
        dp[0, j] = dp[0, j - 1] + gap_penalty
        bt[0, j] = 2

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            match_cost = 0.0 if s_pitches[i - 1] == p_pitches[j - 1] else 1.0
            candidates = (
                (dp[i - 1, j - 1] + match_cost, 0),
                (dp[i - 1, j] + gap_penalty, 1),
                (dp[i, j - 1] + gap_penalty, 2),
            )
            dp[i, j], bt[i, j] = min(candidates, key=lambda x: x[0])

    mapping: dict[int, int] = {}
    i, j = n, m
    while i > 0 and j > 0:
        move = bt[i, j]
        if move == 0:
            if s_pitches[i - 1] == p_pitches[j - 1]:
                mapping[i - 1] = j - 1
            i -= 1
            j -= 1
        elif move == 1:
            i -= 1
        else:
            j -= 1
    return mapping


def match_dtw_pitch_time(
    score: list[NoteEvent],
    perf: list[NoteEvent],
    warp: callable,
    time_scale: float = 2.0,
    gap_cost: float = 0.45,
    max_time_cost: float = 1.25,
) -> dict[int, int]:
    """DTW with match cost = time distance on warped clock (pitch must match)."""
    n, m = len(score), len(perf)
    dp = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    bt = np.zeros((n + 1, m + 1), dtype=np.int8)
    dp[0, 0] = 0.0

    for i in range(1, n + 1):
        dp[i, 0] = dp[i - 1, 0] + gap_cost
        bt[i, 0] = 1
    for j in range(1, m + 1):
        dp[0, j] = dp[0, j - 1] + gap_cost
        bt[0, j] = 2

    for i in range(1, n + 1):
        sn = score[i - 1]
        for j in range(1, m + 1):
            pn = perf[j - 1]
            if sn.pitch == pn.pitch:
                tc = time_scale * abs(warp(sn.onset) - pn.onset)
                match = dp[i - 1, j - 1] + (tc if tc <= max_time_cost else np.inf)
            else:
                match = np.inf
            skip_s = dp[i - 1, j] + gap_cost
            skip_p = dp[i, j - 1] + gap_cost
            best = min(match, skip_s, skip_p)
            dp[i, j] = best
            if best == match:
                bt[i, j] = 0
            elif best == skip_s:
                bt[i, j] = 1
            else:
                bt[i, j] = 2

    mapping: dict[int, int] = {}
    i, j = n, m
    while i > 0 and j > 0:
        move = bt[i, j]
        if move == 0:
            if score[i - 1].pitch == perf[j - 1].pitch:
                mapping[i - 1] = j - 1
            i -= 1
            j -= 1
        elif move == 1:
            i -= 1
        else:
            j -= 1
    return mapping


def match_chord_first(
    score: list[NoteEvent],
    perf: list[NoteEvent],
    warp: callable,
    leader_max_cost: float = 0.85,
    intra_window: float = 0.6,
) -> dict[int, int]:
    """Match chord leaders globally in order, then assign chord tones locally."""
    meta = build_chord_metadata(score)
    groups: dict[int, list[int]] = {}
    for i, cm in enumerate(meta):
        groups.setdefault(cm.chord_id, []).append(i)

    mapping: dict[int, int] = {}
    used_perf: set[int] = set()
    last_leader_perf_onset = -1.0

    for chord_id in sorted(groups.keys()):
        idxs = sorted(groups[chord_id], key=lambda i: score[i].pitch)
        leader_si = idxs[0]
        sn = score[leader_si]
        target = warp(sn.onset)

        best_pi: int | None = None
        best_cost = float("inf")
        for pi, pn in enumerate(perf):
            if pi in used_perf or pn.pitch != sn.pitch:
                continue
            if pn.onset < last_leader_perf_onset - 0.001:
                continue
            cost = abs(pn.onset - target)
            if cost < best_cost and cost <= leader_max_cost:
                best_cost = cost
                best_pi = pi

        if best_pi is None:
            continue

        mapping[leader_si] = best_pi
        used_perf.add(best_pi)
        leader_onset = perf[best_pi].onset
        last_leader_perf_onset = leader_onset

        for si in idxs[1:]:
            sn = score[si]
            best_tone: int | None = None
            best_tone_cost = float("inf")
            for pi, pn in enumerate(perf):
                if pi in used_perf or pn.pitch != sn.pitch:
                    continue
                if not (leader_onset - 0.05 <= pn.onset <= leader_onset + intra_window):
                    continue
                cost = abs(pn.onset - target)
                if cost < best_tone_cost:
                    best_tone_cost = cost
                    best_tone = pi
            if best_tone is not None:
                mapping[si] = best_tone
                used_perf.add(best_tone)

    return mapping


def match_chord_hungarian(
    score: list[NoteEvent],
    perf: list[NoteEvent],
    warp: callable,
    leader_max_cost: float = 0.85,
    intra_window: float = 0.6,
) -> dict[int, int]:
    """Chord-first leaders + Hungarian assignment within each chord."""
    meta = build_chord_metadata(score)
    groups: dict[int, list[int]] = {}
    for i, cm in enumerate(meta):
        groups.setdefault(cm.chord_id, []).append(i)

    mapping: dict[int, int] = {}
    used_perf: set[int] = set()
    last_leader_perf_onset = -1.0

    for chord_id in sorted(groups.keys()):
        idxs = sorted(groups[chord_id], key=lambda i: score[i].pitch)
        leader_si = idxs[0]
        sn = score[leader_si]
        target = warp(sn.onset)

        best_pi: int | None = None
        best_cost = float("inf")
        for pi, pn in enumerate(perf):
            if pi in used_perf or pn.pitch != sn.pitch:
                continue
            if pn.onset < last_leader_perf_onset - 0.001:
                continue
            cost = abs(pn.onset - target)
            if cost < best_cost and cost <= leader_max_cost:
                best_cost = cost
                best_pi = pi

        if best_pi is None:
            continue

        mapping[leader_si] = best_pi
        used_perf.add(best_pi)
        leader_onset = perf[best_pi].onset
        last_leader_perf_onset = leader_onset

        rest = idxs[1:]
        if not rest:
            continue

        cand_perf: list[int] = []
        for pi, pn in enumerate(perf):
            if pi in used_perf:
                continue
            if leader_onset - 0.05 <= pn.onset <= leader_onset + intra_window:
                cand_perf.append(pi)

        if not cand_perf:
            continue

        n_s, n_p = len(rest), len(cand_perf)
        big = 1e6
        cost = np.full((n_s, n_p), big, dtype=np.float64)
        for ri, si in enumerate(rest):
            for cj, pi in enumerate(cand_perf):
                if score[si].pitch == perf[pi].pitch:
                    cost[ri, cj] = abs(perf[pi].onset - warp(score[si].onset))

        row_ind, col_ind = linear_sum_assignment(cost)
        for ri, cj in zip(row_ind, col_ind):
            if cost[ri, cj] >= big / 2:
                continue
            si = rest[ri]
            pi = cand_perf[cj]
            mapping[si] = pi
            used_perf.add(pi)

    return mapping


def match_windowed_hungarian(
    score: list[NoteEvent],
    perf: list[NoteEvent],
    warp: callable,
    window: int = 80,
    perf_pad: int = 40,
    max_cost: float = 1.0,
) -> dict[int, int]:
    """Hungarian assignment on sliding score windows against a perf time slice."""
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
            if pi not in used_perf and t0 <= pn.onset <= t1
        ]
        if not perf_cand:
            i += window
            continue

        n_s, n_p = len(score_win), len(perf_cand)
        big = 1e6
        cost = np.full((n_s, n_p), big, dtype=np.float64)
        for ri, si in enumerate(score_win):
            for cj, pi in enumerate(perf_cand):
                if score[si].pitch != perf[pi].pitch:
                    continue
                tc = abs(perf[pi].onset - warp(score[si].onset))
                if tc <= max_cost:
                    cost[ri, cj] = tc

        row_ind, col_ind = linear_sum_assignment(cost)
        for ri, cj in zip(row_ind, col_ind):
            if cost[ri, cj] >= big / 2:
                continue
            si = score_win[ri]
            pi = perf_cand[cj]
            if pi in used_perf:
                continue
            mapping[si] = pi
            used_perf.add(pi)

        i += window - 10

    return mapping


def match_greedy_no_monotonic(
    score: list[NoteEvent],
    perf: list[NoteEvent],
    warp: callable,
    max_onset_cost: float = 0.75,
) -> dict[int, int]:
    """Greedy beat-aware without monotonic perf constraint."""
    mapping: dict[int, int] = {}
    used_perf: set[int] = set()

    for si in score_note_order(score):
        sn = score[si]
        target_t = warp(sn.onset)
        best_pi: int | None = None
        best_cost = float("inf")

        for pi, pn in enumerate(perf):
            if pi in used_perf or pn.pitch != sn.pitch:
                continue
            cost = abs(pn.onset - target_t)
            if cost < best_cost and cost <= max_onset_cost:
                best_cost = cost
                best_pi = pi

        if best_pi is not None:
            mapping[si] = best_pi
            used_perf.add(best_pi)

    return mapping


# --- Runner ------------------------------------------------------------------


def run_all(score: list[NoteEvent], perf: list[NoteEvent], warp: callable) -> list[MatchMetrics]:
    strategies: list[tuple[str, dict[int, int]]] = []

    runners = [
        ("greedy_beat_aware", lambda: match_greedy_beat_aware(score, perf, warp, 0.75)),
        ("greedy_beat_aware_t1.0", lambda: match_greedy_beat_aware(score, perf, warp, 1.0)),
        ("greedy_no_monotonic", lambda: match_greedy_no_monotonic(score, perf, warp, 0.75)),
        ("needleman_pitch", lambda: match_needleman_wunsch(score, perf, 0.6)),
        ("dtw_pitch_time", lambda: match_dtw_pitch_time(score, perf, warp)),
        ("dtw_pitch_time_tight", lambda: match_dtw_pitch_time(score, perf, warp, 2.5, 0.5, 0.85)),
        ("chord_first", lambda: match_chord_first(score, perf, warp)),
        ("chord_hungarian", lambda: match_chord_hungarian(score, perf, warp)),
        ("windowed_hungarian", lambda: match_windowed_hungarian(score, perf, warp)),
    ]

    metrics: list[MatchMetrics] = []
    for name, fn in runners:
        mapping = fn()
        strategies.append((name, mapping))
        metrics.append(evaluate(name, mapping, score, perf, warp))

    metrics.sort(key=lambda m: m.composite, reverse=True)
    return metrics


def benchmark_piece(piece_dir: Path) -> tuple[str, int, int, list[MatchMetrics]]:
    score = load_notes(str(piece_dir / "midi_score.mid"))
    perf_mids = sorted(piece_dir.glob("*M.mid"))
    if not perf_mids:
        perf_mids = sorted(
            p for p in piece_dir.glob("*.mid") if p.name != "midi_score.mid"
        )
    if not perf_mids:
        raise FileNotFoundError(f"No performance MIDI in {piece_dir}")

    perf = load_notes(str(perf_mids[0]))
    warp = build_time_warp(
        load_beat_times(piece_dir / "midi_score_annotations.txt"),
        load_beat_times(piece_dir / f"{perf_mids[0].stem}_annotations.txt"),
    )
    label = str(piece_dir).replace("\\", "/")
    return label, len(score), len(perf), run_all(score, perf, warp)


DEFAULT_SUITE = [
    "asap-dataset-master/Bach/Fugue/bwv_846",
    "asap-dataset-master/Bach/Fugue/bwv_848",
    "asap-dataset-master/Bach/Prelude/bwv_846",
    "asap-dataset-master/Chopin/Ballades/1",
    "asap-dataset-master/Beethoven/Piano_Sonatas/8-2",
    "asap-dataset-master/Mozart/Fantasie_475",
    "asap-dataset-master/Schubert/Impromptu_op.90_D.899/1",
    "asap-dataset-master/Haydn/Keyboard_Sonatas/48-2",
    "asap-dataset-master/Liszt/Ballade_2",
    "asap-dataset-master/Schumann/Kreisleriana/1",
]


def print_piece_table(
    piece_label: str, n_score: int, n_perf: int, metrics: list[MatchMetrics]
) -> None:
    print(f"\n{'=' * 80}")
    print(f"Piece: {piece_label}")
    print(f"Score notes: {n_score} | Perf notes: {n_perf}")
    header = (
        f"{'Method':<26} {'Score%':>7} {'Perf%':>7} {'Med ms':>8} "
        f"{'P95 ms':>8} {'>300ms':>7} {'>500ms':>7} {'Score':>7}"
    )
    print(header)
    print("-" * len(header))
    for m in metrics:
        print(
            f"{m.name:<26} "
            f"{100*m.score_matched/m.score_total:6.1f}% "
            f"{100*m.perf_matched/m.perf_total:6.1f}% "
            f"{m.median_err_ms:8.1f} "
            f"{m.p95_err_ms:8.1f} "
            f"{100*m.frac_err_gt_300ms:6.1f}% "
            f"{100*m.frac_err_gt_500ms:6.1f}% "
            f"{m.composite:7.1f}"
        )
    best = metrics[0]
    print(
        f"Best: {best.name} — {best.score_matched}/{best.score_total} matched, "
        f"median {best.median_err_ms:.1f} ms"
    )


def print_suite_summary(results: list[tuple[str, int, int, list[MatchMetrics]]]) -> None:
    method_names = [m.name for m in results[0][3]]
    wins: dict[str, int] = {n: 0 for n in method_names}
    avg_score_pct: dict[str, float] = {n: 0.0 for n in method_names}
    avg_med_ms: dict[str, float] = {n: 0.0 for n in method_names}
    avg_composite: dict[str, float] = {n: 0.0 for n in method_names}

    for _, n_score, _, metrics in results:
        for rank, m in enumerate(metrics):
            if rank == 0:
                wins[m.name] += 1
            avg_score_pct[m.name] += 100 * m.score_matched / m.score_total
            avg_med_ms[m.name] += m.median_err_ms
            avg_composite[m.name] += m.composite

    n = len(results)
    print(f"\n{'=' * 80}")
    print(f"SUITE SUMMARY ({n} pieces)")
    print(
        f"{'Method':<26} {'Wins':>5} {'Avg Score%':>11} "
        f"{'Avg Med ms':>11} {'Avg Composite':>14}"
    )
    print("-" * 72)
    ranked = sorted(method_names, key=lambda k: avg_composite[k] / n, reverse=True)
    for name in ranked:
        print(
            f"{name:<26} {wins[name]:5d} "
            f"{avg_score_pct[name]/n:10.1f}% "
            f"{avg_med_ms[name]/n:11.1f} "
            f"{avg_composite[name]/n:14.1f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark note alignment strategies")
    parser.add_argument(
        "--piece-dir",
        type=Path,
        default=None,
        help="Single ASAP piece folder",
    )
    parser.add_argument(
        "--suite",
        action="store_true",
        help="Run default multi-piece benchmark suite",
    )
    parser.add_argument(
        "--asap-root",
        type=Path,
        default=Path("asap-dataset-master"),
        help="Root of ASAP dataset (for --suite)",
    )
    args = parser.parse_args()

    if args.suite:
        results: list[tuple[str, int, int, list[MatchMetrics]]] = []
        for rel in DEFAULT_SUITE:
            piece_dir = Path(rel)
            if not (piece_dir / "midi_score.mid").exists():
                print(f"SKIP (missing): {rel}")
                continue
            results.append(benchmark_piece(piece_dir))
        for piece_label, n_score, n_perf, metrics in results:
            print_piece_table(piece_label, n_score, n_perf, metrics)
        print_suite_summary(results)
        return

    piece_dir = args.piece_dir or Path("asap-dataset-master/Bach/Fugue/bwv_846")
    piece_label, n_score, n_perf, metrics = benchmark_piece(piece_dir)
    print_piece_table(piece_label, n_score, n_perf, metrics)


if __name__ == "__main__":
    main()
