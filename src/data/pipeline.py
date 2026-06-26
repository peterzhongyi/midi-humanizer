"""ASAP score/performance pairing, chord grouping, and feature extraction."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from src.utils.midi_utils import NoteEvent, load_notes

# Condition: pitch, onset, duration, score_vel, in_chord_idx, chord_size, is_leader
COND_DIM = 7
# Target: performance velocity (normalized 0–1)
TARGET_DIM = 1


@dataclass
class ChordMeta:
    chord_id: int
    in_chord_index: int
    chord_size: int
    is_leader: bool


@dataclass
class PieceSample:
    """One score-ordered training example (all score notes, aligned where possible)."""

    condition: torch.Tensor  # [N, COND_DIM]
    target: torch.Tensor  # [N, TARGET_DIM]
    match_mask: torch.Tensor  # [N] bool — True when a performance note was matched
    score_notes: list[NoteEvent]  # chronological (onset, pitch)
    chord_meta: list[ChordMeta]  # parallel to score_notes

    @property
    def num_notes(self) -> int:
        return self.condition.shape[0]

    @property
    def num_matched(self) -> int:
        return int(self.match_mask.sum().item())


def load_beat_times(annotation_path: Path) -> np.ndarray:
    """Parse beat/downbeat timestamps from ASAP TSV annotations."""
    times: list[float] = []
    for line in annotation_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        label = parts[2].strip().split(",")[0]
        if label in ("b", "db", "bR"):
            times.append(float(parts[0]))
    return np.array(times, dtype=np.float64)


def build_time_warp(score_beats: np.ndarray, perf_beats: np.ndarray) -> callable:
    """Piecewise-linear map from score clock to performance clock (used for alignment)."""
    if len(score_beats) != len(perf_beats):
        n = min(len(score_beats), len(perf_beats))
        score_beats = score_beats[:n]
        perf_beats = perf_beats[:n]

    def warp(score_t: float) -> float:
        if len(score_beats) == 0:
            return score_t
        if score_t <= score_beats[0]:
            return perf_beats[0]
        if score_t >= score_beats[-1]:
            return perf_beats[-1]
        idx = int(np.searchsorted(score_beats, score_t, side="right") - 1)
        idx = min(idx, len(score_beats) - 2)
        t0, t1 = score_beats[idx], score_beats[idx + 1]
        p0, p1 = perf_beats[idx], perf_beats[idx + 1]
        if t1 <= t0:
            return p0
        alpha = (score_t - t0) / (t1 - t0)
        return p0 + alpha * (p1 - p0)

    return warp


def _onset_key(onset: float) -> float:
    return round(onset, 4)


def build_chord_metadata(score_notes: list[NoteEvent]) -> list[ChordMeta]:
    """
    Group score notes sharing the same onset into chords.
    Leader = lowest pitch; higher pitches get intra-chord indices 1, 2, ...
    """
    groups: dict[float, list[int]] = {}
    for i, note in enumerate(score_notes):
        key = _onset_key(note.onset)
        groups.setdefault(key, []).append(i)

    meta: list[ChordMeta | None] = [None] * len(score_notes)
    chord_id = 0
    for onset in sorted(groups.keys()):
        indices = sorted(groups[onset], key=lambda i: score_notes[i].pitch)
        size = len(indices)
        for rank, idx in enumerate(indices):
            meta[idx] = ChordMeta(
                chord_id=chord_id,
                in_chord_index=rank,
                chord_size=size,
                is_leader=(rank == 0),
            )
        chord_id += 1

    if any(m is None for m in meta):
        raise RuntimeError("Chord metadata missing for some score notes")
    return meta  # type: ignore[return-value]


def score_note_order(score_notes: list[NoteEvent]) -> list[int]:
    """Indices sorted chronologically; ties broken by pitch (low to high)."""
    return sorted(range(len(score_notes)), key=lambda i: (score_notes[i].onset, score_notes[i].pitch))


def align_score_to_performance(
    score_notes: list[NoteEvent],
    perf_notes: list[NoteEvent],
    warp: callable,
    window: int = 80,
    max_cost: float = 1.0,
) -> dict[int, int]:
    """
  Windowed Hungarian matcher (best on BWV 846 benchmark).
  Assigns score notes to perf notes in overlapping windows using
  pitch equality + warped-onset distance.
    """
    order = score_note_order(score_notes)
    mapping: dict[int, int] = {}
    used_perf: set[int] = set()

    i = 0
    while i < len(order):
        score_win = order[i : i + window]
        if not score_win:
            break

        t0 = warp(score_notes[score_win[0]].onset) - 0.25
        t1 = warp(score_notes[score_win[-1]].onset) + 1.0
        perf_cand = [
            pi
            for pi, pn in enumerate(perf_notes)
            if pi not in used_perf and t0 <= pn.onset <= t1
        ]
        if perf_cand:
            n_s, n_p = len(score_win), len(perf_cand)
            big = 1e6
            cost = np.full((n_s, n_p), big, dtype=np.float64)
            for ri, si in enumerate(score_win):
                for cj, pi in enumerate(perf_cand):
                    if score_notes[si].pitch != perf_notes[pi].pitch:
                        continue
                    tc = abs(perf_notes[pi].onset - warp(score_notes[si].onset))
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


def extract_performance_sample(
    score_mid: Path,
    perf_mid: Path,
    score_ann: Path,
    perf_ann: Path,
) -> PieceSample:
    """Build chord-aware X and Y from explicit score/performance paths."""
    score_notes = load_notes(str(score_mid))
    perf_notes = load_notes(str(perf_mid))
    warp = build_time_warp(load_beat_times(score_ann), load_beat_times(perf_ann))
    alignment = align_score_to_performance(score_notes, perf_notes, warp)

    chord_by_idx = build_chord_metadata(score_notes)
    order = score_note_order(score_notes)

    max_onset = max(n.onset for n in score_notes) if score_notes else 1.0
    max_chord_size = max(m.chord_size for m in chord_by_idx) if chord_by_idx else 1

    cond_rows: list[list[float]] = []
    target_rows: list[list[float]] = []
    masks: list[bool] = []
    ordered_score: list[NoteEvent] = []
    ordered_meta: list[ChordMeta] = []

    for si in order:
        sn = score_notes[si]
        cm = chord_by_idx[si]
        ordered_score.append(sn)
        ordered_meta.append(cm)

        cond_rows.append(
            [
                sn.pitch / 127.0,
                sn.onset / max_onset,
                (sn.offset - sn.onset) / max(max_onset, 1e-6),
                sn.velocity / 127.0,
                cm.in_chord_index / max(max_chord_size - 1, 1),
                cm.chord_size / max(max_chord_size, 1),
                1.0 if cm.is_leader else 0.0,
            ]
        )

        if si not in alignment:
            target_rows.append([sn.velocity / 127.0])
            masks.append(False)
            continue

        pn = perf_notes[alignment[si]]
        target_rows.append([pn.velocity / 127.0])
        masks.append(True)

    return PieceSample(
        condition=torch.tensor(cond_rows, dtype=torch.float32),
        target=torch.tensor(target_rows, dtype=torch.float32),
        match_mask=torch.tensor(masks, dtype=torch.bool),
        score_notes=ordered_score,
        chord_meta=ordered_meta,
    )


def extract_piece_sample(piece_dir: Path) -> PieceSample:
    """Build chord-aware X and Y for every score note (first performance in folder)."""
    score_mid = piece_dir / "midi_score.mid"
    perf_mids = sorted(piece_dir.glob("*M.mid"))
    if not perf_mids:
        perf_mids = sorted(p for p in piece_dir.glob("*.mid") if p.name != "midi_score.mid")
    if not perf_mids:
        raise FileNotFoundError(f"No performance MIDI in {piece_dir}")

    perf_mid = perf_mids[0]
    return extract_performance_sample(
        score_mid,
        perf_mid,
        piece_dir / "midi_score_annotations.txt",
        piece_dir / f"{perf_mid.stem}_annotations.txt",
    )


def normalize_targets(sample: PieceSample) -> PieceSample:
    """Velocity targets are already in [0, 1]; return as-is."""
    return sample


def denormalize_targets(target: torch.Tensor) -> torch.Tensor:
    return target.clone()


def reconstruct_perf_onsets(
    score_notes: list[NoteEvent],
    chord_meta: list[ChordMeta],
    log_ioi_ratio: np.ndarray,
    intra_ms: np.ndarray,
) -> np.ndarray:
    """Rebuild performance onsets from chord-aware timing targets."""
    onsets = np.zeros(len(score_notes), dtype=np.float64)
    prev_leader_si: int | None = None
    leader_onset_by_chord: dict[int, float] = {}

    for i, (sn, cm) in enumerate(zip(score_notes, chord_meta)):
        if cm.is_leader:
            ratio = math.exp(float(log_ioi_ratio[i]))
            if prev_leader_si is None:
                onsets[i] = max(0.0, ratio * sn.onset)
            else:
                prev_sn = score_notes[prev_leader_si]
                score_ioi = max(sn.onset - prev_sn.onset, 0.0)
                onsets[i] = onsets[prev_leader_si] + ratio * score_ioi
            prev_leader_si = i
            leader_onset_by_chord[cm.chord_id] = onsets[i]
        else:
            anchor = leader_onset_by_chord.get(cm.chord_id)
            onsets[i] = (
                anchor + float(intra_ms[i]) / 1000.0 if anchor is not None else sn.onset
            )

    return onsets


def save_sample(sample: PieceSample, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "condition": sample.condition,
            "target": sample.target,
            "match_mask": sample.match_mask,
            "num_notes": sample.num_notes,
            "num_matched": sample.num_matched,
            "cond_dim": COND_DIM,
            "target_dim": TARGET_DIM,
        },
        path,
    )


def load_sample(path: Path) -> PieceSample:
    data = torch.load(path, weights_only=True)
    return PieceSample(
        condition=data["condition"],
        target=data["target"],
        match_mask=data["match_mask"],
        score_notes=[],
        chord_meta=[],
    )
