#!/usr/bin/env python3
"""Quick eval with tempo-aware MIDI loading (diagnostic)."""

from __future__ import annotations

import csv
from pathlib import Path

import mido
import numpy as np

from src.data.pipeline import align_score_to_performance, build_time_warp, load_beat_times
from src.utils.midi_utils import NoteEvent, load_notes


def load_notes_tempo_aware(midi_path: str) -> list[NoteEvent]:
    mid = mido.MidiFile(midi_path)
    notes: list[NoteEvent] = []
    for track in mid.tracks:
        tempo = 500000
        tick = 0.0
        abs_t = 0.0
        active: dict[int, tuple[float, int]] = {}
        for msg in track:
            tick += msg.time
            if msg.type == "set_tempo":
                tempo = msg.tempo
            abs_t = mido.tick2second(tick, mid.ticks_per_beat, tempo)
            if msg.type == "note_on" and msg.velocity > 0:
                active[msg.note] = (abs_t, msg.velocity)
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                if msg.note in active:
                    onset, vel = active.pop(msg.note)
                    notes.append(NoteEvent(msg.note, onset, abs_t, vel))
    notes.sort(key=lambda n: (n.onset, n.pitch))
    return notes


def main() -> None:
    root = Path("asap-dataset-master")
    rows = list(csv.DictReader((root / "metadata.csv").open(encoding="utf-8")))

    fixed_cov: list[float] = []
    tempo_cov: list[float] = []

    for row in rows:
        score_path = str(root / row["midi_score"])
        perf_path = str(root / row["midi_performance"])
        warp = build_time_warp(
            load_beat_times(root / row["midi_score_annotations"]),
            load_beat_times(root / row["performance_annotations"]),
        )
        for loader, bucket in ((load_notes, fixed_cov), (load_notes_tempo_aware, tempo_cov)):
            score = loader(score_path)
            perf = loader(perf_path)
            mapping = align_score_to_performance(score, perf, warp)
            bucket.append(len(mapping) / len(score))

    fixed = np.array(fixed_cov)
    tempo = np.array(tempo_cov)
    print("=== SCORE COVERAGE: fixed tempo vs tempo-aware load_notes ===")
    for t in [0.5, 0.7, 0.9, 0.95]:
        print(
            f"  >= {int(t*100)}%: fixed {100*(fixed>=t).mean():5.1f}%  "
            f"tempo-aware {100*(tempo>=t).mean():5.1f}%"
        )
    print(f"  mean: fixed {100*fixed.mean():.1f}%  tempo-aware {100*tempo.mean():.1f}%")
    print(f"  improved by tempo fix: {(tempo - fixed > 0.2).sum()} performances (+20pp)")


if __name__ == "__main__":
    main()
