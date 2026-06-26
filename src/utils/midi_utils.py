"""MIDI parsing helpers using mido."""

from __future__ import annotations

from dataclasses import dataclass

import mido
import numpy as np


@dataclass
class NoteEvent:
    pitch: int
    onset: float
    offset: float
    velocity: int


def _iter_track_events(
    mid: mido.MidiFile,
    types: tuple[str, ...] | None = None,
) -> list[tuple[float, mido.Message]]:
    """Merge tracks into absolute-second timestamps, honoring per-track tempo maps."""
    tpb = mid.ticks_per_beat
    events: list[tuple[float, mido.Message]] = []
    for track in mid.tracks:
        tempo = 500000
        tick = 0
        abs_t = 0.0
        for msg in track:
            tick += msg.time
            if msg.type == "set_tempo":
                tempo = msg.tempo
            abs_t = mido.tick2second(tick, tpb, tempo)
            if types is None or msg.type in types:
                events.append((abs_t, msg))
    events.sort(key=lambda x: x[0])
    return events


def load_notes(midi_path: str) -> list[NoteEvent]:
    """Extract note events with onsets/offsets in seconds (all tracks merged)."""
    mid = mido.MidiFile(midi_path)
    events = _iter_track_events(mid, ("note_on", "note_off"))

    active: dict[tuple[int, int], tuple[float, int]] = {}
    notes: list[NoteEvent] = []
    for abs_t, msg in events:
        if msg.type == "note_on" and msg.velocity > 0:
            active[(msg.channel, msg.note)] = (abs_t, msg.velocity)
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            key = (msg.channel, msg.note)
            if key in active:
                onset, velocity = active.pop(key)
                notes.append(NoteEvent(msg.note, onset, abs_t, velocity))

    notes.sort(key=lambda n: (n.onset, n.pitch))
    return notes


def load_pedal_curve(midi_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (times, values) for sustain pedal CC64, values in [0, 1]."""
    mid = mido.MidiFile(midi_path)
    events: list[tuple[float, float]] = [(0.0, 0.0)]

    for abs_t, msg in _iter_track_events(mid, ("control_change",)):
        if msg.control == 64:
            events.append((abs_t, msg.value / 127.0))

    events.sort(key=lambda x: x[0])
    times, values = zip(*events)
    return np.array(times, dtype=np.float32), np.array(values, dtype=np.float32)


def sample_pedal(times: np.ndarray, values: np.ndarray, query: float) -> float:
    """Piecewise-constant pedal value at `query` time."""
    if len(times) == 0:
        return 0.0
    idx = int(np.searchsorted(times, query, side="right") - 1)
    idx = max(0, min(idx, len(values) - 1))
    return float(values[idx])


def write_humanized_midi(
    score_notes: list[NoteEvent],
    out_path: str,
    perf_onsets: np.ndarray,
    velocities: np.ndarray,
    pedal_on: np.ndarray | None = None,
    ticks_per_beat: int = 480,
    tempo: int = 500000,
) -> None:
    """Write MIDI from score pitches with predicted performance onsets/velocities."""
    new_mid = mido.MidiFile(ticks_per_beat=ticks_per_beat)
    track = mido.MidiTrack()
    new_mid.tracks.append(track)

    events: list[tuple[float, mido.Message]] = []
    for i, note in enumerate(score_notes):
        onset = float(perf_onsets[i])
        duration = max(note.offset - note.onset, 0.05)
        offset = onset + duration
        vel = int(np.clip(round(float(velocities[i]) * 127), 1, 127))
        events.append((onset, mido.Message("note_on", note=note.pitch, velocity=vel)))
        events.append((offset, mido.Message("note_off", note=note.pitch, velocity=0)))
        if pedal_on is not None and float(pedal_on[i]) > 0.5:
            events.append((onset, mido.Message("control_change", control=64, value=127)))
            events.append((offset, mido.Message("control_change", control=64, value=0)))

    events.sort(key=lambda x: (x[0], x[1].type != "note_on"))

    last_t = 0.0
    for abs_t, msg in events:
        delta = mido.second2tick(max(0.0, abs_t - last_t), ticks_per_beat, tempo)
        msg.time = int(delta)
        track.append(msg)
        last_t = abs_t

    new_mid.save(out_path)
