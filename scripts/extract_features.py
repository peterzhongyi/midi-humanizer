#!/usr/bin/env python3
"""Extract and cache training tensors from an ASAP piece folder."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data.pipeline import extract_piece_sample, normalize_targets, save_sample


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract X/Y tensors from ASAP piece")
    parser.add_argument(
        "--piece-dir",
        type=Path,
        default=Path("asap-dataset-master/Bach/Fugue/bwv_846"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data_root/micro_prototype/bwv_846_fugue.pt"),
    )
    args = parser.parse_args()

    sample = normalize_targets(extract_piece_sample(args.piece_dir))
    save_sample(sample, args.out)
    print(f"Saved {sample.num_notes} score notes ({sample.num_matched} matched) -> {args.out}")
    print(f"  condition: {tuple(sample.condition.shape)}  target: {tuple(sample.target.shape)}")
    t = sample.target
    m = sample.match_mask
    print(f"  velocity (norm): mean={t[m, 0].mean():.3f}  std={t[m, 0].std():.3f}")
    chords = sum(1 for c in sample.chord_meta if c.is_leader and c.chord_size > 1)
    print(f"  multi-note chords (leaders): {chords}")


if __name__ == "__main__":
    main()
