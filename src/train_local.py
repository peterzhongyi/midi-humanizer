#!/usr/bin/env python3
"""Local MVP training: overfit ExpressionDiT on a single ASAP piece."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

import numpy as np

from src.data.pipeline import (
    COND_DIM,
    TARGET_DIM,
    PieceSample,
    denormalize_targets,
    extract_piece_sample,
    load_sample,
    normalize_targets,
    save_sample,
)
from src.models.diffusion import GaussianDiffusion
from src.models.dit_modules import ExpressionDiT
from src.utils.midi_utils import write_humanized_midi


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """MSE over matched notes only."""
    mask_f = mask.float().unsqueeze(-1)
    err = F.mse_loss(pred, target, reduction="none") * mask_f
    denom = mask_f.sum() * pred.shape[-1]
    if denom < 1:
        return err.mean()
    return err.sum() / denom


def random_window(
    cond: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    window_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Crop a contiguous note window for memory-bounded training."""
    n = cond.shape[0]
    if n <= window_len:
        return cond, target, mask
    start = random.randint(0, n - window_len)
    end = start + window_len
    return cond[start:end], target[start:end], mask[start:end]


def preload_manifest(entries: list[dict]) -> list[PieceSample]:
    return [load_sample(Path(entry["path"])) for entry in entries]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ExpressionDiT locally (MVP)")
    parser.add_argument(
        "--piece-dir",
        type=Path,
        default=Path("asap-dataset-master/Bach/Fugue/bwv_846"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="JSON manifest from scripts/build_dataset.py (multi-performance training)",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path("data_root/micro_prototype/bwv_846_fugue.pt"),
    )
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--timesteps", type=int, default=100)
    parser.add_argument(
        "--window-len",
        type=int,
        default=512,
        help="Random note window per step (keeps VRAM low on laptop GPUs)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/mvp"),
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    manifest_entries: list[dict] | None = None
    manifest_samples: list[PieceSample] | None = None
    if args.manifest:
        manifest_entries = json.loads(args.manifest.read_text(encoding="utf-8"))
        if not manifest_entries:
            raise SystemExit(f"Empty manifest: {args.manifest}")
        print(f"Training from manifest: {len(manifest_entries)} performances")
        manifest_samples = preload_manifest(manifest_entries)
        sample = manifest_samples[0]
        raw_sample = None
    else:
        raw_sample = extract_piece_sample(args.piece_dir)
        sample = normalize_targets(raw_sample)
        save_sample(sample, args.cache)
        print(
            f"Score notes: {sample.num_notes} | Matched: {sample.num_matched} "
            f"({100 * sample.num_matched / sample.num_notes:.1f}%)"
        )

    cond = sample.condition.unsqueeze(0).to(device)
    target = sample.target.unsqueeze(0).to(device)
    mask = sample.match_mask.unsqueeze(0).to(device)

    model = ExpressionDiT(
        target_dim=TARGET_DIM,
        cond_dim=COND_DIM,
        hidden=args.hidden,
        layers=args.layers,
    ).to(device)
    diffusion = GaussianDiffusion(timesteps=args.timesteps)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    model.train()
    losses: list[float] = []
    pbar = tqdm(range(args.steps), desc="Training")
    for step in pbar:
        if manifest_samples:
            piece = random.choice(manifest_samples)
            cond = piece.condition
            target = piece.target
            mask = piece.match_mask
        else:
            cond = sample.condition
            target = sample.target
            mask = sample.match_mask

        cond, target, mask = random_window(cond, target, mask, args.window_len)
        cond = cond.unsqueeze(0).to(device)
        target = target.unsqueeze(0).to(device)
        mask = mask.unsqueeze(0).to(device)

        t = torch.randint(0, args.timesteps, (1,), device=device)
        noisy, noise = diffusion.q_sample(target, t)
        pred = model(noisy, cond, t)
        loss = masked_mse(pred, noise, mask)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if step % 50 == 0:
            pbar.set_postfix(loss=f"{loss.item():.5f}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out_dir / "dit_mvp.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "config": {
                "hidden": args.hidden,
                "layers": args.layers,
                "timesteps": args.timesteps,
                "cond_dim": COND_DIM,
                "target_dim": TARGET_DIM,
            },
        },
        ckpt_path,
    )
    print(f"Checkpoint saved -> {ckpt_path}")
    print(f"Final loss: {losses[-1]:.5f} | Initial loss: {losses[0]:.5f}")

    model.eval()
    eval_cond = sample.condition.unsqueeze(0).to(device)
    eval_target = sample.target.unsqueeze(0).to(device)
    eval_mask = sample.match_mask.unsqueeze(0).to(device)
    with torch.no_grad():
        pred_y = diffusion.sample(model, eval_cond, eval_target.shape, device).squeeze(0).cpu()

    if raw_sample is not None:
        pred_vel = denormalize_targets(pred_y)[:, 0].numpy()
        score_onsets = np.array([n.onset for n in raw_sample.score_notes])

        out_midi = args.out_dir / "humanized_bwv_846.mid"
        write_humanized_midi(
            raw_sample.score_notes,
            str(out_midi),
            score_onsets,
            pred_vel,
        )
        print(f"Humanized MIDI ({len(raw_sample.score_notes)} notes) -> {out_midi}")

    gt = eval_target.squeeze(0).cpu()
    m = eval_mask.squeeze(0).cpu()
    mae = ((pred_y - gt).abs() * m.unsqueeze(-1).float()).sum(0) / m.sum().clamp(min=1)
    print(f"Post-train MAE on matched (norm vel): {mae[0]:.4f}")


if __name__ == "__main__":
    main()
