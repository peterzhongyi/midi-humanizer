"""Diffusion Transformer for expressive performance deviation denoising."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def sinusoidal_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000) * torch.arange(half, device=timesteps.device) / half
    )
    args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


class DiTBlock(nn.Module):
    def __init__(self, hidden: int, heads: int, cond_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden)
        self.self_attn = nn.MultiheadAttention(
            hidden, heads, batch_first=True, dropout=0.0
        )
        self.norm2 = nn.LayerNorm(hidden)
        self.cross_attn = nn.MultiheadAttention(
            hidden, heads, batch_first=True, dropout=0.0
        )
        self.norm3 = nn.LayerNorm(hidden)
        self.ff = nn.Sequential(
            nn.Linear(hidden, hidden * 4),
            nn.GELU(),
            nn.Linear(hidden * 4, hidden),
        )
        self.cond_proj = nn.Linear(cond_dim, hidden)

    def forward(
        self, x: torch.Tensor, cond: torch.Tensor
    ) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.self_attn(h, h, h, need_weights=False)[0]
        c = self.cond_proj(cond)
        h = self.norm2(x)
        x = x + self.cross_attn(h, c, c, need_weights=False)[0]
        x = x + self.ff(self.norm3(x))
        return x


class ExpressionDiT(nn.Module):
    """
    Denoises expression target Y conditioned on deadpan score features X.

    Inputs:
        noisy_y: [B, N, target_dim]  — noisy expression matrix
        cond:    [B, N, cond_dim]    — score + chord structure
        t:       [B]                 — diffusion timestep
    Output:
        predicted noise with same shape as noisy_y
    """

    def __init__(
        self,
        target_dim: int = 1,
        cond_dim: int = 7,
        hidden: int = 128,
        layers: int = 4,
        heads: int = 4,
        time_dim: int = 64,
    ) -> None:
        super().__init__()
        self.time_dim = time_dim
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.y_proj = nn.Linear(target_dim, hidden)
        self.pos_emb = nn.Parameter(torch.randn(1, 2048, hidden) * 0.02)
        self.blocks = nn.ModuleList(
            [DiTBlock(hidden, heads, cond_dim) for _ in range(layers)]
        )
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, target_dim)

    def forward(
        self, noisy_y: torch.Tensor, cond: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        b, n, _ = noisy_y.shape
        t_emb = sinusoidal_embedding(t, self.time_dim)
        t_emb = self.time_mlp(t_emb).unsqueeze(1)

        x = self.y_proj(noisy_y) + t_emb + self.pos_emb[:, :n, :]
        for block in self.blocks:
            x = block(x, cond)
        return self.out_proj(self.out_norm(x))
