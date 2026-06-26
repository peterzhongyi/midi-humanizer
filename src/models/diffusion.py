"""Simple DDPM scheduler for continuous expression diffusion."""

from __future__ import annotations

import torch


class GaussianDiffusion:
    def __init__(self, timesteps: int = 100, beta_start: float = 1e-4, beta_end: float = 0.02):
        self.timesteps = timesteps
        betas = torch.linspace(beta_start, beta_end, timesteps)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)

        self.betas = betas
        self.alphas = alphas
        self.alpha_bar = alpha_bar
        self.sqrt_alpha_bar = torch.sqrt(alpha_bar)
        self.sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - alpha_bar)

    def _gather(self, coeffs: torch.Tensor, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        b = t.shape[0]
        out = coeffs.to(t.device)[t]
        return out.view(b, *([1] * (x.dim() - 1)))

    def q_sample(
        self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_ab = self._gather(self.sqrt_alpha_bar, t, x0)
        sqrt_omb = self._gather(self.sqrt_one_minus_alpha_bar, t, x0)
        return sqrt_ab * x0 + sqrt_omb * noise, noise

    @torch.no_grad()
    def sample(
        self,
        model: torch.nn.Module,
        cond: torch.Tensor,
        shape: tuple[int, ...],
        device: torch.device,
    ) -> torch.Tensor:
        """Reverse diffusion: generate Y from noise."""
        b = cond.shape[0]
        x = torch.randn(shape, device=device)
        for step in reversed(range(self.timesteps)):
            t = torch.full((b,), step, device=device, dtype=torch.long)
            pred_noise = model(x, cond, t)
            alpha = self.alphas[step].to(device)
            alpha_bar = self.alpha_bar[step].to(device)
            beta = self.betas[step].to(device)
            if step > 0:
                noise = torch.randn_like(x)
            else:
                noise = torch.zeros_like(x)
            x = (1.0 / torch.sqrt(alpha)) * (
                x - (beta / torch.sqrt(1.0 - alpha_bar)) * pred_noise
            ) + torch.sqrt(beta) * noise
        return x
