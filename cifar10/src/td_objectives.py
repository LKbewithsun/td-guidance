"""Markov skip pairs, boundary states and the Direct/TD loss terms used for CIFAR-10 training."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F


@dataclass
class MarkovPair:
    x_current: torch.Tensor
    x_previous: torch.Tensor
    physical_current: torch.Tensor
    physical_previous: torch.Tensor
    model_current: torch.Tensor
    model_previous: torch.Tensor


@dataclass
class BoundaryResult:
    loss: torch.Tensor
    per_sample: torch.Tensor
    probs: torch.Tensor
    targets: torch.Tensor


def physical_to_model_timesteps(physical_timesteps: torch.Tensor) -> torch.Tensor:
    if physical_timesteps.dtype != torch.long:
        raise TypeError("physical timesteps must be torch.long")
    if torch.any(physical_timesteps < 1):
        raise ValueError("noisy physical timesteps must be >= 1")
    return physical_timesteps - 1


def physical_alpha_bar(scheduler, physical_timesteps: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    model_timesteps = physical_to_model_timesteps(physical_timesteps)
    alphas = scheduler.alphas_cumprod.to(device=like.device, dtype=like.dtype)
    if torch.any(model_timesteps >= alphas.numel()):
        raise ValueError("physical timestep exceeds the diffusion schedule")
    return alphas[model_timesteps].reshape(
        physical_timesteps.shape[0], *([1] * (like.ndim - 1))
    )


def sample_markov_skip_pair(
    scheduler,
    clean_images: torch.Tensor,
    physical_current: torch.Tensor,
    gap: int,
    previous_noise: Optional[torch.Tensor] = None,
    increment_noise: Optional[torch.Tensor] = None,
    eps: float = 1e-12,
) -> MarkovPair:
    """Sample an exact forward-Markov pair with the current state noisier."""
    if gap < 1:
        raise ValueError("gap must be >= 1")
    if physical_current.shape != (clean_images.shape[0],):
        raise ValueError("physical_current must have shape [batch]")
    if torch.any(physical_current <= gap):
        raise ValueError("internal TD pairs require physical_current > gap")

    physical_previous = physical_current - gap
    model_current = physical_to_model_timesteps(physical_current)
    model_previous = physical_to_model_timesteps(physical_previous)
    alpha_current = physical_alpha_bar(scheduler, physical_current, clean_images)
    alpha_previous = physical_alpha_bar(scheduler, physical_previous, clean_images)

    if previous_noise is None:
        previous_noise = torch.randn_like(clean_images)
    if increment_noise is None:
        increment_noise = torch.randn_like(clean_images)
    if previous_noise.shape != clean_images.shape or increment_noise.shape != clean_images.shape:
        raise ValueError("pair noises must match clean_images")

    x_previous = (
        alpha_previous.sqrt() * clean_images
        + (1.0 - alpha_previous).clamp_min(0.0).sqrt() * previous_noise
    )
    transition_alpha = (alpha_current / alpha_previous.clamp_min(eps)).clamp(
        min=0.0, max=1.0
    )
    x_current = (
        transition_alpha.sqrt() * x_previous
        + (1.0 - transition_alpha).clamp_min(0.0).sqrt() * increment_noise
    )
    return MarkovPair(
        x_current=x_current,
        x_previous=x_previous,
        physical_current=physical_current,
        physical_previous=physical_previous,
        model_current=model_current,
        model_previous=model_previous,
    )


def sample_boundary_state(
    scheduler,
    clean_images: torch.Tensor,
    physical_timesteps: torch.Tensor,
    noise: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a noisy root state; exact clean data is never sent to the model."""
    if physical_timesteps.shape != (clean_images.shape[0],):
        raise ValueError("physical_timesteps must have shape [batch]")
    if noise is None:
        noise = torch.randn_like(clean_images)
    if noise.shape != clean_images.shape:
        raise ValueError("boundary noise must match clean_images")
    alpha = physical_alpha_bar(scheduler, physical_timesteps, clean_images)
    noisy = alpha.sqrt() * clean_images + (1.0 - alpha).clamp_min(0.0).sqrt() * noise
    return noisy, physical_to_model_timesteps(physical_timesteps)


def direct_one_hot_boundary_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> BoundaryResult:
    if logits.ndim != 2 or labels.shape != (logits.shape[0],):
        raise ValueError("expected logits [batch, classes] and labels [batch]")
    probs = torch.softmax(logits.float(), dim=-1)
    targets = F.one_hot(labels, num_classes=logits.shape[-1]).to(dtype=probs.dtype)
    per_sample = 0.5 * (probs - targets).square().sum(dim=-1)
    return BoundaryResult(
        loss=per_sample.mean(),
        per_sample=per_sample,
        probs=probs,
        targets=targets,
    )


@dataclass(frozen=True)
class KLLoss:
    loss: torch.Tensor
    per_sample: torch.Tensor


def semi_gradient_forward_kl(
    current_logits: torch.Tensor, cleaner_logits: torch.Tensor
) -> KLLoss:
    """KL(stopgrad p(cleaner) || p(current))."""
    if current_logits.shape != cleaner_logits.shape:
        raise ValueError("current and cleaner logits must have equal shapes")
    current_log = F.log_softmax(current_logits.float(), dim=-1)
    cleaner_log = F.log_softmax(cleaner_logits.detach().float(), dim=-1)
    cleaner_probability = cleaner_log.exp().detach()
    per_sample = (cleaner_probability * (cleaner_log - current_log)).sum(-1)
    loss = per_sample.mean()
    if not torch.isfinite(loss):
        raise RuntimeError("semi-gradient KL is nonfinite")
    return KLLoss(loss=loss, per_sample=per_sample)


@torch.no_grad()
def update_ema_(target: torch.nn.Module, online: torch.nn.Module, decay: float) -> None:
    if not math.isfinite(float(decay)) or not 0.0 <= float(decay) < 1.0:
        raise ValueError("EMA decay must be finite and in [0,1)")
    for target_value, online_value in zip(target.parameters(), online.parameters()):
        target_value.mul_(decay).add_(online_value, alpha=1.0 - decay)
    for target_value, online_value in zip(target.buffers(), online.buffers()):
        if torch.is_floating_point(target_value):
            target_value.mul_(decay).add_(online_value, alpha=1.0 - decay)
        else:
            target_value.copy_(online_value)
