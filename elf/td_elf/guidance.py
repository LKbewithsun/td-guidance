"""Classifier guidance for ELF's flow-matching sampler.

ELF path (src/utils/sampling_utils.py): z_t = t x0 + (1 - t) s eps, s =
config.denoiser_noise_scale; t = 0 is noise, t = 1 is data (same direction
as the paper's reverse sampling time). The network predicts x0_hat and the
velocity is v = (x0_hat - z) / (1 - t).

Tweedie for this path: grad_z log p_t(z) = (t x0_hat - z) / sigma_t^2 with
sigma_t = (1 - t) s. Adding w * grad_z log f_t(z) to the score is therefore
exactly the denoiser shift

    x0_guided = x0_hat + w * sigma_t^2 / t * grad_z log f_t(z),

after which v is recomputed from x0_guided. With w = 0 nothing changes.
Guidance is skipped for t < t_min, where sigma_t^2 / t blows up and z is
almost pure noise, and for t > t_max (t_max = 1 guides every later step).
"""
from dataclasses import dataclass
import math
from typing import Callable, Optional

import torch

GradLogF = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass
class GuidanceSpec:
    grad_log_f: GradLogF          # (z, t_batch) -> grad_z log f_t(z), same shape as z
    scale: float = 1.0
    t_min: float = 0.05
    t_max: float = 1.0
    guide_self_cond: bool = True  # feed the guided x0 back as self-conditioning


def guided_x0(x0_hat, z, t_batch, spec: GuidanceSpec, noise_scale: float):
    if spec.scale == 0.0:
        return x0_hat
    t = t_batch.reshape(-1, 1, 1).float()
    active = ((t >= spec.t_min) & (t <= spec.t_max)).float()
    sigma2 = ((1.0 - t) * noise_scale) ** 2
    with torch.enable_grad(), torch.autocast("cuda", enabled=False):
        g = spec.grad_log_f(z.detach().float(), t_batch.float())
    shift = spec.scale * active * sigma2 / t.clamp(min=spec.t_min) * g
    return (x0_hat.float() + shift).to(x0_hat.dtype)


def install(sampling_utils, spec: Optional[GuidanceSpec], noise_scale: float):
    """Monkeypatch ELF's _forward_sample so every ODE/SDE step is guided.

    Returns a restore() callable. With spec=None the original is kept.
    """
    original = sampling_utils._forward_sample
    if spec is None:
        return lambda: None

    def _forward_sample(model, z, t_batch, x_pred_prev, config, **kw):
        if spec.scale == 0.0:
            return original(model, z, t_batch, x_pred_prev, config, **kw)
        if not math.isclose(float(config.denoiser_noise_scale), noise_scale, rel_tol=1e-7):
            raise ValueError("guidance checkpoint and ELF sampler use different noise scales")
        v, x = original(model, z, t_batch, x_pred_prev, config, **kw)
        xg = guided_x0(x, z, t_batch, spec, noise_scale)
        denom = torch.clamp(1.0 - t_batch.reshape(-1, 1, 1), min=config.t_eps)
        vg = (xg - z) / denom
        return vg, (xg if spec.guide_self_cond else x)

    sampling_utils._forward_sample = _forward_sample
    return lambda: setattr(sampling_utils, "_forward_sample", original)
