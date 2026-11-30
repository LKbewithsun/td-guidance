"""Exact check of td_elf.guidance through ELF's own ODE/SDE steps.

Data x0 ~ N(0, v0) per coordinate, path z = t x0 + (1 - t) s eps.
The mock "network" returns the exact posterior mean E[x0 | z]. Tilting by
q(x0) = exp(a x0) gives target N(a v0, v0), and the exact value gradient is
grad_z log f_t(z) = a t v0 / (t^2 v0 + sigma_t^2), sigma_t = (1 - t) s.

Run: ELF_SRC=/path/to/ELF/src python tests/test_gaussian_guidance.py
"""
import os
import sys
from types import SimpleNamespace

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.environ["ELF_SRC"])
from utils import sampling_utils as su  # noqa: E402
from td_elf.guidance import GuidanceSpec, guided_x0, install  # noqa: E402

S, V0, A = 2.0, 1.0, 1.0
CFG = SimpleNamespace(denoiser_noise_scale=S, t_eps=1e-4, num_self_cond_cfg_tokens=0,
                      self_cond_prob=0.0)


def post_mean(z, t):
    t = t.reshape(-1, 1, 1)
    sig2 = ((1 - t) * S) ** 2
    return t * V0 * z / (t ** 2 * V0 + sig2)


def model(z, t_batch, deterministic=True):
    return post_mean(z, t_batch)


def grad_log_f(z, t):
    t = t.reshape(-1, 1, 1)
    sig2 = ((1 - t) * S) ** 2
    return (A * t * V0 / (t ** 2 * V0 + sig2)).expand_as(z)


def tilted_post_mean(z, t):
    t = t.reshape(-1, 1, 1)
    sig2 = ((1 - t) * S) ** 2
    return (t * V0 * z + A * V0 * sig2) / (t ** 2 * V0 + sig2)


def rollout(method, spec, n_steps=400, n=20000, seed=0):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn((n, 1, 1), generator=g) * S
    zeros = torch.zeros_like(z)
    mask = torch.zeros((n, 1))
    ts = torch.linspace(0.0, 1.0, n_steps + 1)
    restore = install(su, spec, S)
    try:
        x = zeros
        for i in range(n_steps - 1):
            kw = dict(model=model, z=z, t=ts[i].item(), t_next=ts[i + 1].item(), x_pred_prev=x,
                      config=CFG, cfg_scale=1.0, self_cond_cfg_scale=1.0,
                      cond_seq=zeros, cond_seq_mask=mask)
            if method == "sde":
                z, x = su._sde_step(gamma=1.0, generator=g, **kw)
            else:
                z, x = su._ode_step(**kw)
        z, x = su._ode_step(model=model, z=z, t=ts[-2].item(), t_next=1.0, x_pred_prev=x,
                            config=CFG, cfg_scale=1.0, self_cond_cfg_scale=1.0,
                            cond_seq=zeros, cond_seq_mask=mask)
    finally:
        restore()
    return z.mean().item(), z.var().item()


def main():
    # 1. Pointwise identity: guided denoiser equals the tilted posterior mean.
    z = torch.randn(64, 1, 1)
    for tv in [0.1, 0.5, 0.9]:
        t = torch.full((64,), tv)
        xg = guided_x0(post_mean(z, t), z, t, GuidanceSpec(grad_log_f, 1.0, t_min=0.0), S)
        err = (xg - tilted_post_mean(z, t)).abs().max().item()
        print(f"identity t={tv}: max err {err:.2e}")
        assert err < 1e-5

    # 2. Scale 0 leaves the sampler bit-identical.
    base = rollout("sde", None, n_steps=50, n=1000)
    zero = rollout("sde", GuidanceSpec(grad_log_f, 0.0), n_steps=50, n=1000)
    print("scale-0 identical:", base == zero)
    assert base == zero

    # 3. End-to-end terminal law, target N(A*V0, V0) = N(1, 1).
    for method in ["ode", "sde"]:
        for t_min in [1e-3, 0.05]:
            m, v = rollout(method, GuidanceSpec(grad_log_f, 1.0, t_min=t_min))
            print(f"{method} t_min={t_min}: mean {m:.3f} (target {A * V0}), var {v:.3f} (target {V0})")
        m, v = rollout(method, None)
        print(f"{method} unguided: mean {m:.3f} (target 0), var {v:.3f} (target {V0})")


if __name__ == "__main__":
    main()
