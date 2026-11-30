"""Core primitives for the preregistered finite-Gaussian reward toys.

The module intentionally contains no plotting code.  Oracles use float64 finite sums;
learned models use float32.  Forward time ``s`` runs from clean data (0) to noise (1).
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


MODEL_DTYPE = torch.float32
ORACLE_DTYPE = torch.float64
EPS = 1e-7


def alpha(s: torch.Tensor, beta: float) -> torch.Tensor:
    """VP signal power at forward-noising time ``s``."""
    return torch.exp(-float(beta) * s)


def forward_noise(
    x0: torch.Tensor, s: torch.Tensor, beta: float, gen: torch.Generator
) -> torch.Tensor:
    """Sample ``X_s | X_0`` from the variance-preserving diffusion."""
    if s.ndim != 1 or len(s) != len(x0):
        raise ValueError("s must be a length-n vector")
    a = alpha(s.to(x0.dtype), beta)
    eps = torch.randn(x0.shape, generator=gen, dtype=x0.dtype, device=x0.device)
    return a.sqrt()[:, None] * x0 + (1.0 - a).sqrt()[:, None] * eps


def markov_pair(
    x0: torch.Tensor,
    s: torch.Tensor,
    gap: float,
    beta: float,
    gen: torch.Generator,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return noisier ``X_s`` and truly Markov-coupled cleaner ``X_c``.

    The root-connected cleaner time is ``c=max(0,s-gap)``.  In particular, this is
    not two independent noising operations from the same clean observation.
    """
    c = torch.clamp(s - float(gap), min=0.0)
    xc = forward_noise(x0, c, beta, gen)
    rho2 = alpha(s, beta) / alpha(c, beta)
    eps = torch.randn(x0.shape, generator=gen, dtype=x0.dtype, device=x0.device)
    xs = rho2.sqrt()[:, None] * xc + (1.0 - rho2).sqrt()[:, None] * eps
    return xs, xc, c


class GaussianMixtureRewardOracle:
    """Exact shared-diagonal-covariance Gaussian-mixture reward oracle.

    Under the base law, component ``J`` has weights ``w_j`` and clean distribution
    ``N(mu_j, diag(clean_std**2))``.  Frozen component rewards are ``q_j`` and the
    reward shown to the learner is the smooth terminal function
    ``Q(x)=E[q_J | X_0=x]``.  The reward-tilted marginal is therefore the same
    component family with weights proportional to ``w_j q_j``.
    """

    def __init__(
        self,
        means: torch.Tensor,
        clean_std: torch.Tensor,
        base_weights: torch.Tensor,
        mode_rewards: torch.Tensor,
        beta: float,
        name: str,
    ) -> None:
        means = torch.as_tensor(means, dtype=ORACLE_DTYPE)
        clean_std = torch.as_tensor(clean_std, dtype=ORACLE_DTYPE)
        weights = torch.as_tensor(base_weights, dtype=ORACLE_DTYPE)
        rewards = torch.as_tensor(mode_rewards, dtype=ORACLE_DTYPE)
        if means.ndim != 2 or means.shape[1] != 2:
            raise ValueError("means must have shape [components, 2]")
        k = means.shape[0]
        if clean_std.shape != (2,) or weights.shape != (k,) or rewards.shape != (k,):
            raise ValueError("clean_std, weights, or rewards have incompatible shapes")
        if not bool((clean_std > 0).all()):
            raise ValueError("clean standard deviations must be positive")
        if not bool((weights > 0).all()) or not torch.isclose(
            weights.sum(), torch.tensor(1.0, dtype=ORACLE_DTYPE), atol=1e-12, rtol=1e-12
        ):
            raise ValueError("base weights must be positive and sum to one")
        if not bool(((rewards > 0) & (rewards < 1)).all()):
            raise ValueError("mode rewards must lie strictly inside (0,1)")

        self.name = str(name)
        self.beta = float(beta)
        self.means = means.contiguous()
        self.clean_std = clean_std.contiguous()
        self.clean_var = self.clean_std.square()
        self.base_weights = weights.contiguous()
        self.log_base_weights = self.base_weights.log()
        self.mode_rewards = rewards.contiguous()
        self.log_mode_rewards = self.mode_rewards.log()
        self.expected_reward = float((self.base_weights * self.mode_rewards).sum())
        self.tilted_weights = (
            self.base_weights * self.mode_rewards / self.expected_reward
        ).contiguous()
        self.log_tilted_weights = self.tilted_weights.log()
        self.n_components = k

    def _inputs(self, x: torch.Tensor, s) -> Tuple[torch.Tensor, torch.Tensor]:
        xx = torch.as_tensor(x, dtype=ORACLE_DTYPE)
        if xx.ndim != 2 or xx.shape[1] != 2:
            raise ValueError("x must have shape [n,2]")
        ss = torch.as_tensor(s, dtype=ORACLE_DTYPE)
        if ss.ndim == 0:
            ss = ss.expand(len(xx))
        if ss.ndim != 1 or len(ss) != len(xx):
            raise ValueError("s must be scalar or a length-n vector")
        if not bool(((ss >= 0) & (ss <= 1)).all()):
            raise ValueError("forward time must lie in [0,1]")
        return xx, ss

    def marginal_parameters(self, s) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return component means [n,k,2] and shared diagonal variances [n,2]."""
        ss = torch.as_tensor(s, dtype=ORACLE_DTYPE)
        if ss.ndim == 0:
            ss = ss[None]
        a = alpha(ss, self.beta)
        means = a.sqrt()[:, None, None] * self.means[None, :, :]
        var = a[:, None] * self.clean_var[None, :] + (1.0 - a)[:, None]
        return means, var

    def component_log_densities(self, x: torch.Tensor, s) -> torch.Tensor:
        """Normalized Gaussian log densities, shape [n,k], in float64."""
        xx, ss = self._inputs(x, s)
        means, var = self.marginal_parameters(ss)
        delta = xx[:, None, :] - means
        log_normalizer = 0.5 * torch.log(2.0 * math.pi * var).sum(-1)
        return -0.5 * (delta.square() / var[:, None, :]).sum(-1) - log_normalizer[:, None]

    def component_posterior(
        self, x: torch.Tensor, s, tilted: bool = False
    ) -> torch.Tensor:
        log_phi = self.component_log_densities(x, s)
        logw = self.log_tilted_weights if tilted else self.log_base_weights
        return torch.softmax(log_phi + logw[None, :], dim=1)

    def all_fields(
        self, x: torch.Tensor, s
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return value, log-value gradient, base score, and tilted target score."""
        xx, ss = self._inputs(x, s)
        means, var = self.marginal_parameters(ss)
        delta = xx[:, None, :] - means
        log_norm = 0.5 * torch.log(2.0 * math.pi * var).sum(-1)
        log_phi = -0.5 * (delta.square() / var[:, None, :]).sum(-1) - log_norm[:, None]

        base_logits = log_phi + self.log_base_weights[None, :]
        numerator_logits = base_logits + self.log_mode_rewards[None, :]
        base_resp = torch.softmax(base_logits, dim=1)
        tilted_resp = torch.softmax(numerator_logits, dim=1)
        component_scores = -delta / var[:, None, :]
        base_score = (base_resp[:, :, None] * component_scores).sum(1)
        target_score = (tilted_resp[:, :, None] * component_scores).sum(1)
        log_den = torch.logsumexp(base_logits, dim=1)
        log_num = torch.logsumexp(numerator_logits, dim=1)
        value = torch.exp(log_num - log_den)
        guidance = target_score - base_score
        return value, guidance, base_score, target_score

    def value_guide_score(
        self, x: torch.Tensor, s
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        value, guidance, base, _ = self.all_fields(x, s)
        return value, guidance, base

    def value(self, x: torch.Tensor, s) -> torch.Tensor:
        return self.all_fields(x, s)[0]

    def guidance(self, x: torch.Tensor, s) -> torch.Tensor:
        return self.all_fields(x, s)[1]

    def base_score(self, x: torch.Tensor, s) -> torch.Tensor:
        return self.all_fields(x, s)[2]

    def target_score(self, x: torch.Tensor, s) -> torch.Tensor:
        return self.all_fields(x, s)[3]

    def log_value(self, x: torch.Tensor, s) -> torch.Tensor:
        xx, ss = self._inputs(x, s)
        log_phi = self.component_log_densities(xx, ss)
        log_den = torch.logsumexp(log_phi + self.log_base_weights[None, :], dim=1)
        log_num = torch.logsumexp(
            log_phi + self.log_base_weights[None, :] + self.log_mode_rewards[None, :],
            dim=1,
        )
        return log_num - log_den

    def terminal_reward(self, x0: torch.Tensor) -> torch.Tensor:
        """The deterministic smooth learner target Q(x0), not latent q_J."""
        return self.value(x0, torch.zeros(len(x0), dtype=ORACLE_DTYPE))

    def sample_marginal(
        self,
        n: int,
        s,
        gen: torch.Generator,
        tilted: bool = False,
        dtype: torch.dtype = MODEL_DTYPE,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample the exact finite-mixture marginal at arbitrary times."""
        if n <= 0:
            raise ValueError("n must be positive")
        ss = torch.as_tensor(s, dtype=ORACLE_DTYPE)
        if ss.ndim == 0:
            ss = ss.expand(n)
        if ss.ndim != 1 or len(ss) != n:
            raise ValueError("s must be scalar or length n")
        weights = self.tilted_weights if tilted else self.base_weights
        component = torch.multinomial(weights, n, replacement=True, generator=gen)
        a = alpha(ss, self.beta)
        mean = a.sqrt()[:, None] * self.means[component]
        var = a[:, None] * self.clean_var[None, :] + (1.0 - a)[:, None]
        eps = torch.randn((n, 2), generator=gen, dtype=ORACLE_DTYPE)
        return (mean + var.sqrt() * eps).to(dtype), component


def make_oracles(cfg: dict) -> Dict[str, GaussianMixtureRewardOracle]:
    """Construct the frozen eight-ring and rare-bistable exact oracles."""
    beta = float(cfg["beta"])
    ring_cfg = cfg["ring"]
    k = len(ring_cfg["base_weights"])
    if k != 8:
        raise ValueError("the preregistered ring must have eight components")
    angles = 2.0 * math.pi * torch.arange(k, dtype=ORACLE_DTYPE) / k
    ring_means = float(ring_cfg["radius"]) * torch.stack(
        [torch.cos(angles), torch.sin(angles)], dim=1
    )
    ring = GaussianMixtureRewardOracle(
        ring_means,
        ring_cfg["clean_std"],
        ring_cfg["base_weights"],
        ring_cfg["mode_rewards"],
        beta,
        "ring",
    )
    bistable_cfg = cfg["bistable"]
    bistable = GaussianMixtureRewardOracle(
        bistable_cfg["means"],
        bistable_cfg["clean_std"],
        bistable_cfg["base_weights"],
        bistable_cfg["mode_rewards"],
        beta,
        "bistable",
    )
    oracles = {"ring": ring, "bistable": bistable}

    # Runtime scientific guard: derived tilted laws must agree both with the supplied
    # config arrays and with the constants frozen in PRE_REGISTRATION.md/inventory.
    frozen_derived = {
        "ring": {
            "expected_reward": 0.46875,
            "tilted_weights": [
                0.25333333333333335,
                0.05333333333333334,
                0.17333333333333334,
                0.02666666666666667,
                0.22666666666666666,
                0.08,
                0.14666666666666667,
                0.04,
            ],
        },
        "bistable": {"expected_reward": 0.095, "tilted_weights": [0.5, 0.5]},
    }
    for toy_name, toy_oracle in oracles.items():
        toy_cfg = cfg[toy_name]
        cfg_weights = torch.as_tensor(toy_cfg["base_weights"], dtype=ORACLE_DTYPE)
        cfg_rewards = torch.as_tensor(toy_cfg["mode_rewards"], dtype=ORACLE_DTYPE)
        cfg_expected = float((cfg_weights * cfg_rewards).sum())
        cfg_tilted = cfg_weights * cfg_rewards / cfg_expected
        frozen = frozen_derived[toy_name]
        if abs(toy_oracle.expected_reward - cfg_expected) > 1e-14:
            raise AssertionError(f"{toy_name} expected reward disagrees with config")
        if not torch.allclose(toy_oracle.tilted_weights, cfg_tilted, atol=1e-14, rtol=0):
            raise AssertionError(f"{toy_name} tilted weights disagree with config")
        if abs(cfg_expected - frozen["expected_reward"]) > 1e-14:
            raise AssertionError(f"{toy_name} config changed its frozen expected reward")
        if not torch.allclose(
            cfg_tilted,
            torch.tensor(frozen["tilted_weights"], dtype=ORACLE_DTYPE),
            atol=1e-14,
            rtol=0,
        ):
            raise AssertionError(f"{toy_name} config changed its frozen tilted weights")
    return oracles


def sample_clean(
    oracle: GaussianMixtureRewardOracle, n: int, gen: torch.Generator
) -> Tuple[torch.Tensor, torch.Tensor]:
    return oracle.sample_marginal(n, 0.0, gen, tilted=False)


def sample_tilted_clean(
    oracle: GaussianMixtureRewardOracle, n: int, gen: torch.Generator
) -> Tuple[torch.Tensor, torch.Tensor]:
    return oracle.sample_marginal(n, 0.0, gen, tilted=True)


def sample_tilted_marginal(
    oracle: GaussianMixtureRewardOracle,
    n: int,
    s,
    gen: torch.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact tilted p_s initialization/sample, with no latent quadrature."""
    return oracle.sample_marginal(n, s, gen, tilted=True)


def sample_training_bank(
    oracle: GaussianMixtureRewardOracle, n: int, gen: torch.Generator
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample base X0 and its deterministic smooth terminal reward Q(X0)."""
    x0, _ = sample_clean(oracle, n, gen)
    with torch.no_grad():
        q = oracle.terminal_reward(x0).to(MODEL_DTYPE)
    return x0, q


class ScalarMLP(nn.Module):
    def __init__(self, width: int, depth: int):
        super().__init__()
        layers = []
        d = 3
        for _ in range(int(depth)):
            layers.extend([nn.Linear(d, int(width)), nn.SiLU()])
            d = int(width)
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, s[:, None]], dim=1)).squeeze(-1)


def scalar_value(net: nn.Module, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(net(x, s))


def reward_gradient(net: nn.Module, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Compute the learned guidance gradient grad_x log h_theta."""
    xx = x.detach().clone().requires_grad_(True)
    log_value = F.logsigmoid(net(xx, s)).sum()
    return torch.autograd.grad(log_value, xx)[0].detach()


def state_hash(net: nn.Module) -> str:
    digest = hashlib.sha256()
    for value in net.state_dict().values():
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def tensor_hash(*values: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _update_hash(digest, *values: torch.Tensor) -> None:
    for value in values:
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())


def _proper_loss(kind: str, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p = prediction.clamp(EPS, 1.0 - EPS)
    q = target.to(p.dtype).clamp(EPS, 1.0 - EPS)
    if kind == "mse":
        return 0.5 * (p - q).square().mean()
    if kind == "i_div":
        return (q * (q.log() - p.log()) - q + p).mean()
    if kind == "bernoulli_kl":
        return (
            q * (q.log() - p.log())
            + (1.0 - q) * ((1.0 - q).log() - (1.0 - p).log())
        ).mean()
    raise ValueError(f"unknown proper loss: {kind}")


METHOD_SPECS = {
    "direct_mse": ("mse", "terminal"),
    "mse_td": ("mse", "ema_cleaner"),
    "direct_i_div": ("i_div", "terminal"),
    "i_div_td": ("i_div", "ema_cleaner"),
    "direct_bernoulli_kl": ("bernoulli_kl", "terminal"),
    "bernoulli_kl_td": ("bernoulli_kl", "ema_cleaner"),
    "oracle_teacher_mse": ("mse", "exact_same_state"),
    "onehop_oracle_mse": ("mse", "exact_cleaner"),
}


@dataclass
class TrainResult:
    net: nn.Module
    curve: list
    schedule_hash: str
    init_hash: str
    final_hash: str
    target_final_hash: str
    target_forward_count: int
    ema_update_count: int
    oracle_target_count: int


def train_reward(
    method: str,
    seed: int,
    cfg: dict,
    data: Tuple[torch.Tensor, torch.Tensor],
    oracle: GaussianMixtureRewardOracle,
) -> TrainResult:
    """Train any matched-loss or ring target-source arm.

    The RNG schedule is method-independent.  Every arm, including direct and exact-
    oracle arms, performs one detached shadow-target forward and one EMA update per
    optimizer update, matching neural forward/update budget across branches.
    """
    if method not in METHOD_SPECS:
        raise ValueError(f"unknown method: {method}")
    if method in {"oracle_teacher_mse", "onehop_oracle_mse"} and oracle.name != "ring":
        raise ValueError("exact target-source ablations are preregistered for ring only")
    loss_kind, source = METHOD_SPECS[method]
    x0, terminal_q = data
    if len(x0) != len(terminal_q):
        raise ValueError("training x0 and q lengths differ")

    torch.manual_seed(int(seed))
    net = ScalarMLP(cfg["width"], cfg["depth"])
    target_net = ScalarMLP(cfg["width"], cfg["depth"])
    target_net.load_state_dict(net.state_dict())
    target_net.eval()
    init = state_hash(net)
    optimizer = torch.optim.Adam(net.parameters(), lr=float(cfg["learning_rate"]))
    gen = torch.Generator().manual_seed(500_000 + int(seed))
    schedule_digest = hashlib.sha256()
    curve = []
    oracle_target_count = 0

    for step in range(int(cfg["steps"])):
        batch = int(cfg["batch_size"])
        idx = torch.randint(0, len(x0), (batch,), generator=gen)
        anchor_idx = torch.randint(0, len(x0), (batch,), generator=gen)
        s = torch.rand(batch, generator=gen, dtype=MODEL_DTYPE)
        xs, xc, c = markov_pair(x0[idx], s, cfg["gap"], cfg["beta"], gen)
        _update_hash(schedule_digest, idx, anchor_idx, s, xs, xc, c)

        online = scalar_value(net, xs, s)
        anchor_prediction = scalar_value(net, x0[anchor_idx], torch.zeros_like(s))
        with torch.no_grad():
            # Deliberately executed for every branch, even when scientifically unused.
            ema_cleaner = scalar_value(target_net, xc, c)

        if source == "terminal":
            interior_target = terminal_q[idx]
        elif source == "ema_cleaner":
            interior_target = ema_cleaner
        elif source == "exact_same_state":
            with torch.no_grad():
                interior_target = oracle.value(xs, s).to(MODEL_DTYPE)
            oracle_target_count += batch
        elif source == "exact_cleaner":
            with torch.no_grad():
                interior_target = oracle.value(xc, c).to(MODEL_DTYPE)
            oracle_target_count += batch
        else:  # pragma: no cover - METHOD_SPECS is closed above
            raise AssertionError(source)

        interior_loss = _proper_loss(loss_kind, online, interior_target)
        anchor_loss = _proper_loss(loss_kind, anchor_prediction, terminal_q[anchor_idx])
        loss = interior_loss + float(cfg["anchor_weight"]) * anchor_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            retention = float(cfg["ema_retention"])
            for target_parameter, online_parameter in zip(
                target_net.parameters(), net.parameters()
            ):
                target_parameter.mul_(retention).add_(
                    online_parameter, alpha=1.0 - retention
                )

        if step % 100 == 0 or step == int(cfg["steps"]) - 1:
            curve.append(
                {
                    "step": step,
                    "total_loss": float(loss.detach()),
                    "interior_loss": float(interior_loss.detach()),
                    "anchor_loss": float(anchor_loss.detach()),
                }
            )

    steps = int(cfg["steps"])
    return TrainResult(
        net=net,
        curve=curve,
        schedule_hash=schedule_digest.hexdigest(),
        init_hash=init,
        final_hash=state_hash(net),
        target_final_hash=state_hash(target_net),
        target_forward_count=steps,
        ema_update_count=steps,
        oracle_target_count=oracle_target_count,
    )


def make_eval_bank(
    oracle: GaussianMixtureRewardOracle,
    n: int,
    lo: float,
    hi: float,
    beta: float,
    gen: torch.Generator,
    tilted: bool,
) -> dict:
    """Freeze one base-law or reward-tilted path-occupancy time bin."""
    if not (0.0 <= lo < hi <= 1.0):
        raise ValueError("invalid time-bin interval")
    if abs(float(beta) - oracle.beta) > 1e-12:
        raise ValueError("bank beta and oracle beta differ")
    x0, component = oracle.sample_marginal(n, 0.0, gen, tilted=tilted)
    s = float(lo) + (float(hi) - float(lo)) * torch.rand(
        n, generator=gen, dtype=MODEL_DTYPE
    )
    xs = forward_noise(x0, s, beta, gen)
    with torch.no_grad():
        value, guide, base_score, target_score = oracle.all_fields(xs, s)
    return {
        "x": xs,
        "s": s,
        "component": component,
        "time_lo": float(lo),
        "time_hi": float(hi),
        "tilted": bool(tilted),
        "oracle_value": value,
        "oracle_guide": guide,
        "oracle_base_score": base_score,
        "oracle_target_score": target_score,
    }


def _field_metrics(prediction: torch.Tensor, truth: torch.Tensor) -> Dict[str, float]:
    prediction = prediction.to(ORACLE_DTYPE)
    truth = truth.to(ORACLE_DTYPE)
    error_sum = (prediction - truth).square().sum()
    pred_sq = prediction.square().sum()
    truth_sq = truth.square().sum()
    dot = (prediction * truth).sum()
    return {
        "guidance_mse": float(error_sum / len(prediction)),
        "guidance_global_cosine": float(dot / (pred_sq * truth_sq).sqrt().clamp_min(1e-30)),
        "guidance_rms_norm_ratio": float((pred_sq / truth_sq.clamp_min(1e-30)).sqrt()),
        "guidance_error_sum": float(error_sum),
        "guidance_dot_sum": float(dot),
        "guidance_pred_sq_sum": float(pred_sq),
        "guidance_truth_sq_sum": float(truth_sq),
    }


def eval_reward_bin(
    net: nn.Module,
    bank: dict,
    oracle: Optional[GaussianMixtureRewardOracle] = None,
) -> Dict[str, float]:
    """Evaluate value and log-value-gradient error against the frozen oracle bank."""
    del oracle  # targets are frozen in the bank; retained for a stable runner API.
    x, s = bank["x"], bank["s"]
    net.eval()
    with torch.no_grad():
        prediction = scalar_value(net, x, s).to(ORACLE_DTYPE)
    predicted_guide = reward_gradient(net, x, s).to(ORACLE_DTYPE)
    truth = bank["oracle_value"].to(ORACLE_DTYPE)
    true_guide = bank["oracle_guide"].to(ORACLE_DTYPE)
    out = _field_metrics(predicted_guide, true_guide)
    value_error_sum = (prediction - truth).square().sum()
    out.update(
        {
            "n": len(x),
            "value_mse": float(value_error_sum / len(x)),
            "value_error_sum": float(value_error_sum),
            "value_relative_mse": float(
                (((prediction - truth) / truth.clamp_min(1e-12)).square()).mean()
            ),
            "predicted_gradient_dim0_mse": float(predicted_guide[:, 0].square().mean()),
            "predicted_gradient_dim1_mse": float(predicted_guide[:, 1].square().mean()),
        }
    )
    return out


def conditional_cleaner_samples(
    oracle: GaussianMixtureRewardOracle,
    x: torch.Tensor,
    s: torch.Tensor,
    c: torch.Tensor,
    n_inner: int,
    gen: torch.Generator,
) -> torch.Tensor:
    """Sample exactly from base ``X_c | X_s=x`` for the finite mixture."""
    if n_inner <= 0:
        raise ValueError("n_inner must be positive")
    xx = x.to(ORACLE_DTYPE)
    ss = s.to(ORACLE_DTYPE)
    cc = c.to(ORACLE_DTYPE)
    if not bool((cc <= ss + 1e-15).all()):
        raise ValueError("cleaner times must not exceed noisier times")
    posterior = oracle.component_posterior(xx, ss, tilted=False)
    component = torch.multinomial(
        posterior, n_inner, replacement=True, generator=gen
    )

    a_s = alpha(ss, oracle.beta)
    a_c = alpha(cc, oracle.beta)
    rho = torch.sqrt(a_s / a_c)
    var_s = a_s[:, None] * oracle.clean_var[None, :] + (1.0 - a_s)[:, None]
    var_c = a_c[:, None] * oracle.clean_var[None, :] + (1.0 - a_c)[:, None]
    mean_s_all = a_s.sqrt()[:, None, None] * oracle.means[None, :, :]
    mean_c_all = a_c.sqrt()[:, None, None] * oracle.means[None, :, :]
    gather_index = component[:, :, None].expand(-1, -1, 2)
    mean_s = torch.gather(mean_s_all, 1, gather_index)
    mean_c = torch.gather(mean_c_all, 1, gather_index)
    gain = rho[:, None] * var_c / var_s
    conditional_mean = mean_c + gain[:, None, :] * (xx[:, None, :] - mean_s)
    conditional_var = (
        var_c - rho[:, None].square() * var_c.square() / var_s
    ).clamp_min(0.0)
    eps = torch.randn(
        (len(xx), n_inner, 2), generator=gen, dtype=ORACLE_DTYPE
    )
    return (conditional_mean + conditional_var[:, None, :].sqrt() * eps).to(MODEL_DTYPE)


def make_bellman_bank(
    oracle: GaussianMixtureRewardOracle,
    cfg: dict,
    gen: torch.Generator,
) -> dict:
    """Construct a fixed base-law bank for conditional Bellman diagnostics."""
    n = int(cfg["bellman_points"])
    inner = int(cfg["bellman_inner_samples"])
    if inner % 2:
        raise ValueError("bellman_inner_samples must be even for split estimates")
    x0, _ = sample_clean(oracle, n, gen)
    s = torch.rand(n, generator=gen, dtype=MODEL_DTYPE)
    xs, _, c = markov_pair(x0, s, cfg["gap"], cfg["beta"], gen)
    cleaner = conditional_cleaner_samples(oracle, xs, s, c, inner, gen)
    return {"x": xs, "s": s, "c": c, "inner": cleaner}


def reward_bellman(
    net: Optional[nn.Module],
    bank: dict,
    oracle: Optional[GaussianMixtureRewardOracle] = None,
) -> Dict[str, float]:
    """Split-inner conditional Bellman residual and path-increment diagnostics."""
    x, s, c, inner = bank["x"], bank["s"], bank["c"], bank["inner"]
    n, k, _ = inner.shape
    if k % 2:
        raise ValueError("inner sample count must be even")
    flat_x = inner.reshape(-1, 2)
    flat_c = c[:, None].expand(n, k).reshape(-1)
    with torch.no_grad():
        if net is not None:
            qn = scalar_value(net, x, s).to(ORACLE_DTYPE)
            qc = scalar_value(net, flat_x, flat_c).reshape(n, k).to(ORACLE_DTYPE)
        else:
            if oracle is None:
                raise ValueError("oracle is required when net is None")
            qn = oracle.value(x, s)
            qc = oracle.value(flat_x, flat_c).reshape(n, k)
    first = qc[:, : k // 2].mean(1)
    second = qc[:, k // 2 :].mean(1)
    return {
        "bellman_residual_unbiased": float(((qn - first) * (qn - second)).mean()),
        "bellman_residual_nested": float((qn - qc.mean(1)).square().mean()),
        "temporal_increment_mse": float((qn - qc[:, 0]).square().mean()),
    }


def _total_score(
    x: torch.Tensor,
    s: torch.Tensor,
    net: Optional[nn.Module],
    oracle: GaussianMixtureRewardOracle,
    exact: bool,
) -> torch.Tensor:
    if exact:
        with torch.no_grad():
            return oracle.target_score(x, s).to(x.dtype)
    if net is None:
        raise ValueError("a learned net is required unless exact=True")
    with torch.no_grad():
        base = oracle.base_score(x, s).to(x.dtype)
    return base + reward_gradient(net, x, s).to(x.dtype)


def probability_flow_grid(steps: int, power: float) -> torch.Tensor:
    """Forward times from 1 to 0, concentrated near the clean endpoint."""
    if steps <= 0 or power <= 0:
        raise ValueError("steps and grid power must be positive")
    reverse_fraction = torch.linspace(0.0, 1.0, steps + 1, dtype=ORACLE_DTYPE)
    return (1.0 - reverse_fraction).pow(float(power))


def probability_flow_sample(
    net: Optional[nn.Module],
    oracle: GaussianMixtureRewardOracle,
    cfg: dict,
    seed: int,
    exact: bool = False,
    steps: Optional[int] = None,
    x1: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Heun integration of the reverse probability-flow ODE.

    The default initial law is the exact reward-tilted finite-mixture marginal p_1^Q.
    Supplying ``x1`` makes common-initial-state comparisons explicit.  The ODE is
    deterministic after initialization.
    """
    n_steps = int(cfg["sampling_steps"] if steps is None else steps)
    power = float(cfg.get("sampler_grid_power", 1.0))
    if x1 is None:
        gen = torch.Generator().manual_seed(int(seed))
        x, _ = sample_tilted_marginal(
            oracle, int(cfg["sampling_count"]), 1.0, gen
        )
    else:
        x = x1.detach().clone().to(MODEL_DTYPE)
    if len(x) == 0:
        raise ValueError("x1 must be nonempty")
    if net is not None:
        net.eval()
    grid = probability_flow_grid(n_steps, power)
    beta = float(cfg["beta"])
    if abs(beta - oracle.beta) > 1e-12:
        raise ValueError("sampler beta and oracle beta differ")

    for j in range(n_steps):
        s_now_value = float(grid[j])
        s_next_value = float(grid[j + 1])
        reverse_step = s_now_value - s_next_value
        s_now = torch.full((len(x),), s_now_value, dtype=x.dtype)
        score_now = _total_score(x, s_now, net, oracle, exact)
        drift_now = 0.5 * beta * (x + score_now)
        predictor = (x + reverse_step * drift_now).detach()
        s_next = torch.full((len(x),), s_next_value, dtype=x.dtype)
        score_next = _total_score(predictor, s_next, net, oracle, exact)
        drift_next = 0.5 * beta * (predictor + score_next)
        x = (x + 0.5 * reverse_step * (drift_now + drift_next)).detach()
    return x


def make_unit_projections(n: int, seed: int = 777) -> torch.Tensor:
    gen = torch.Generator().manual_seed(int(seed))
    projection = torch.randn((int(n), 2), generator=gen, dtype=MODEL_DTYPE)
    return projection / projection.norm(dim=1, keepdim=True).clamp_min(1e-12)


def sliced_wasserstein(
    x: torch.Tensor, y: torch.Tensor, projections: torch.Tensor
) -> float:
    n = min(len(x), len(y))
    if n == 0:
        raise ValueError("sample sets must be nonempty")
    projection = projections.to(x.dtype)
    xp = torch.sort(x[:n] @ projection.T, dim=0).values
    yp = torch.sort(y[:n].to(x.dtype) @ projection.T, dim=0).values
    return float(torch.sqrt((xp - yp).square().mean()))


def soft_mode_mass(
    samples: torch.Tensor,
    oracle: GaussianMixtureRewardOracle,
    tilted_posterior: bool = True,
) -> torch.Tensor:
    """Posterior-soft terminal component mass under the chosen mixture prior."""
    with torch.no_grad():
        posterior = oracle.component_posterior(
            samples, torch.zeros(len(samples), dtype=ORACLE_DTYPE), tilted=tilted_posterior
        )
    return posterior.mean(0)


def soft_mode_mass_error(
    samples: torch.Tensor, oracle: GaussianMixtureRewardOracle
) -> float:
    mass = soft_mode_mass(samples, oracle, tilted_posterior=True)
    return float((mass - oracle.tilted_weights).abs().sum())


def run_self_checks(cfg: dict) -> dict:
    """Fast deterministic checks for identities, pairing, branch matching, and APIs."""
    oracles = make_oracles(cfg)
    ring = oracles["ring"]
    gen = torch.Generator().manual_seed(91)
    x = torch.randn((24, 2), generator=gen)
    s = torch.rand(24, generator=gen)
    value, guide, base, target = ring.all_fields(x, s)
    score_identity = float((base + guide - target).abs().max())
    if score_identity > 2e-12 or not bool(torch.isfinite(value).all()):
        raise AssertionError("oracle score/value identity failed")
    terminal_value_error = float(
        (
            ring.terminal_reward(x)
            - ring.value(x, torch.zeros(len(x), dtype=ORACLE_DTYPE))
        )
        .abs()
        .max()
    )
    if terminal_value_error > 2e-14:
        raise AssertionError("terminal_reward differs from h(x,0)")

    bistable = oracles["bistable"]
    bistable_guide = bistable.guidance(x, s)
    bistable_irrelevant_dimension_max = float(bistable_guide[:, 1].abs().max())
    if bistable_irrelevant_dimension_max > 2e-12:
        raise AssertionError("bistable oracle guidance leaked into the second dimension")

    fd_errors = []
    step = 1e-5
    for i in range(4):
        for d in range(2):
            direction = torch.zeros(2, dtype=ORACLE_DTYPE)
            direction[d] = step
            plus = ring.log_value(x[i : i + 1].to(ORACLE_DTYPE) + direction, s[i : i + 1])
            minus = ring.log_value(x[i : i + 1].to(ORACLE_DTYPE) - direction, s[i : i + 1])
            fd_errors.append(float((plus - minus) / (2.0 * step) - guide[i, d]))
    finite_difference_max = max(abs(v) for v in fd_errors)
    if finite_difference_max > 2e-7:
        raise AssertionError("oracle log-value finite difference failed")

    small_cfg = dict(cfg)
    small_cfg.update(
        {
            "width": 12,
            "depth": 1,
            "steps": 3,
            "batch_size": 16,
            "bellman_points": 12,
            "bellman_inner_samples": 4,
            "sampling_count": 16,
            "sampling_steps": 4,
        }
    )
    data = sample_training_bank(ring, 64, torch.Generator().manual_seed(92))
    direct = train_reward("direct_mse", 0, small_cfg, data, ring)
    td = train_reward("mse_td", 0, small_cfg, data, ring)
    teacher = train_reward("oracle_teacher_mse", 0, small_cfg, data, ring)
    if len({direct.init_hash, td.init_hash, teacher.init_hash}) != 1:
        raise AssertionError("branch initialization mismatch")
    if len({direct.schedule_hash, td.schedule_hash, teacher.schedule_hash}) != 1:
        raise AssertionError("branch RNG schedule mismatch")
    if any(
        result.target_forward_count != small_cfg["steps"]
        or result.ema_update_count != small_cfg["steps"]
        for result in (direct, td, teacher)
    ):
        raise AssertionError("dummy shadow-target/EMA budget mismatch")

    learned_x = x[:8].to(MODEL_DTYPE)
    learned_s = s[:8].to(MODEL_DTYPE)
    differentiable_x = learned_x.detach().clone().requires_grad_(True)
    learned_h = scalar_value(direct.net, differentiable_x, learned_s)
    learned_grad_h = torch.autograd.grad(learned_h.sum(), differentiable_x)[0]
    learned_grad_log_h = reward_gradient(direct.net, learned_x, learned_s)
    learned_gradient_identity_max = float(
        (learned_grad_h - learned_h.detach()[:, None] * learned_grad_log_h)
        .abs()
        .max()
    )
    if learned_gradient_identity_max > 2e-6:
        raise AssertionError("learned gradient identity grad h = h grad log h failed")

    eval_bank = make_eval_bank(
        ring, 24, 0.2, 0.3, cfg["beta"], torch.Generator().manual_seed(93), True
    )
    metrics = eval_reward_bin(direct.net, eval_bank, ring)
    bellman_bank = make_bellman_bank(ring, small_cfg, torch.Generator().manual_seed(94))
    bellman = reward_bellman(None, bellman_bank, ring)
    x1, _ = sample_tilted_marginal(
        ring, small_cfg["sampling_count"], 1.0, torch.Generator().manual_seed(95)
    )
    terminal = probability_flow_sample(None, ring, small_cfg, 0, exact=True, x1=x1)
    target_clean, _ = sample_tilted_clean(
        ring, len(terminal), torch.Generator().manual_seed(96)
    )
    projections = make_unit_projections(8)
    if not all(math.isfinite(v) for v in metrics.values()):
        raise AssertionError("evaluation produced a non-finite metric")
    if not all(math.isfinite(v) for v in bellman.values()):
        raise AssertionError("Bellman evaluation produced a non-finite metric")
    mass = soft_mode_mass(terminal, ring)
    if abs(float(mass.sum()) - 1.0) > 1e-12:
        raise AssertionError("soft mode mass does not sum to one")

    return {
        "status": "passed",
        "oracle_score_identity_max_abs": score_identity,
        "terminal_reward_value_at_zero_max_abs": terminal_value_error,
        "bistable_irrelevant_dimension_guidance_max_abs": bistable_irrelevant_dimension_max,
        "oracle_finite_difference_max_abs": finite_difference_max,
        "learned_gradient_identity_max_abs": learned_gradient_identity_max,
        "matched_branch_schedule_hash": direct.schedule_hash,
        "dummy_target_forward_count_per_arm": direct.target_forward_count,
        "dummy_ema_update_count_per_arm": direct.ema_update_count,
        "eval_guidance_mse": metrics["guidance_mse"],
        "oracle_bellman_unbiased": bellman["bellman_residual_unbiased"],
        "exact_sampler_swd_smoke": sliced_wasserstein(terminal, target_clean, projections),
        "soft_mode_mass_sum": float(mass.sum()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    config_path = Path(__file__).with_name("reward_config_preregistered_v1.json")
    print(json.dumps(run_self_checks(json.loads(config_path.read_text())), indent=2))
