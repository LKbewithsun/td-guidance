"""Shared distributions, quadrature oracles, training, and metrics for nonlinear 2-D toys."""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


DTYPE = torch.float32
ORACLE_DTYPE = torch.float64
DEVICE = torch.device("cpu")


def alpha(s: torch.Tensor, beta: float) -> torch.Tensor:
    return torch.exp(-beta * s)


def forward_noise(x0: torch.Tensor, s: torch.Tensor, beta: float, gen: torch.Generator) -> torch.Tensor:
    a = alpha(s, beta)
    eps = torch.randn(x0.shape, generator=gen, dtype=x0.dtype, device=x0.device)
    return a.sqrt()[:, None] * x0 + (1.0 - a).sqrt()[:, None] * eps


def markov_pair(
    x0: torch.Tensor, s: torch.Tensor, gap: float, beta: float, gen: torch.Generator
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return noisier X_s, Markov-coupled cleaner X_c, c=max(0,s-gap)."""
    c = torch.clamp(s - gap, min=0.0)
    xc = forward_noise(x0, c, beta, gen)
    ratio = alpha(s, beta) / alpha(c, beta)
    eps = torch.randn(x0.shape, generator=gen, dtype=x0.dtype, device=x0.device)
    xn = ratio.sqrt()[:, None] * xc + (1.0 - ratio).sqrt()[:, None] * eps
    return xn, xc, c


def moons_curve(u: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x0 = torch.stack([torch.cos(u), torch.sin(u)], dim=-1)
    x1 = torch.stack([1.0 - torch.cos(u), 0.5 - torch.sin(u)], dim=-1)
    return torch.where(y[:, None] == 0, x0, x1)


def sample_moons(n: int, sigma: float, gen: torch.Generator, force_class: Optional[int] = None):
    if force_class is None:
        y = torch.randint(0, 2, (n,), generator=gen)
    else:
        y = torch.full((n,), int(force_class), dtype=torch.long)
    u = math.pi * torch.rand(n, generator=gen)
    z = moons_curve(u, y)
    x = z + sigma * torch.randn((n, 2), generator=gen)
    return x.to(DTYPE), y, u


def spiral_curve(u: torch.Tensor) -> torch.Tensor:
    radius = 0.25 + 1.35 * u
    theta = 1.5 * math.pi + 3.0 * math.pi * u
    return torch.stack([radius * torch.cos(theta), radius * torch.sin(theta)], dim=-1)


def spiral_reward(u: torch.Tensor) -> torch.Tensor:
    return -0.15 - 1.4 * (1.0 - torch.cos(2.0 * math.pi * (u - 0.72)))


def sample_spiral(n: int, sigma: float, gen: torch.Generator):
    u = torch.rand(n, generator=gen)
    z = spiral_curve(u)
    x = z + sigma * torch.randn((n, 2), generator=gen)
    r = spiral_reward(u)
    return x.to(DTYPE), u, r.to(DTYPE), torch.exp(r).to(DTYPE)


def midpoint_grid(n: int, dtype=ORACLE_DTYPE) -> torch.Tensor:
    return (torch.arange(n, dtype=dtype) + 0.5) / n


class MoonsOracle:
    def __init__(self, n_points: int, sigma: float, beta: float, dtype=ORACLE_DTYPE):
        if n_points % 2:
            raise ValueError("two-moons oracle point count must be even")
        m = n_points // 2
        u = math.pi * midpoint_grid(m, dtype=dtype)
        y0 = torch.zeros(m, dtype=torch.long)
        y1 = torch.ones(m, dtype=torch.long)
        self.class_nodes = torch.stack([moons_curve(u, y0), moons_curve(u, y1)]).to(dtype)
        self.nodes = self.class_nodes.reshape(-1, 2)
        self.weights = torch.full((n_points,), 1.0 / n_points, dtype=dtype)
        self.sigma, self.beta, self.dtype = sigma, beta, dtype

    def _class_logdensity_score(self, x: torch.Tensor, s: torch.Tensor):
        x, s = x.to(self.dtype), s.to(self.dtype)
        a = alpha(s, self.beta)
        v = a * self.sigma**2 + 1.0 - a
        means = a.sqrt()[:, None, None, None] * self.class_nodes[None, :, :, :]
        d = x[:, None, None, :] - means
        logk = -0.5 * d.square().sum(-1) / v[:, None, None]
        resp = torch.softmax(logk, dim=-1)
        scores = (resp[..., None] * (-d / v[:, None, None, None])).sum(2)
        logdens = torch.logsumexp(logk, dim=-1) - math.log(self.class_nodes.shape[1])
        return logdens, scores

    def posterior_guides_score(self, x: torch.Tensor, s: torch.Tensor):
        logdens, scores = self._class_logdensity_score(x, s)
        p = torch.softmax(logdens, dim=1)
        base = (p[..., None] * scores).sum(1)
        guides = scores - base[:, None, :]
        return p, guides, base

    def log_posterior(self, x: torch.Tensor, s: torch.Tensor, y: torch.Tensor):
        p, _, _ = self.posterior_guides_score(x, s)
        return p.gather(1, y.to(torch.long)[:, None]).squeeze(1).log()


class SpiralOracle:
    def __init__(self, n_points: int, sigma: float, beta: float, dtype=ORACLE_DTYPE):
        self.u = midpoint_grid(n_points, dtype=dtype)
        self.nodes = spiral_curve(self.u).to(dtype)
        self.reward = spiral_reward(self.u).to(dtype)
        self.q = torch.exp(self.reward)
        self.weights = torch.full((n_points,), 1.0 / n_points, dtype=dtype)
        self.sigma, self.beta, self.dtype = sigma, beta, dtype

    def _responsibilities(self, x: torch.Tensor, s: torch.Tensor, log_extra: Optional[torch.Tensor] = None):
        x, s = x.to(self.dtype), s.to(self.dtype)
        a = alpha(s, self.beta)
        v = a * self.sigma**2 + 1.0 - a
        means = a.sqrt()[:, None, None] * self.nodes[None, :, :]
        d = x[:, None, :] - means
        logk = -0.5 * d.square().sum(-1) / v[:, None]
        if log_extra is not None:
            logk = logk + log_extra[None, :]
        resp = torch.softmax(logk, dim=1)
        score = (resp[..., None] * (-d / v[:, None, None])).sum(1)
        logmean = torch.logsumexp(logk, dim=1) - math.log(self.nodes.shape[0])
        return resp, score, logmean

    def value_guide_score(self, x: torch.Tensor, s: torch.Tensor):
        _, base_score, logden = self._responsibilities(x, s)
        _, q_score, lognum = self._responsibilities(x, s, self.q.log())
        h = torch.exp(lognum - logden)
        return h, q_score - base_score, base_score

    def expected_reward(self, x: torch.Tensor, s: torch.Tensor):
        resp, _, _ = self._responsibilities(x, s)
        return (resp * self.reward[None, :]).sum(1)

    def log_value(self, x: torch.Tensor, s: torch.Tensor):
        h, _, _ = self.value_guide_score(x, s)
        return h.log()


def conditional_cleaner_samples(
    x: torch.Tensor,
    s: torch.Tensor,
    c: torch.Tensor,
    nodes: torch.Tensor,
    weights: torch.Tensor,
    tube_sigma: float,
    beta: float,
    n_inner: int,
    gen: torch.Generator,
) -> torch.Tensor:
    """Quadrature-mixture sample from X_c | X_s=x under the base process."""
    dtype = nodes.dtype
    ans = []
    logw = weights.to(dtype).log()
    for i in range(len(x)):
        si, ci, xi = s[i].to(dtype), c[i].to(dtype), x[i].to(dtype)
        aa_s, aa_c = alpha(si, beta), alpha(ci, beta)
        vs = aa_s * tube_sigma**2 + 1.0 - aa_s
        vc = aa_c * tube_sigma**2 + 1.0 - aa_c
        mu_s = aa_s.sqrt() * nodes
        logits = logw - 0.5 * (xi[None, :] - mu_s).square().sum(-1) / vs
        idx = torch.multinomial(torch.softmax(logits, 0), n_inner, replacement=True, generator=gen)
        rho = torch.sqrt(aa_s / aa_c)
        mu_c = aa_c.sqrt() * nodes[idx]
        gain = rho * vc / vs
        cond_mean = mu_c + gain * (xi[None, :] - rho * mu_c)
        cond_var = torch.clamp(vc - rho.square() * vc.square() / vs, min=0.0)
        eps = torch.randn((n_inner, 2), generator=gen, dtype=dtype)
        ans.append(cond_mean + cond_var.sqrt() * eps)
    return torch.stack(ans).to(DTYPE)


class MLP(nn.Module):
    def __init__(self, out_dim: int, width: int, depth: int):
        super().__init__()
        layers = []
        d = 3
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.SiLU()]
            d = width
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, s: torch.Tensor):
        return self.net(torch.cat([x, s[:, None]], dim=1))


def classifier_probs(net: nn.Module, x: torch.Tensor, s: torch.Tensor):
    return torch.softmax(net(x, s), dim=-1)


def scalar_value(net: nn.Module, x: torch.Tensor, s: torch.Tensor):
    return torch.sigmoid(net(x, s).squeeze(-1))


def state_hash(net: nn.Module) -> str:
    h = hashlib.sha256()
    for p in net.state_dict().values():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def tensor_hash(*xs: torch.Tensor) -> str:
    h = hashlib.sha256()
    for x in xs:
        h.update(x.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@dataclass
class TrainResult:
    net: nn.Module
    curve: list
    schedule_hash: str
    init_hash: str


def _update_hash(h, *xs):
    for x in xs:
        h.update(x.detach().cpu().contiguous().numpy().tobytes())


def train_classifier(method: str, seed: int, cfg: dict, data: tuple) -> TrainResult:
    x0, y, _ = data
    torch.manual_seed(seed)
    net = MLP(2, cfg["width"], cfg["depth"])
    target = MLP(2, cfg["width"], cfg["depth"])
    target.load_state_dict(net.state_dict())
    target.eval()
    init = state_hash(net)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["learning_rate"])
    gen = torch.Generator().manual_seed(100_000 + seed)
    sh, curve = hashlib.sha256(), []
    for step in range(cfg["steps"]):
        idx = torch.randint(0, len(x0), (cfg["batch_size"],), generator=gen)
        ia = torch.randint(0, len(x0), (cfg["batch_size"],), generator=gen)
        s = torch.rand(cfg["batch_size"], generator=gen)
        xn, xc, c = markov_pair(x0[idx], s, cfg["gap"], cfg["beta"], gen)
        _update_hash(sh, idx, ia, s, xn, xc, c)
        logits = net(xn, s)
        anchor = F.cross_entropy(net(x0[ia], torch.zeros_like(s)), y[ia])
        if method == "direct_ce":
            interior = F.cross_entropy(logits, y[idx])
        else:
            p = torch.softmax(logits, -1)
            with torch.no_grad():
                tp = torch.softmax(target(xc, c), -1)
            if method == "brier_td":
                interior = 0.5 * (p - tp).square().sum(-1).mean()
            elif method == "forward_kl_td":
                interior = (tp * (tp.clamp_min(1e-8).log() - F.log_softmax(logits, -1))).sum(-1).mean()
            else:
                raise ValueError(method)
        loss = interior + cfg["anchor_weight"] * anchor
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if method != "direct_ce":
            with torch.no_grad():
                for pt, po in zip(target.parameters(), net.parameters()):
                    pt.mul_(cfg["ema_retention"]).add_(po, alpha=1.0 - cfg["ema_retention"])
        if step % 100 == 0 or step == cfg["steps"] - 1:
            curve.append({"step": step, "total_loss": float(loss), "interior_loss": float(interior), "anchor_loss": float(anchor)})
    return TrainResult(net, curve, sh.hexdigest(), init)


def train_reward(method: str, seed: int, cfg: dict, data: tuple) -> TrainResult:
    x0, _, _, q = data
    torch.manual_seed(seed)
    net = MLP(1, cfg["width"], cfg["depth"])
    target = MLP(1, cfg["width"], cfg["depth"])
    target.load_state_dict(net.state_dict())
    target.eval()
    init = state_hash(net)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["learning_rate"])
    gen = torch.Generator().manual_seed(200_000 + seed)
    sh, curve = hashlib.sha256(), []
    eps = 1e-6
    for step in range(cfg["steps"]):
        idx = torch.randint(0, len(x0), (cfg["batch_size"],), generator=gen)
        ia = torch.randint(0, len(x0), (cfg["batch_size"],), generator=gen)
        s = torch.rand(cfg["batch_size"], generator=gen)
        xn, xc, c = markov_pair(x0[idx], s, cfg["gap"], cfg["beta"], gen)
        _update_hash(sh, idx, ia, s, xn, xc, c)
        p = scalar_value(net, xn, s).clamp(eps, 1.0 - eps)
        anchor_p = scalar_value(net, x0[ia], torch.zeros_like(s))
        anchor = 0.5 * (anchor_p - q[ia]).square().mean()
        if method == "direct_mse":
            interior = 0.5 * (p - q[idx]).square().mean()
        else:
            with torch.no_grad():
                tq = scalar_value(target, xc, c).clamp(eps, 1.0 - eps)
            if method == "mse_td":
                interior = 0.5 * (p - tq).square().mean()
            elif method == "i_div_td":
                interior = (tq * (tq.log() - p.log()) - tq + p).mean()
            elif method == "bernoulli_kl_td":
                interior = (tq * (tq.log() - p.log()) + (1.0 - tq) * ((1.0 - tq).log() - (1.0 - p).log())).mean()
            else:
                raise ValueError(method)
        loss = interior + cfg["anchor_weight"] * anchor
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if method != "direct_mse":
            with torch.no_grad():
                for pt, po in zip(target.parameters(), net.parameters()):
                    pt.mul_(cfg["ema_retention"]).add_(po, alpha=1.0 - cfg["ema_retention"])
        if step % 100 == 0 or step == cfg["steps"] - 1:
            curve.append({"step": step, "total_loss": float(loss), "interior_loss": float(interior), "anchor_loss": float(anchor)})
    return TrainResult(net, curve, sh.hexdigest(), init)


def classifier_gradient(net: nn.Module, x: torch.Tensor, s: torch.Tensor, y: torch.Tensor):
    xx = x.detach().clone().requires_grad_(True)
    lp = F.log_softmax(net(xx, s), -1).gather(1, y[:, None]).sum()
    return torch.autograd.grad(lp, xx)[0]


def reward_gradient(net: nn.Module, x: torch.Tensor, s: torch.Tensor):
    xx = x.detach().clone().requires_grad_(True)
    logh = F.logsigmoid(net(xx, s).squeeze(-1)).sum()
    return torch.autograd.grad(logh, xx)[0]


def global_field_metrics(pred: torch.Tensor, truth: torch.Tensor) -> Dict[str, float]:
    mse = (pred - truth).square().sum(-1).mean()
    dot = (pred * truth).sum()
    denom = pred.square().sum().sqrt() * truth.square().sum().sqrt()
    ratio = torch.sqrt(pred.square().sum() / truth.square().sum().clamp_min(1e-20))
    return {"guidance_mse": float(mse), "guidance_global_cosine": float(dot / denom.clamp_min(1e-20)), "guidance_rms_norm_ratio": float(ratio)}


def oracle_ece(pred: torch.Tensor, truth: torch.Tensor, bins: int = 10) -> float:
    conf, label = pred.max(1)
    true_conf = truth.gather(1, label[:, None]).squeeze(1)
    total = torch.tensor(0.0, dtype=pred.dtype)
    for lo, hi in zip(torch.linspace(0.5, 0.95, bins), torch.linspace(0.55, 1.0, bins)):
        mask = (conf >= lo) & (conf < hi if hi < 1 else conf <= hi)
        if mask.any():
            total += mask.float().mean() * (conf[mask].mean() - true_conf[mask].mean()).abs()
    return float(total)


def eval_classifier_bin(net: nn.Module, bank: dict, oracle: MoonsOracle) -> Dict[str, float]:
    x, s, y = bank["x"], bank["s"], bank["y"]
    with torch.no_grad():
        if "oracle_value" in bank:
            truth, guides = bank["oracle_value"], bank["oracle_guides"]
        else:
            truth, guides, _ = oracle.posterior_guides_score(x, s)
            truth = truth.to(DTYPE); guides = guides.to(DTYPE)
        pred = classifier_probs(net, x, s)
    gp = classifier_gradient(net, x, s, y)
    gt = guides[torch.arange(len(y)), y]
    out = global_field_metrics(gp, gt)
    out["value_mse"] = float((pred - truth).square().sum(-1).mean())
    out["posterior_mae"] = float((pred - truth).abs().mean())
    out["expected_nll"] = float(-(truth * pred.clamp_min(1e-8).log()).sum(-1).mean())
    out["expected_brier"] = float((pred.square().sum(-1) - 2.0 * (truth * pred).sum(-1) + 1.0).mean())
    out["oracle_ece"] = oracle_ece(pred, truth)
    return out


def eval_reward_bin(net: nn.Module, bank: dict, oracle: SpiralOracle) -> Dict[str, float]:
    x, s = bank["x"], bank["s"]
    with torch.no_grad():
        if "oracle_value" in bank:
            truth, gt = bank["oracle_value"], bank["oracle_guide"]
        else:
            truth, gt, _ = oracle.value_guide_score(x, s)
            truth, gt = truth.to(DTYPE), gt.to(DTYPE)
        pred = scalar_value(net, x, s)
    gp = reward_gradient(net, x, s)
    out = global_field_metrics(gp, gt)
    out["value_mse"] = float((pred - truth).square().mean())
    out["value_relative_mse"] = float(((pred - truth) / truth.clamp_min(1e-5)).square().mean())
    return out


def classifier_bellman(net: nn.Module, bank: dict, oracle: Optional[MoonsOracle] = None):
    x, s, c, inner = bank["x"], bank["s"], bank["c"], bank["inner"]
    n, k, _ = inner.shape
    if oracle is None:
        with torch.no_grad():
            qn = classifier_probs(net, x, s)
            qc = classifier_probs(net, inner.reshape(-1, 2), c[:, None].expand(n, k).reshape(-1)).reshape(n, k, 2)
    else:
        with torch.no_grad():
            qn, _, _ = oracle.posterior_guides_score(x, s)
            flatx, flats = inner.reshape(-1, 2), c[:, None].expand(n, k).reshape(-1)
            chunks=[]
            for j in range(0,len(flatx),256):
                z,_,_=oracle.posterior_guides_score(flatx[j:j+256],flats[j:j+256]); chunks.append(z.to(DTYPE))
            qn, qc = qn.to(DTYPE), torch.cat(chunks).reshape(n, k, 2)
    a, b = qc[:, : k//2].mean(1), qc[:, k//2 :].mean(1)
    unbiased = ((qn - a) * (qn - b)).sum(-1).mean()
    nested = (qn - qc.mean(1)).square().sum(-1).mean()
    increment = (qn - qc[:, 0]).square().sum(-1).mean()
    return {"bellman_residual_unbiased": float(unbiased), "bellman_residual_nested": float(nested), "temporal_increment_mse": float(increment)}


def reward_bellman(net: nn.Module, bank: dict, oracle: Optional[SpiralOracle] = None):
    x, s, c, inner = bank["x"], bank["s"], bank["c"], bank["inner"]
    n, k, _ = inner.shape
    if oracle is None:
        with torch.no_grad():
            qn = scalar_value(net, x, s)
            qc = scalar_value(net, inner.reshape(-1, 2), c[:, None].expand(n, k).reshape(-1)).reshape(n, k)
    else:
        with torch.no_grad():
            qn, _, _ = oracle.value_guide_score(x, s)
            flatx, flats = inner.reshape(-1, 2), c[:, None].expand(n, k).reshape(-1)
            chunks=[]
            for j in range(0,len(flatx),256):
                z,_,_=oracle.value_guide_score(flatx[j:j+256],flats[j:j+256]); chunks.append(z.to(DTYPE))
            qn, qc = qn.to(DTYPE), torch.cat(chunks).reshape(n, k)
    a, b = qc[:, : k//2].mean(1), qc[:, k//2 :].mean(1)
    unbiased = ((qn-a)*(qn-b)).mean()
    nested = (qn-qc.mean(1)).square().mean()
    increment = (qn-qc[:, 0]).square().mean()
    return {"bellman_residual_unbiased": float(unbiased), "bellman_residual_nested": float(nested), "temporal_increment_mse": float(increment)}


def sliced_wasserstein(x: torch.Tensor, y: torch.Tensor, projections: torch.Tensor) -> float:
    n = min(len(x), len(y)); x, y = x[:n], y[:n]
    xp = torch.sort(x @ projections.T, dim=0).values
    yp = torch.sort(y @ projections.T, dim=0).values
    return float(torch.sqrt((xp-yp).square().mean()))


def rbf_mmd(x: torch.Tensor, y: torch.Tensor, bandwidth: float) -> float:
    kxx = torch.exp(-torch.cdist(x, x).square() / (2*bandwidth**2)).mean()
    kyy = torch.exp(-torch.cdist(y, y).square() / (2*bandwidth**2)).mean()
    kxy = torch.exp(-torch.cdist(x, y).square() / (2*bandwidth**2)).mean()
    return float(kxx + kyy - 2*kxy)


def target_bandwidth(target: torch.Tensor) -> float:
    z = target[: min(256, len(target))]
    d = torch.pdist(z)
    return float(d.median().clamp_min(0.05))


def js_histogram(a: torch.Tensor, b: torch.Tensor, bins: int = 20) -> float:
    ha = torch.histc(a, bins=bins, min=0.0, max=1.0); hb = torch.histc(b, bins=bins, min=0.0, max=1.0)
    pa, pb = ha/ha.sum(), hb/hb.sum(); m = 0.5*(pa+pb); eps=1e-12
    return float(0.5*((pa+eps)*((pa+eps)/(m+eps)).log()).sum()+0.5*((pb+eps)*((pb+eps)/(m+eps)).log()).sum())


def nearest_curve_stats(x: torch.Tensor, curve_nodes: torch.Tensor):
    d = torch.cdist(x, curve_nodes.to(x.dtype))
    mins, idx = d.min(1)
    return mins, (idx.to(DTYPE)+0.5)/len(curve_nodes)


def reverse_sample_moons(net, oracle: MoonsOracle, cls: int, cfg: dict, seed: int, exact=False):
    gen = torch.Generator().manual_seed(seed)
    n = cfg["sampling_count"] // 2
    x0, _, _ = sample_moons(n, cfg["two_moons_tube_sigma"], gen, force_class=cls)
    x = forward_noise(x0, torch.ones(n), cfg["beta"], gen)
    dt = 1.0/cfg["sampling_steps"]
    y = torch.full((n,), cls, dtype=torch.long)
    for j in range(cfg["sampling_steps"]):
        s = torch.full((n,), 1.0-j*dt)
        with torch.no_grad():
            _, guides, base = oracle.posterior_guides_score(x, s)
            base = base.to(DTYPE)
            if exact: g = guides[:, cls].to(DTYPE)
        if not exact: g = classifier_gradient(net, x, s, y)
        drift = 0.5*cfg["beta"]*x + cfg["beta"]*(base+g)
        x = (x + dt*drift + math.sqrt(cfg["beta"]*dt)*torch.randn(x.shape, generator=gen)).detach()
    return x


def sample_tilted_spiral(n: int, sigma: float, gen: torch.Generator, grid: int = 4096):
    ugrid = midpoint_grid(grid, dtype=DTYPE)
    q = torch.exp(spiral_reward(ugrid))
    idx = torch.multinomial(q/q.sum(), n, replacement=True, generator=gen)
    u = ugrid[idx]
    x = spiral_curve(u) + sigma*torch.randn((n,2), generator=gen)
    return x.to(DTYPE), u


def reverse_sample_spiral(net, oracle: SpiralOracle, cfg: dict, seed: int, exact=False):
    gen = torch.Generator().manual_seed(seed)
    n = cfg["sampling_count"]
    x0, _ = sample_tilted_spiral(n, cfg["spiral_tube_sigma"], gen)
    x = forward_noise(x0, torch.ones(n), cfg["beta"], gen)
    dt = 1.0/cfg["sampling_steps"]
    for j in range(cfg["sampling_steps"]):
        s = torch.full((n,), 1.0-j*dt)
        with torch.no_grad():
            _, gt, base = oracle.value_guide_score(x, s)
            base, gt = base.to(DTYPE), gt.to(DTYPE)
        g = gt if exact else reward_gradient(net, x, s)
        drift = 0.5*cfg["beta"]*x + cfg["beta"]*(base+g)
        x = (x + dt*drift + math.sqrt(cfg["beta"]*dt)*torch.randn(x.shape, generator=gen)).detach()
    return x
