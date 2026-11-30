"""Direct and TD training objectives for the 2-D guidance models."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _clampp(task, p):
    return p.clamp(1e-7, 1 - 1e-7) if task.family == "gm" else p.clamp(1e-6, 1 - 1e-6)


def anchor_loss(task, net, x0a, lab_a, s_like):
    out = net(x0a, torch.zeros_like(s_like))
    if task.is_classifier:
        return F.cross_entropy(out, lab_a)
    p = torch.sigmoid(out)
    if task.family == "gm":
        return 0.5 * (_clampp(task, p) - lab_a.clamp(1e-7, 1 - 1e-7)).square().mean()
    return 0.5 * (p - lab_a).square().mean()


def direct_per_example(task, out, lab):
    if task.is_classifier:
        return F.cross_entropy(out, lab, reduction="none")
    p = _clampp(task, torch.sigmoid(out))
    q = lab.clamp(1e-7, 1 - 1e-7) if task.family == "gm" else lab
    return 0.5 * (p - q).square()


def td_per_example(task, out, target_net, xc, c):
    with torch.no_grad():
        tout = target_net(xc, c)
    if task.is_classifier:
        tp = torch.softmax(tout, -1)
        return (tp * (tp.clamp_min(1e-8).log() - F.log_softmax(out, -1))).sum(-1)
    p = _clampp(task, torch.sigmoid(out))
    tq = _clampp(task, torch.sigmoid(tout))
    return 0.5 * (p - tq).square()


def train(task, arm, seed):
    if arm not in ("direct", "td"):
        raise ValueError(f"unknown training arm: {arm}")
    cfg = task.cfg
    gap = cfg["gap"]
    x0, lab = task.train_data(seed)
    torch.manual_seed(int(seed))
    net = task.new_net()
    target = task.new_net()
    target.load_state_dict(net.state_dict())
    target.eval()
    opt = torch.optim.Adam(net.parameters(), lr=float(cfg["learning_rate"]))
    gen = torch.Generator().manual_seed(task.train_gen_base + int(seed))
    B = int(cfg["batch_size"])
    for step in range(int(cfg["steps"])):
        idx = torch.randint(0, len(x0), (B,), generator=gen)
        ia = torch.randint(0, len(x0), (B,), generator=gen)
        s = task.draw_time(B, gen)
        xs, xc, c = task.markov_pair(x0[idx], s, gap, gen)
        out = net(xs, s)
        if arm == "td":
            interior = td_per_example(task, out, target, xc, c)
        else:
            interior = direct_per_example(task, out, lab[idx])
        loss = interior.mean() + float(cfg["anchor_weight"]) * anchor_loss(task, net, x0[ia], lab[ia], s)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if arm == "td":
            r = float(cfg["ema_retention"])
            with torch.no_grad():
                for pt, po in zip(target.parameters(), net.parameters()):
                    pt.mul_(r).add_(po, alpha=1.0 - r)
    return net
