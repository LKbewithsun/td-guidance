"""Train the topic guidance net on noisy ELF latents.

Arms (all predict f_t(z) = P(Y | Z_t = z), Y ~ labeler's soft AG-News label):
  direct : CE(f_t(z_t), y)                                    at every t
  hybrid : CE(f_t(z_t), y) + lam * CE(f_t(z_t), sg f~_t'(z_t'))   t' = min(t + dt, 1)
  td     : boundary CE at t' = 1 + TD elsewhere (hybrid without the direct term)
With --n-labeled K, the label-using terms see only a fixed random subset of K
documents; with --td-unlabeled the TD term is instead computed on documents
drawn from the full pool, whose labels are never read (pairs reaching the
clean endpoint t' = 1 are dropped from that term).
TD uses the soft all-class target from an EMA target net (whose fixed point
is the true conditional class probability), with f~_1 := y at the clean
endpoint.

Time convention (ELF): z_t = t x0 + (1 - t) s eps, t = 1 is data. The pair
(z_t, z_t') with t < t' is drawn from the Markov forward kernel
z_t = (t / t') z_t' + s * sqrt((1 - t)^2 - (t / t')^2 (1 - t')^2) * xi,
so it has the exact joint law of the noising process.
"""
import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from td_elf.model import GuidanceNet  # noqa: E402
from td_elf.data_identity import (  # noqa: E402
    ENCODER_ID, ENCODER_REVISION, label_path, load_labels, shard_sha256,
)

PAD = 0  # T5 pad id; ELF pads with "pad" for OWT


class ShardData:
    """Token rows + soft labels from labeled OWT-T5 shards, sampled uniformly."""

    def __init__(self, shard_paths, label_dir, classes, max_len=1024, seed=0):
        self.tables, self.labels = [], []
        self.digests = []
        for p in shard_paths:
            table = pa.ipc.open_stream(pa.memory_map(p)).read_all()
            digest = shard_sha256(p)
            self.digests.append(digest)
            self.tables.append(table.column("input_ids"))
            self.labels.append(load_labels(label_path(p, label_dir), digest, table.num_rows, classes))
        self.sizes = np.array([len(l) for l in self.labels])
        if np.any(self.sizes == 0) or len(set(self.digests)) != len(self.digests):
            raise ValueError("each input shard must be nonempty and supplied only once")
        self.max_len = max_len
        self.rng = np.random.default_rng(seed)
        self.index = None

    def restrict(self, k, seed=0):
        """Keep a fixed random subset of k documents (same for every arm and run seed)."""
        flat = np.random.default_rng(seed).choice(self.sizes.sum(), k, replace=False)
        off = np.concatenate([[0], np.cumsum(self.sizes)])
        sh = np.searchsorted(off, flat, side="right") - 1
        self.index = np.stack([sh, flat - off[sh]], 1)

    def batch(self, n, *, with_labels=True):
        if self.index is not None:
            pick = self.index[self.rng.integers(len(self.index), size=n)]
            s, r = pick[:, 0], [int(j) for j in pick[:, 1]]
        else:
            s = self.rng.choice(len(self.sizes), n, p=self.sizes / self.sizes.sum())
            r = [int(self.rng.integers(self.sizes[k])) for k in s]
        ids = np.full((n, self.max_len), PAD, np.int64)
        for i, (k, j) in enumerate(zip(s, r)):
            row = self.tables[k][j].as_py()[: self.max_len]
            ids[i, : len(row)] = row
        tokens = torch.from_numpy(ids)
        if not with_labels:
            return tokens
        y = np.stack([self.labels[k][j] for k, j in zip(s, r)]).astype(np.float32)
        return tokens, torch.from_numpy(y)


@torch.no_grad()
def encode(encoder, ids, latent_std=0.2):
    mask = (ids != PAD).long()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = encoder(input_ids=ids, attention_mask=mask).last_hidden_state
    return (h.float() / latent_std)


def sample_t(n, device):
    """Half uniform, half logit-normal(-0.8, 0.8) (ELF's sampling-time law)."""
    u = torch.rand(n, device=device)
    ln = torch.sigmoid(torch.randn(n, device=device) * 0.8 - 0.8)
    return torch.where(torch.rand(n, device=device) < 0.5, u, ln).clamp(0.0, 0.999)


def soft_ce(logits, target, weight=None):
    per = -(target * logits.float().log_softmax(-1)).sum(-1)
    if weight is None:
        return per.mean()
    return (per * weight).sum() / weight.sum().clamp(min=1.0)


def entropy(p, weight=None):
    per = -(p * p.clamp(min=1e-12).log()).sum(-1)
    if weight is None:
        return per.mean()
    return (per * weight).sum() / weight.sum().clamp(min=1.0)


def td_pair(x0, t, dt, s):
    """(z_t, t', z_t') from the exact Markov forward kernel."""
    tp = (t + dt).clamp(max=1.0)
    zp = tp[:, None, None] * x0 + (1 - tp[:, None, None]) * s * torch.randn_like(x0)
    r = (t / tp)[:, None, None]
    sd = s * ((1 - t[:, None, None]) ** 2 - r ** 2 * (1 - tp[:, None, None]) ** 2).clamp(min=0).sqrt()
    return r * zp + sd * torch.randn_like(x0), tp, zp


def cosine(step, total, warm):
    if step < warm:
        return step / max(1, warm)
    return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["direct", "hybrid", "td"], required=True)
    ap.add_argument("--shards", nargs="+", required=True)
    ap.add_argument("--label-dir", required=True)
    ap.add_argument("--val-shard", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default=None, help="checkpoint to fine-tune from (deploy weights)")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--n-classes", type=int, default=4)  # columns of the label files
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--lam-warmup", type=int, default=0,
                    help="ramp lam linearly from 0 over this many steps (TD targets start from a random net)")
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--tau", type=float, default=0.005, help="TD target EMA rate")
    ap.add_argument("--deploy-ema", type=float, default=0.999)
    ap.add_argument("--noise-scale", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--save-every", type=int, default=0, help="0 = save at every eval")
    ap.add_argument("--n-labeled", type=int, default=0, help="0 = all documents labeled")
    ap.add_argument("--labeled-seed", type=int, default=0)
    ap.add_argument("--td-unlabeled", action="store_true",
                    help="TD term on documents from the full pool (labels unused)")
    a = ap.parse_args()
    if a.steps < 1 or a.bs < 1 or a.eval_every < 1 or a.save_every < 0:
        ap.error("invalid training or checkpoint interval")
    if not 0 < a.dt <= 1 or not math.isfinite(a.noise_scale) or a.noise_scale <= 0:
        ap.error("--dt must be in (0, 1] and --noise-scale must be finite and positive")
    if a.td_unlabeled and (a.arm != "hybrid" or a.n_labeled < 1 or a.dt == 1):
        ap.error("--td-unlabeled requires a hybrid arm, a positive label budget and --dt below 1")
    if Path(a.out).exists():
        ap.error("--out must be a new run directory")
    data = ShardData(a.shards, a.label_dir, a.n_classes, seed=a.seed)
    val = ShardData([a.val_shard], a.label_dir, a.n_classes, seed=12345)
    if set(data.digests).intersection(val.digests):
        ap.error("training and validation must use different shards")
    if not 0 <= a.n_labeled <= data.sizes.sum():
        ap.error("--n-labeled exceeds the training pool")
    settings = {key: val for key, val in vars(a).items()
                if key not in {"shards", "val_shard", "label_dir", "init", "out"}}
    settings["training_shard_sha256"] = data.digests
    settings["validation_shard_sha256"] = val.digests
    torch.manual_seed(a.seed)
    dev = "cuda"

    from transformers import T5EncoderModel
    encoder = T5EncoderModel.from_pretrained(ENCODER_ID, revision=ENCODER_REVISION).to(dev).eval()
    for p in encoder.parameters():
        p.requires_grad_(False)

    net = GuidanceNet(n_classes=a.n_classes).to(dev)
    if a.init:
        checkpoint = torch.load(a.init, map_location="cpu", weights_only=True)
        if checkpoint["args"]["noise_scale"] != a.noise_scale:
            raise ValueError("initial checkpoint uses a different noise scale")
        net.load_state_dict(checkpoint["deploy"])
    target = copy.deepcopy(net).eval()
    deploy = copy.deepcopy(net).eval()
    for m in (target, deploy):
        m.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: cosine(s, a.steps, a.warmup))

    pool = None
    if a.n_labeled:
        if a.td_unlabeled:
            pool = copy.copy(data)
            pool.rng = np.random.default_rng(a.seed + 1000)
        data.restrict(a.n_labeled, a.labeled_seed)
    val_ids, val_y = val.batch(512)
    os.makedirs(a.out, exist_ok=False)
    with open(os.path.join(a.out, "args.json"), "x", encoding="utf-8") as output:
        json.dump(settings, output, indent=2)
    log = open(os.path.join(a.out, "log.jsonl"), "x", encoding="utf-8")
    s = a.noise_scale
    t0 = time.time()
    for step in range(1, a.steps + 1):
        lam = a.lam * min(1.0, step / a.lam_warmup) if a.lam_warmup else a.lam
        ids, y = data.batch(a.bs)
        ids, y = ids.to(dev), y.to(dev)
        x0 = encode(encoder, ids)
        B = x0.shape[0]
        t = sample_t(B, dev)
        if a.arm == "direct":
            z = t[:, None, None] * x0 + (1 - t[:, None, None]) * s * torch.randn_like(x0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss_direct = soft_ce(net(z, t), y)
            loss, loss_td = loss_direct, torch.zeros((), device=dev)
            td_kl = loss_td
        elif pool is not None:
            z = t[:, None, None] * x0 + (1 - t[:, None, None]) * s * torch.randn_like(x0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss_direct = soft_ce(net(z, t), y)
            xu = encode(encoder, pool.batch(a.bs, with_labels=False).to(dev))
            tu = sample_t(B, dev)
            zu, tpu, zpu = td_pair(xu, tu, a.dt, s)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                tgt = target(zpu, tpu).float().softmax(-1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss_td = soft_ce(net(zu, tu), tgt, weight=(tpu < 1.0).float())
            td_kl = loss_td.detach() - entropy(tgt, (tpu < 1.0).float())
            loss = loss_direct + lam * loss_td
        else:
            z, tp, zp = td_pair(x0, t, a.dt, s)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                tgt = target(zp, tp).float().softmax(-1)
            clean = (tp >= 1.0)[:, None].float()
            tgt = clean * y + (1 - clean) * tgt
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = net(z, t)
            loss_td = soft_ce(logits, tgt)
            td_kl = loss_td.detach() - entropy(tgt)
            loss_direct = soft_ce(logits, y)
            loss = loss_td if a.arm == "td" else loss_direct + lam * loss_td
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"non-finite loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        with torch.no_grad():
            for pt, pd_, pn in zip(target.parameters(), deploy.parameters(), net.parameters()):
                pt.lerp_(pn, a.tau)
                pd_.lerp_(pn, 1 - a.deploy_ema)
        validate = step % a.eval_every == 0 or step == a.steps
        save = step % (a.save_every or a.eval_every) == 0 or step == a.steps
        if step % 100 == 0 or validate or save:
            rec = dict(step=step, loss=loss.item(), direct=loss_direct.item(), td=loss_td.item(),
                       td_kl=td_kl.item(), lr=sched.get_last_lr()[0], sec=round(time.time() - t0, 1))
            if validate:
                rec.update(evaluate(deploy, encoder, val_ids, val_y, s, dev))
            if save:
                torch.save({"deploy": deploy.state_dict(), "net": net.state_dict(), "step": step,
                            "args": settings}, os.path.join(a.out, f"ckpt_{step:06d}.pt"))
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec, flush=True)


@torch.no_grad()
def evaluate(net, encoder, ids, y, s, dev, ts=(0.1, 0.3, 0.5, 0.7, 0.9, 1.0)):
    """Soft CE against the labeler and top-1 agreement, on fixed val noise."""
    gen = torch.Generator(device=dev).manual_seed(7)
    out = {}
    for t_val in ts:
        ce, acc = 0.0, 0.0
        for b in range(0, len(ids), 64):
            x0 = encode(encoder, ids[b:b + 64].to(dev))
            yy = y[b:b + 64].to(dev)
            t = torch.full((x0.shape[0],), t_val, device=dev)
            z = t_val * x0 + (1 - t_val) * s * torch.randn(x0.shape, device=dev, generator=gen)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = net(z, t).float()
            ce += soft_ce(lg, yy).item() * len(yy)
            acc += (lg.argmax(-1) == yy.argmax(-1)).float().sum().item()
        out[f"val_ce_t{t_val}"] = round(ce / len(ids), 4)
        out[f"val_acc_t{t_val}"] = round(acc / len(ids), 4)
    return out


if __name__ == "__main__":
    main()
