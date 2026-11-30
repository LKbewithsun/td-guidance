"""Noisy topic classifier f_t(z) on ELF latents (the guidance value net).

Input z in R^{L x 512} (ELF's normalized T5-small latent space) and time t in
[0, 1] (ELF convention: 1 = clean data). Tokens are merged in groups of
`patch` to keep attention cheap, time enters through adaptive LayerNorm,
and a mean-pooled head returns class logits.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def time_embed(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
    ang = t.float()[:, None] * 1000.0 * freqs[None]
    return torch.cat([ang.sin(), ang.cos()], dim=-1)


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.n1 = nn.LayerNorm(d, elementwise_affine=False)
        self.n2 = nn.LayerNorm(d, elementwise_affine=False)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.ada = nn.Linear(d, 6 * d)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x, c):
        s1, b1, g1, s2, b2, g2 = self.ada(c)[:, None].chunk(6, dim=-1)
        h = self.n1(x) * (1 + s1) + b1
        B, N, D = h.shape
        q, k, v = self.qkv(h).view(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D)
        x = x + (1 + g1) * self.proj(a)
        h = self.n2(x) * (1 + s2) + b2
        return x + (1 + g2) * self.mlp(h)


class GuidanceNet(nn.Module):
    def __init__(self, in_dim=512, d=384, depth=6, heads=6, patch=4, max_len=1024, n_classes=4):
        super().__init__()
        self.patch = patch
        self.inp = nn.Linear(in_dim * patch, d)
        self.pos = nn.Parameter(torch.zeros(1, max_len // patch, d))
        nn.init.normal_(self.pos, std=0.02)
        self.t_mlp = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_classes)

    def forward(self, z, t):
        B, L, D = z.shape
        x = self.inp(z.reshape(B, L // self.patch, D * self.patch)) + self.pos[:, : L // self.patch]
        c = F.silu(self.t_mlp(time_embed(t, 256)))
        for blk in self.blocks:
            x = blk(x, c)
        return self.head(self.norm(x).mean(dim=1))


def grad_log_prob(net, target):
    """Return (z, t) -> grad_z log softmax(net(z, t))[target], for td_elf.guidance."""
    def fn(z, t):
        z = z.detach().requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=z.is_cuda):
            logits = net(z, t)
        lp = logits.float().log_softmax(-1)[:, target].sum()
        (g,) = torch.autograd.grad(lp, z)
        return g
    return fn
