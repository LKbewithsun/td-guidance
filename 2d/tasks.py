"""Synthetic training data, models and noising for the 2-D examples.

Forward-noising time s runs from 0 (clean) to 1 (noise).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch

from vendored import nonlinear_core as nl
from vendored import reward_core as rc

HERE = Path(__file__).resolve().parent
NL_CFG = json.loads((HERE / "vendored/nonlinear_config_preregistered_v2.json").read_text())
RC_CFG = json.loads((HERE / "vendored/reward_config_preregistered_v1.json").read_text())

TASKS = ("ring", "bistable", "two_moons", "spiral")


@dataclass
class Task:
    name: str
    family: str          # "gm" (Gaussian-mixture reward), "nl_rew" (spiral), "nl_cls" (two moons)
    cfg: dict
    is_classifier: bool
    train_gen_base: int  # base seed of the per-seed training RNG schedule
    oracle: object = None

    # ---- data -------------------------------------------------------------
    def train_data(self, seed: int):
        """Return (x0, label): label is y (long) for two moons, q in (0,1) for rewards."""
        if self.name == "two_moons":
            g = torch.Generator().manual_seed(10_000 + seed)
            x, y, _ = nl.sample_moons(self.cfg["train_size"], self.cfg["two_moons_tube_sigma"], g)
            return x, y
        if self.name == "spiral":
            g = torch.Generator().manual_seed(20_000 + seed)
            x, _, _, q = nl.sample_spiral(self.cfg["train_size"], self.cfg["spiral_tube_sigma"], g)
            return x, q
        g = torch.Generator().manual_seed(int(self.cfg["training_seed_bases"][self.name]) + seed)
        return rc.sample_training_bank(self.oracle, int(self.cfg["train_size"]), g)

    def markov_pair(self, x0, s, gap, gen):
        if self.family == "gm":
            return rc.markov_pair(x0, s, gap, self.cfg["beta"], gen)
        return nl.markov_pair(x0, s, gap, self.cfg["beta"], gen)

    def draw_time(self, batch, gen):
        if self.family == "gm":
            return torch.rand(batch, generator=gen, dtype=rc.MODEL_DTYPE)
        return torch.rand(batch, generator=gen)

    # ---- networks ---------------------------------------------------------
    def new_net(self, out_dim: int | None = None):
        """Same architecture as the frozen experiments; returns a module mapping (x,s)->raw output.
        Scalar heads return shape [n]; class heads [n,2]; vector heads [n,out_dim]."""
        w, d = self.cfg["width"], self.cfg["depth"]
        if out_dim is None:
            out_dim = 2 if self.is_classifier else 1
        if self.family == "gm" and out_dim == 1:
            return rc.ScalarMLP(w, d)
        net = nl.MLP(out_dim, w, d)
        if out_dim == 1:
            return _Squeeze(net)
        return net


class _Squeeze(torch.nn.Module):
    """Wrap nl.MLP(1,...) so that it returns shape [n] (state_dict keys prefixed by 'm.')."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x, s):
        return self.m(x, s).squeeze(-1)


@lru_cache(maxsize=None)
def get_task(name: str) -> Task:
    if name in ("ring", "bistable"):
        cfg = dict(RC_CFG)
        return Task(name, "gm", cfg, False, 500_000, oracle=rc.make_oracles(cfg)[name])
    cfg = dict(NL_CFG)
    if name == "two_moons":
        return Task(name, "nl_cls", cfg, True, 100_000)
    if name == "spiral":
        return Task(name, "nl_rew", cfg, False, 200_000)
    raise ValueError(name)


@lru_cache(maxsize=None)
def sampling_oracle(name: str):
    """Oracle used to integrate the exact-score reverse SDE (512 nodes for quadrature tasks,
    as in the frozen guided sampler; exact finite sum for the Gaussian mixtures)."""
    t = get_task(name)
    c = t.cfg
    if name == "two_moons":
        return nl.MoonsOracle(c["sampling_oracle_points"], c["two_moons_tube_sigma"], c["beta"])
    if name == "spiral":
        return nl.SpiralOracle(c["sampling_oracle_points"], c["spiral_tube_sigma"], c["beta"])
    return t.oracle
