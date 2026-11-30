"""Train and apply the 2-D guidance models."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

import arms
from tasks import TASKS, get_task, sampling_oracle
from vendored import nonlinear_core as nl
from vendored import reward_core as rc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--task", choices=TASKS, required=True)
    train.add_argument("--arm", choices=("direct", "td"), required=True)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--steps", type=int, help="Override the number of training updates")
    train.add_argument("--output", type=Path, required=True)
    sample = commands.add_parser("sample")
    sample.add_argument("--checkpoint", type=Path, required=True)
    sample.add_argument("--target", type=int, choices=(0, 1))
    sample.add_argument("--seed", type=int, default=0)
    sample.add_argument("--count", type=int, default=64)
    sample.add_argument("--steps", type=int)
    sample.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new file")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "train":
        task = get_task(args.task)
        if args.steps is not None:
            task = replace(task, cfg={**task.cfg, "steps": args.steps})
        net = arms.train(task, args.arm, args.seed)
        with args.output.open("xb") as handle:
            torch.save({"task": args.task, "arm": args.arm, "state_dict": net.state_dict()}, handle)
        return

    if args.count < 1:
        parser.error("--count must be positive")
    if args.output.suffix != ".npy":
        parser.error("sample output must be a .npy file")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    task = get_task(checkpoint["task"])
    if task.is_classifier != (args.target is not None):
        parser.error("--target is required for two_moons and omitted for reward tasks")
    net = task.new_net()
    net.load_state_dict(checkpoint["state_dict"])
    net.eval().requires_grad_(False)
    cfg = {**task.cfg, "sampling_count": args.count}
    if args.steps is not None:
        cfg["sampling_steps"] = args.steps
    oracle = sampling_oracle(task.name)
    if task.name == "two_moons":
        cfg["sampling_count"] *= 2  # The upstream helper takes half the total per class.
        points = nl.reverse_sample_moons(net, oracle, args.target, cfg, args.seed)
    elif task.name == "spiral":
        points = nl.reverse_sample_spiral(net, oracle, cfg, args.seed)
    else:
        points = rc.probability_flow_sample(net, oracle, cfg, args.seed)
    with args.output.open("xb") as handle:
        np.save(handle, points.detach().numpy(), allow_pickle=False)


if __name__ == "__main__":
    main()
