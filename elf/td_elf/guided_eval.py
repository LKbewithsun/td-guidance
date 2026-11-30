"""Generate text with a TD or Direct classifier and the upstream ELF sampler."""

import argparse
import math
import os
from pathlib import Path
import sys

import torch

from td_elf.guidance import GuidanceSpec, install
from td_elf.model import GuidanceNet, grad_log_prob


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guidance-scale", type=float, required=True)
    parser.add_argument("--guidance-ckpt", type=Path)
    parser.add_argument("--target", type=int, default=1)
    parser.add_argument("--t-min", type=float, default=0.05)
    parser.add_argument("--t-max", type=float, default=1.0)
    args, upstream = parser.parse_known_args()
    if not math.isfinite(args.guidance_scale) or args.guidance_scale < 0:
        parser.error("--guidance-scale must be finite and nonnegative")
    if not 0 < args.t_min <= args.t_max <= 1:
        parser.error("require 0 < --t-min <= --t-max <= 1")
    if args.guidance_scale != 0 and args.guidance_ckpt is None:
        parser.error("--guidance-ckpt is required for nonzero guidance")
    src = os.environ.get("ELF_SRC")
    if not src or not (Path(src) / "eval.py").is_file():
        parser.error("set ELF_SRC to the upstream ELF src directory")
    src = Path(src).resolve()
    sys.path.insert(0, str(src))
    from utils import sampling_utils
    import eval as elf_eval

    restore = None
    if args.guidance_scale != 0:
        device = "cuda" if torch.cuda.is_available() and "--use_cpu" not in upstream else "cpu"
        checkpoint = torch.load(args.guidance_ckpt, map_location="cpu", weights_only=True)
        weights = checkpoint["deploy"]
        classes = weights["head.weight"].shape[0]
        if not 0 <= args.target < classes:
            parser.error("--target is not a class in the guidance checkpoint")
        net = GuidanceNet(n_classes=classes).to(device).eval().requires_grad_(False)
        net.load_state_dict(weights)
        spec = GuidanceSpec(grad_log_prob(net, args.target), args.guidance_scale, args.t_min, args.t_max)
        restore = install(sampling_utils, spec, float(checkpoint["args"]["noise_scale"]))

    sys.argv = [str(src / "eval.py"), *[arg for arg in upstream if arg != "--"],
                "--config_override", "online_eval=false",
                "--config_override", "use_wandb=false",
                "--config_override", "hf_repo_id=none"]
    os.chdir(src.parent)
    try:
        elf_eval.main()
    finally:
        if restore is not None:
            restore()


if __name__ == "__main__":
    main()
