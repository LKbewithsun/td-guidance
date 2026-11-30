"""Generate CIFAR-10 images from a single trained guidance checkpoint."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from diffusers import DDPMScheduler, UNet2DModel

from base_config import load_protocol as load_base, verify_generator
from fresh10_protocol import load_protocol
from guided_sampler import sample_batch
from model_factory import build_guidance_model
from scheduler_fingerprint import scheduler_fingerprint
from train_helpers import model_config, state_dict_sha256

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/fresh10.json")
    parser.add_argument("--checkpoint", type=Path, help="guidance_*.pt from train.py")
    parser.add_argument("--class-id", type=int, choices=range(10), default=0)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True, help="Output .npz file")
    args = parser.parse_args()
    if not math.isfinite(args.scale) or args.scale < 0:
        parser.error("--scale must be finite and nonnegative")
    if args.scale != 0 and args.checkpoint is None:
        parser.error("--checkpoint is required for nonzero guidance")
    if args.count < 1 or args.batch_size < 1:
        parser.error("--count and --batch-size must be positive")
    if args.output.suffix != ".npz" or args.output.exists():
        parser.error("--output must be a new .npz file")

    protocol = load_protocol(args.protocol)
    base = load_base(ROOT / protocol["parent"]["protocol_path"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_root = verify_generator(base)
    scheduler = DDPMScheduler.from_pretrained(model_root)
    if scheduler.config.prediction_type != "epsilon":
        raise ValueError("sampling requires an epsilon-prediction scheduler")
    classifier = None
    if args.scale != 0:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if checkpoint.get("schema_version") != "td_cifar10_guidance_v1":
            raise ValueError("expected a guidance_*.pt checkpoint produced by train.py")
        schedule_hash = scheduler_fingerprint(scheduler)["alphas_cumprod"]["sha256_float64"]
        if checkpoint["noise_schedule_sha256"] != schedule_hash:
            raise ValueError("checkpoint and sampler use different noise schedules")
        classifier = build_guidance_model(model_config(base))
        classifier.load_state_dict(checkpoint["online_state_dict"], strict=True)
        if state_dict_sha256(classifier) != checkpoint["online_state_sha256"]:
            raise ValueError("checkpoint weights do not match their recorded hash")
        classifier.to(device).eval().requires_grad_(False)

    unet = UNet2DModel.from_pretrained(model_root, use_safetensors=True)
    unet.to(device).eval().requires_grad_(False)
    sampler = protocol["generation"]["sampler"]
    scheduler.set_timesteps(int(sampler["num_inference_steps"]), device=device)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    images = []
    for start in range(0, args.count, args.batch_size):
        count = min(args.batch_size, args.count - start)
        labels = torch.full((count,), args.class_id, dtype=torch.long, device=device)
        batch = sample_batch(unet, scheduler, classifier, labels, args.scale,
                             float(sampler["guidance_grad_clip"]), generator)
        images.append(batch.clamp(-1, 1).add(1).mul(127.5).round().byte().cpu().numpy())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as handle:
        np.savez(handle, images=np.concatenate(images),
                 labels=np.full(args.count, args.class_id, dtype=np.int64))


if __name__ == "__main__":
    main()
