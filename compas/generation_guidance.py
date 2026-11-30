"""Sample graph-of-rings coordinates using one trained COMPAS guidance model."""

import argparse
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn.functional import softplus

from data.aromatic_dataloader import create_data_loaders
from models_edm import get_model
from sampling_edm import sample_guidance
from train_guidance_model import get_cond_predictor_model
from utils.helpers import get_cond_predictor_args, get_edm_args, switch_grad_off


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edm-run", type=Path, required=True)
    parser.add_argument("--guidance-run", type=Path, required=True)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not math.isfinite(args.scale) or args.scale < 0:
        parser.error("--scale must be finite and nonnegative")
    if args.count < 1:
        parser.error("--count must be positive")
    if args.output.suffix != ".npz" or args.output.exists():
        parser.error("--output must be a new .npz file")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    edm_args = get_edm_args(str(args.edm_run))
    pred_args = get_cond_predictor_args(str(args.guidance_run))
    if (pred_args.reg_type not in {"scalar_expr", "td"} or pred_args.dataset != "cata"
            or edm_args.dataset != "cata" or pred_args.split != edm_args.split):
        parser.error("guidance and EDM checkpoints must use the same COMPAS split")
    train, _, _, _, features = create_data_loaders(pred_args)
    model, _, _ = get_model(edm_args, train, in_node_nf=features)
    predictor = get_cond_predictor_model(pred_args, train.dataset, features)
    switch_grad_off([model, predictor])

    def energy(x, node_mask, edge_mask, time):
        prediction, _ = predictor(x, node_mask, edge_mask, time)
        return -torch.log(softplus(prediction[:, 0]) + 1e-6)

    counts = torch.full((args.count,), 11, dtype=torch.long)
    positions, categories, node_mask, _ = sample_guidance(
        edm_args, model, energy, counts, scale=args.scale
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        np.savez(output, positions=positions.detach().cpu().numpy(),
                 categories=categories.detach().cpu().numpy(), node_mask=node_mask.cpu().numpy())


if __name__ == "__main__":
    main()
