"""Train one arm of the frozen 10.2M CIFAR fresh-10 confirmation."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
from pathlib import Path

import diffusers
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from diffusers import DDPMScheduler
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from train_helpers import model_config
from train_helpers import (
    CHECKPOINT_SCHEMA,
    canonical_sha256,
    time_bin_for_update,
    time_bin_ranges,
)
from fresh10_protocol import (
    ARM_SPECS,
    ARMS,
    TRAIN_ARMS,
    VALIDATION_EPOCHS,
    load_protocol,
    seed_spec,
    sha256_file,
)
from base_config import (
    EXPECTED_PARAMETER_COUNT,
    load_protocol as load_parent_protocol,
    verify_data,
    verify_generator,
)
from train_helpers import lr_for_update
from td_objectives import semi_gradient_forward_kl, update_ema_
from train_helpers import (
    class_balanced_indices,
    gradient_geometry,
    load_split_and_dataset,
    state_dict_sha256,
    tensor_sha256,
    vector_gradients,
)
from td_objectives import direct_one_hot_boundary_loss, sample_boundary_state, sample_markov_skip_pair
from scheduler_fingerprint import scheduler_fingerprint
from train_helpers import ece
from model_factory import build_guidance_model
from utils import get_device, seed_everything


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class IndexedSubset(Dataset):
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = [int(value) for value in indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        source_index = self.indices[position]
        image, label = self.dataset[source_index]
        return image, label, source_index


def module_state_cpu(module):
    return {name: value.detach().cpu().clone() for name, value in module.state_dict().items()}


def tree_cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: tree_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [tree_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(tree_cpu(item) for item in value)
    return value


def copy_module_(target, source):
    target.load_state_dict(source.state_dict(), strict=True)


def finite_module(module):
    return all(torch.isfinite(value).all().item() for value in module.state_dict().values())


def compose_training_loss(arm, noisy_ce, boundary_brier, td_kl):
    """Return the exact pre-frozen five-arm objective."""
    try:
        spec = ARM_SPECS[arm]
    except KeyError as error:
        raise ValueError(f"unknown training arm: {arm}") from error
    return (
        float(spec["noisy_ce_weight"]) * noisy_ce
        + float(spec["boundary_brier_weight"]) * boundary_brier
        + float(spec["td_weight"]) * td_kl
    )


def append_csv(path, row):
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def write_json_exclusive(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def capture_rng():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda_all": [item.cpu().clone() for item in torch.cuda.get_rng_state_all()],
    }


def validation_bank(protocol, split, dataset, targets, scheduler):
    spec = protocol["validation_bank"]
    selected = class_balanced_indices(
        split["validation_indices"], targets, int(spec["examples_per_class"])
    )
    clean = torch.stack([dataset[index][0] for index in selected])
    labels = torch.tensor([targets[index] for index in selected], dtype=torch.long)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(protocol["data"]["validation_seed"]))
    bins = []
    for left, right in time_bin_ranges(
        protocol["training"]["num_train_timesteps"],
        protocol["training"]["gap"],
        spec["logsnr_bins"],
    ):
        physical = torch.randint(left, right + 1, (len(selected),), generator=generator)
        noise = torch.randn(clean.shape, generator=generator, dtype=clean.dtype)
        bins.append({"left": left, "right": right, "physical": physical, "noise": noise})
    identity = {
        "source_indices": selected,
        "labels": labels.tolist(),
        "bins": [
            {
                "left": row["left"],
                "right": row["right"],
                "physical_sha256": tensor_sha256(row["physical"]),
                "noise_sha256": tensor_sha256(row["noise"]),
            }
            for row in bins
        ],
        "scheduler": scheduler_fingerprint(scheduler),
    }
    return clean, labels, bins, canonical_sha256(identity), identity


@torch.no_grad()
def probability_metrics(model, images, model_times, labels, device, batch_size):
    probabilities = []
    for start in range(0, len(labels), batch_size):
        stop = min(start + batch_size, len(labels))
        logits = model(
            images[start:stop].to(device),
            model_times[start:stop].to(device),
        )
        probabilities.append(torch.softmax(logits.float(), dim=-1).cpu())
    probability = torch.cat(probabilities)
    label_index = labels[:, None]
    nll = -probability.gather(1, label_index).clamp_min(1e-12).log().mean()
    one_hot = F.one_hot(labels, num_classes=10).float()
    brier = (probability - one_hot).square().sum(-1).mean()
    top1 = (probability.argmax(-1) == labels).float().mean()
    return {
        "nll": float(nll),
        "brier": float(brier),
        "ece": float(ece(probability, labels, bins=15)),
        "top1": float(top1),
    }


@torch.no_grad()
def evaluate_validation(model, clean, labels, bins, scheduler, device, batch_size):
    model.eval()
    clean_times = torch.zeros(len(labels), dtype=torch.long)
    clean_metrics = probability_metrics(model, clean, clean_times, labels, device, batch_size)
    noisy_rows = []
    for row in bins:
        physical = row["physical"]
        model_time = physical - 1
        noisy = scheduler.add_noise(
            clean.to(device),
            row["noise"].to(device),
            model_time.to(device),
        ).cpu()
        noisy_rows.append(
            probability_metrics(model, noisy, model_time, labels, device, batch_size)
        )
    noisy = {
        key: float(np.mean([row[key] for row in noisy_rows]))
        for key in ("nll", "brier", "ece", "top1")
    }
    return {
        "clean_nll": clean_metrics["nll"],
        "clean_brier": clean_metrics["brier"],
        "clean_ece": clean_metrics["ece"],
        "clean_top1": clean_metrics["top1"],
        "noisy_nll": noisy["nll"],
        "noisy_brier": noisy["brier"],
        "noisy_ece": noisy["ece"],
        "noisy_top1": noisy["top1"],
        "noisy_by_time_bin": noisy_rows,
    }


def role_models(arm, online, decay):
    deployment_ema = copy.deepcopy(online).eval()
    bootstrap_teacher = None
    for model in (deployment_ema, bootstrap_teacher):
        if model is not None:
            for parameter in model.parameters():
                parameter.requires_grad_(False)
    return deployment_ema, bootstrap_teacher


def save_checkpoint(
    path,
    *,
    protocol_sha,
    manifest_sha,
    run_kind,
    arm,
    seeds,
    epoch,
    global_step,
    initial_hash,
    online,
    deployment_ema,
    bootstrap_teacher,
    validation,
    train_history,
    coordinate_sha,
    td_coordinate_sha,
    scheduler_value,
    optimizer=None,
    base_generator=None,
    td_generator=None,
    order_generator=None,
    hard_copy_count=0,
    runtime=None,
):
    online_hash = state_dict_sha256(online)
    deployment_hash = state_dict_sha256(deployment_ema)
    teacher_hash = None if bootstrap_teacher is None else state_dict_sha256(bootstrap_teacher)
    payload = {
        "schema_version": CHECKPOINT_SCHEMA,
        "scientific_status": "fresh10_confirmation_pre_quality_outcome",
        "run_kind": run_kind,
        "arm": arm,
        "arm_objective": ARM_SPECS[arm],
        "model_seed": int(seeds["model_seed"]),
        "data_order_seed": int(seeds["data_order_seed"]),
        "base_pair_seed": int(seeds["base_pair_seed"]),
        "td_pair_seed": int(seeds["td_pair_seed"]),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "protocol_sha256": protocol_sha,
        "source_manifest_sha256": manifest_sha,
        "initial_state_sha256": initial_hash,
        "online_state_sha256": online_hash,
        "deployment_ema_state_sha256": deployment_hash,
        "bootstrap_teacher_state_sha256": teacher_hash,
        "online_state_dict": module_state_cpu(online),
        "deployment_ema_state_dict": module_state_cpu(deployment_ema),
        "bootstrap_teacher_state_dict": (
            None if bootstrap_teacher is None else module_state_cpu(bootstrap_teacher)
        ),
        "validation": validation,
        "train_history": list(train_history),
        "uniform_base_coordinate_sha256": coordinate_sha,
        "td_coordinate_sha256": td_coordinate_sha,
        "hard_copy_count": int(hard_copy_count),
        "scheduler": scheduler_value,
        "runtime": runtime,
        "quality_metrics_loaded": False,
    }
    if optimizer is not None:
        payload.update({
            "optimizer_state_dict": tree_cpu(optimizer.state_dict()),
            "global_rng_state": capture_rng(),
            "base_pair_generator_state": base_generator.get_state().cpu().clone(),
            "td_pair_generator_state": td_generator.get_state().cpu().clone(),
            "data_order_generator_state": order_generator.get_state().cpu().clone(),
        })
    with path.open("xb") as handle:
        torch.save(payload, handle)


def train(args):
    project = args.project_root.resolve()
    protocol_path = args.protocol.resolve()
    protocol = load_protocol(protocol_path)
    protocol_sha = sha256_file(protocol_path)
    manifest_sha = None
    if args.arm not in TRAIN_ARMS:
        raise ValueError("unknown arm")
    if args.test_only:
        print(json.dumps({
            "status": "fresh10_confirmation_trainer_valid",
            "comparison_arms": list(ARMS),
            "train_arms": list(TRAIN_ARMS),
            "time_bins": [list(row) for row in time_bin_ranges()],
            "training_started": False,
        }, sort_keys=True))
        return None
    if args.out_root is None or args.data_root is None:
        raise ValueError("out-root and data-root are required")

    parent = load_parent_protocol(project / protocol["parent"]["protocol_path"])
    verify_data(parent, args.data_root)
    split_path = project / protocol["data"]["split_manifest"]
    if sha256_file(split_path) != protocol["data"]["split_manifest_sha256"]:
        raise RuntimeError("CIFAR split manifest mismatch")
    split, dataset, targets = load_split_and_dataset(args.data_root, split_path)
    seeds = seed_spec(protocol, args.seed_slot)
    seed_everything(int(seeds["model_seed"]))
    device = torch.device(get_device())
    if device.type != "cuda" or torch.cuda.device_count() != 1:
        raise RuntimeError("training requires exactly one visible CUDA device")
    online = build_guidance_model(model_config(parent)).to(device)
    if sum(value.numel() for value in online.parameters()) != EXPECTED_PARAMETER_COUNT:
        raise RuntimeError("ADM parameter count changed")
    initial_hash = state_dict_sha256(online)
    if seeds.get("expected_initial_state_sha256") is not None and initial_hash != seeds["expected_initial_state_sha256"]:
        raise RuntimeError("initial state differs from frozen development seed")
    deployment_ema, bootstrap_teacher = role_models(
        args.arm, online, protocol["training"]["deployment_ema_decay"]
    )
    deployment_ema.to(device)
    if bootstrap_teacher is not None:
        bootstrap_teacher.to(device)

    scheduler = DDPMScheduler.from_pretrained(verify_generator(parent, scheduler_only=True))
    scheduler_value = scheduler_fingerprint(scheduler)
    clean_val, labels_val, val_bins, val_bank_sha, val_identity = validation_bank(
        protocol, split, dataset, targets, scheduler
    )
    run_dir = args.out_root.resolve() / f"seed_{seeds['model_seed']}" / args.arm
    if run_dir.exists():
        raise FileExistsError(f"refusing to overwrite large trajectory: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=False)
    write_json_exclusive(run_dir / "VALIDATION_BANK.json", {
        "sha256": val_bank_sha,
        "identity": val_identity,
        "quality_metrics_loaded": False,
    })

    order_generator = torch.Generator(device="cpu")
    order_generator.manual_seed(int(seeds["data_order_seed"]))
    base_generator = torch.Generator(device=device)
    base_generator.manual_seed(int(seeds["base_pair_seed"]))
    td_generator = torch.Generator(device=device)
    td_generator.manual_seed(int(seeds["td_pair_seed"]))
    loader = DataLoader(
        IndexedSubset(dataset, split["train_indices"]),
        batch_size=int(protocol["training"]["batch_size"]),
        shuffle=True,
        generator=order_generator,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    if len(loader) != int(protocol["training"]["updates_per_epoch"]):
        raise RuntimeError("updates per epoch changed")
    max_epochs = int(protocol["training"]["smoke_epochs"] if args.run_kind == "smoke" else protocol["training"]["max_epochs"])
    total_updates = max_epochs * len(loader)
    causal_bins = int(protocol["training"]["time_causal"]["bins"])
    if total_updates % causal_bins:
        raise RuntimeError("run update budget does not split over time-causal bins")
    validation_epochs = (
        tuple(protocol["validation"]["smoke_epochs"])
        if args.run_kind == "smoke"
        else VALIDATION_EPOCHS
    )
    parameters = list(online.parameters())
    optimizer = torch.optim.AdamW(
        parameters,
        lr=float(protocol["training"]["lr"]),
        weight_decay=float(protocol["training"]["weight_decay"]),
    )
    base_coordinate = hashlib.sha256(b"cifar-deep-earlystop-uniform-base-v1")
    td_coordinate = hashlib.sha256(b"cifar-deep-earlystop-td-v1")
    history = []
    validation_history = []
    hard_copy_count = 0
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats(device)

    def validate_and_save(epoch, final=False):
        online_metrics = evaluate_validation(
            online, clean_val, labels_val, val_bins, scheduler, device, args.eval_batch_size
        )
        deployment_metrics = evaluate_validation(
            deployment_ema, clean_val, labels_val, val_bins, scheduler, device, args.eval_batch_size
        )
        row = {
            "epoch": int(epoch),
            "global_step": int(epoch * len(loader)),
            "validation_bank_sha256": val_bank_sha,
            "online": online_metrics,
            "deployment_ema": deployment_metrics,
            "bootstrap_teacher_state_sha256": (
                None if bootstrap_teacher is None else state_dict_sha256(bootstrap_teacher)
            ),
        }
        validation_history.append(row)
        write_json_exclusive(run_dir / f"validation_epoch_{epoch:03d}.json", row)
        flattened = {"epoch": epoch, **{
            key: online_metrics[key]
            for key in ("clean_nll", "clean_brier", "clean_ece", "clean_top1", "noisy_nll", "noisy_brier", "noisy_ece", "noisy_top1")
        }}
        append_csv(run_dir / "validation_online.csv", flattened)
        should_save = (
            args.run_kind == "smoke"
            or epoch in set(map(int, protocol["training"]["fixed_generation_epochs"]))
        )
        if should_save:
            save_checkpoint(
                run_dir / f"epoch_{epoch:03d}.pt",
                protocol_sha=protocol_sha,
                manifest_sha=manifest_sha,
                run_kind=args.run_kind,
                arm=args.arm,
                seeds=seeds,
                epoch=epoch,
                global_step=epoch * len(loader),
                initial_hash=initial_hash,
                online=online,
                deployment_ema=deployment_ema,
                bootstrap_teacher=bootstrap_teacher,
                validation=row,
                train_history=history,
                coordinate_sha=base_coordinate.hexdigest(),
                td_coordinate_sha=td_coordinate.hexdigest(),
                scheduler_value=scheduler_value,
                optimizer=optimizer if final else None,
                base_generator=base_generator,
                td_generator=td_generator,
                order_generator=order_generator,
                hard_copy_count=hard_copy_count,
                runtime={
                    "python": platform.python_version(),
                    "torch": torch.__version__,
                    "torchvision": torchvision.__version__,
                    "diffusers": diffusers.__version__,
                    "device": torch.cuda.get_device_name(0),
                    "elapsed_seconds": time.monotonic() - started,
                    "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device),
                },
            )
        return row

    validate_and_save(0)
    global_step = 0
    for epoch in range(1, max_epochs + 1):
        online.train()
        sums = {key: 0.0 for key in ("total_loss", "noisy_ce", "boundary_brier", "td_kl", "accuracy")}
        count = 0
        pressure = None
        iterator = tqdm(loader, desc=f"large earlystop {args.arm} epoch {epoch}")
        for batch_index, (clean, labels, source_indices) in enumerate(iterator):
            clean = clean.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            batch_size = len(labels)
            total_steps = int(protocol["training"]["num_train_timesteps"])
            gap = int(protocol["training"]["gap"])
            physical_base = torch.randint(
                gap + 1, total_steps + 1, (batch_size,),
                generator=base_generator, device=device,
            )
            previous_noise = torch.randn(clean.shape, generator=base_generator, device=device, dtype=clean.dtype)
            increment_noise = torch.randn(clean.shape, generator=base_generator, device=device, dtype=clean.dtype)
            base_pair = sample_markov_skip_pair(
                scheduler, clean, physical_base, gap=gap,
                previous_noise=previous_noise, increment_noise=increment_noise,
            )
            current_logits = online(base_pair.x_current, base_pair.model_current)
            physical_boundary = torch.randint(1, gap + 1, (batch_size,), generator=base_generator, device=device)
            boundary_noise = torch.randn(clean.shape, generator=base_generator, device=device, dtype=clean.dtype)
            boundary_images, boundary_times = sample_boundary_state(
                scheduler, clean, physical_boundary, noise=boundary_noise
            )
            boundary_logits = online(boundary_images, boundary_times)
            internal_fraction = (total_steps - gap) / total_steps
            boundary_fraction = gap / total_steps
            noisy_ce = (
                internal_fraction * F.cross_entropy(current_logits.float(), labels)
                + boundary_fraction * F.cross_entropy(boundary_logits.float(), labels)
            )
            boundary_brier = direct_one_hot_boundary_loss(boundary_logits, labels).loss
            base_loss = noisy_ce + boundary_brier

            td_kl = torch.zeros((), device=device)
            td_pair = base_pair
            if float(ARM_SPECS[args.arm]["td_weight"]) > 0:
                cleaner_logits = online(base_pair.x_previous, base_pair.model_previous).detach()
                td_kl = semi_gradient_forward_kl(current_logits, cleaner_logits).loss
            applied = float(ARM_SPECS[args.arm]["td_weight"]) > 0
            # Direct loss terms remain evaluated for all arms so coordinates and
            # diagnostics stay paired. Pure TD deliberately excludes noisy CE.
            total_loss = compose_training_loss(
                args.arm,
                noisy_ce,
                boundary_brier,
                td_kl,
            )

            if batch_index == 0 and applied:
                base_grad = vector_gradients(base_loss, parameters)
                td_grad = vector_gradients(td_kl, parameters)
                geometry = gradient_geometry(base_grad, td_grad)
                applied_anchor = (
                    float(ARM_SPECS[args.arm]["noisy_ce_weight"]) * noisy_ce
                    + float(ARM_SPECS[args.arm]["boundary_brier_weight"]) * boundary_brier
                )
                anchor_grad = vector_gradients(applied_anchor, parameters)
                anchor_geometry = gradient_geometry(anchor_grad, td_grad)
                pressure = {
                    "base_gradient_norm": float(geometry["left_norm"]),
                    "td_gradient_norm": float(geometry["right_norm"]),
                    "base_td_gradient_cosine": float(geometry["cosine"]),
                    "applied_td_base_ratio": float(ARM_SPECS[args.arm]["td_weight"]) * float(geometry["right_norm"]) / max(float(geometry["left_norm"]), 1e-30),
                    "applied_anchor_gradient_norm": float(anchor_geometry["left_norm"]),
                    "applied_anchor_td_gradient_cosine": float(anchor_geometry["cosine"]),
                    "applied_td_anchor_ratio": float(ARM_SPECS[args.arm]["td_weight"]) * float(anchor_geometry["right_norm"]) / max(float(anchor_geometry["left_norm"]), 1e-30),
                }
            elif batch_index == 0:
                pressure = {
                    "base_gradient_norm": None,
                    "td_gradient_norm": None,
                    "base_td_gradient_cosine": None,
                    "applied_td_base_ratio": 0.0,
                    "applied_anchor_gradient_norm": None,
                    "applied_anchor_td_gradient_cosine": None,
                    "applied_td_anchor_ratio": 0.0,
                }

            lr = lr_for_update(
                global_step + 1,
                updates_per_epoch=len(loader),
                schedule_horizon_epochs=int(protocol["training"]["schedule_horizon_epochs"]),
                warmup_epochs=int(protocol["training"]["warmup_epochs"]),
                peak_lr=float(protocol["training"]["lr"]),
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, float(protocol["training"]["grad_clip"]))
            if not math.isfinite(float(total_loss.detach())) or not math.isfinite(float(grad_norm)):
                raise RuntimeError("nonfinite large early-stop training")
            optimizer.step()
            update_ema_(deployment_ema, online, float(protocol["training"]["deployment_ema_decay"]))
            global_step += 1

            base_coordinate.update(source_indices.numpy().tobytes())
            base_coordinate.update(physical_base.detach().cpu().numpy().tobytes())
            base_coordinate.update(physical_boundary.detach().cpu().numpy().tobytes())
            # Single-network SGTD uses the same current/cleaner Markov bridge as
            # the supervised arms; there is deliberately no second TD pair bank.
            td_coordinate.update(source_indices.numpy().tobytes())
            td_coordinate.update(physical_base.detach().cpu().numpy().tobytes())
            with torch.no_grad():
                accuracy = (current_logits.argmax(-1) == labels).float().mean()
            values = {
                "total_loss": float(total_loss.detach()),
                "noisy_ce": float(noisy_ce.detach()),
                "boundary_brier": float(boundary_brier.detach()),
                "td_kl": float(td_kl.detach()),
                "accuracy": float(accuracy),
            }
            for key, value in values.items():
                sums[key] += value * batch_size
            count += batch_size
            iterator.set_postfix(loss=f"{values['total_loss']:.4f}")
        if count != len(split["train_indices"]) or pressure is None:
            raise RuntimeError("training epoch is incomplete")
        row = {key: value / count for key, value in sums.items()}
        row.update({"epoch": epoch, "global_step": global_step, "learning_rate": optimizer.param_groups[0]["lr"], **pressure})
        history.append(row)
        append_csv(run_dir / "train_log.csv", row)
        print(json.dumps(row, sort_keys=True))
        if epoch in validation_epochs:
            validate_and_save(epoch, final=epoch == max_epochs)

    if global_step != total_updates:
        raise RuntimeError("training update budget changed")
    if not finite_module(online) or not finite_module(deployment_ema):
        raise RuntimeError("nonfinite final model")
    guidance_path = run_dir / f"guidance_{max_epochs:03d}.pt"
    with guidance_path.open("xb") as handle:
        torch.save({
            "schema_version": "td_cifar10_guidance_v1",
            "online_state_dict": module_state_cpu(online),
            "online_state_sha256": state_dict_sha256(online),
            "noise_schedule_sha256": scheduler_value["alphas_cumprod"]["sha256_float64"],
        }, handle)
    summary = {
        "schema_version": "cifar_large_pure_td_fresh10_training_cell_v1",
        "status": "completed",
        "run_kind": args.run_kind,
        "arm": args.arm,
        "arm_objective": ARM_SPECS[args.arm],
        "model_seed": seeds["model_seed"],
        "protocol_sha256": protocol_sha,
        "source_manifest_sha256": manifest_sha,
        "validation_bank_sha256": val_bank_sha,
        "initial_state_sha256": initial_hash,
        "final_checkpoint": f"epoch_{max_epochs:03d}.pt",
        "guidance_checkpoint": guidance_path.name,
        "final_checkpoint_sha256": sha256_file(run_dir / f"epoch_{max_epochs:03d}.pt"),
        "validation_epochs": list(validation_epochs),
        "validation_checks": len(validation_history),
        "global_step": global_step,
        "hard_copy_count": hard_copy_count,
        "uniform_base_coordinate_sha256": base_coordinate.hexdigest(),
        "td_coordinate_sha256": td_coordinate.hexdigest(),
        "base_pair_generator_final_state_sha256": tensor_sha256(base_generator.get_state()),
        "td_pair_generator_final_state_sha256": tensor_sha256(td_generator.get_state()),
        "data_order_generator_final_state_sha256": tensor_sha256(order_generator.get_state()),
        "allocation_identity": {"device": torch.cuda.get_device_name(0)},
        "runtime_seconds": time.monotonic() - started,
        "device": torch.cuda.get_device_name(0),
        "quality_metrics_loaded": False,
    }
    write_json_exclusive(run_dir / "SUMMARY.json", summary)
    write_json_exclusive(run_dir / "COMPLETE.json", summary)
    return run_dir


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--protocol", type=Path, default=PROJECT_ROOT / "configs" / "fresh10.json")
    parser.add_argument("--data-root", type=Path, default=os.environ.get("CIFAR10_DATA_DIR"),
                        help="torchvision CIFAR-10 root containing cifar-10-batches-py/")
    parser.add_argument("--out-root", type=Path)
    parser.add_argument("--seed-slot", type=int, choices=range(10), required=True)
    parser.add_argument("--arm", choices=TRAIN_ARMS, required=True)
    parser.add_argument("--run-kind", choices=("smoke", "confirmation"), required=True)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=100)
    parser.add_argument("--test-only", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
