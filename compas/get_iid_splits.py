#!/usr/bin/env python3
"""Download COMPAS-1x (optional) and build an IID train/val/test index.

Unlike ``get_cluster_splits.ipynb``, this script does **not** need ErG fingerprints,
Tanimoto matrices, or spectral clustering. From ``materials/`` it can:

1. Download ``COMPAS-1x.csv`` and ``COMPAS-1x-xyzs.tar.gz`` from the COMPAS GitLab
   snapshot used by this repo (skipped if already present),
2. Extract XYZ geometries to ``data/datasets/pahs-cata-34072-xyz/``,
3. Drop benzene (``n_rings == 1``),
4. Randomly partition the 11-ring molecules into train/val/test,
5. Label molecules with fewer than 11 rings as ``-1``,
6. Write a pickle at ``data/datasets/COMPAS-1x_reduced.csv`` (pickle despite the
   ``.csv`` suffix — this is what ``aromatic_dataloader.get_paths`` expects).

Split codes (same convention as the original notebook / dataloader):

- ``0`` train, ``1`` validation, ``2`` test, ``-1`` held out (< 11 rings, or leftover)

Default train/val/test sizes match the cluster-split counts from the original
``get_cluster_splits.ipynb`` run (16_973 / 3_883 / 4_538), so IID and OOD
experiments use the same number of molecules per fold.

Examples (from ``materials/``)::

    # One-shot: download (if needed) + write IID index
    python get_iid_splits.py

    # Reproduces the historical notebook shuffle-all labeling
    python get_iid_splits.py --legacy-all-molecules

    # Skip network; fail if raw files are missing
    python get_iid_splits.py --skip-download
"""

from __future__ import annotations

import argparse
import random
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

# Counts from the original cluster_split in get_cluster_splits.ipynb / current
# COMPAS-1x_reduced.csv (11-ring molecules only).
DEFAULT_N_TRAIN = 16973
DEFAULT_N_VAL = 3883
DEFAULT_N_TEST = 4538

DEFAULT_DATA_DIR = Path("data/datasets")
DEFAULT_CSV_NAME = "COMPAS-1x.csv"
DEFAULT_XYZ_TAR_NAME = "COMPAS-1x-xyzs.tar.gz"
DEFAULT_XYZ_DIR_NAME = "pahs-cata-34072-xyz"

# Pinned COMPAS-1 commit (same URLs as data/datasets/get_data.sh).
COMPAS_CSV_URL = (
    "https://gitlab.com/porannegroup/compas/-/raw/"
    "8711ad49cd3bd835576b096eba227b9236f0cdff/COMPAS-1/COMPAS-1x.csv?"
)
COMPAS_XYZ_TAR_URL = (
    "https://gitlab.com/porannegroup/compas/-/raw/"
    "8711ad49cd3bd835576b096eba227b9236f0cdff/COMPAS-1/COMPAS-1x-xyzs.tar.gz?"
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory for COMPAS CSV, XYZ archive, and extracted geometries.",
    )
    p.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Raw COMPAS CSV or reduced pickle (default: <data-dir>/COMPAS-1x.csv).",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output pickle path (default: <data-dir>/COMPAS-1x_reduced.csv).",
    )
    p.add_argument(
        "--skip-download",
        action="store_true",
        help="Do not download/extract; require COMPAS CSV (and XYZ dir for a full setup) to exist.",
    )
    p.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download COMPAS CSV and XYZ archive even if they already exist.",
    )
    p.add_argument("--seed", type=int, default=0, help="RNG seed (notebook used random.seed(0)).")
    p.add_argument("--train-size", type=int, default=DEFAULT_N_TRAIN)
    p.add_argument("--val-size", type=int, default=DEFAULT_N_VAL)
    p.add_argument("--test-size", type=int, default=DEFAULT_N_TEST)
    p.add_argument(
        "--match-cluster-sizes",
        action="store_true",
        help="If input already has cluster_split, use its 0/1/2 counts for the IID fold sizes.",
    )
    p.add_argument(
        "--legacy-all-molecules",
        action="store_true",
        help=(
            "Reproduce the original notebook bug: shuffle *all* molecules (any ring count) "
            "when assigning train/val/test. Prefer the default (11-ring only) for new runs."
        ),
    )
    p.add_argument(
        "--keep-cluster-split",
        action="store_true",
        help="Preserve an existing cluster_split column from the input pickle (default: set all to -1).",
    )
    return p.parse_args()


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}\n  -> {dest}")

    def _report(block_num: int, block_size: int, total_size: int) -> None:
        if total_size <= 0:
            return
        done = min(block_num * block_size, total_size)
        pct = 100.0 * done / total_size
        mb = done / (1024 * 1024)
        total_mb = total_size / (1024 * 1024)
        print(f"\r  {mb:.1f}/{total_mb:.1f} MiB ({pct:5.1f}%)", end="", flush=True)

    urllib.request.urlretrieve(url, dest, reporthook=_report)
    print()


def ensure_compas_raw(
    data_dir: Path,
    *,
    skip_download: bool,
    force_download: bool,
) -> Path:
    """Ensure COMPAS CSV and XYZ directory exist; return path to the CSV."""
    csv_path = data_dir / DEFAULT_CSV_NAME
    xyz_tar = data_dir / DEFAULT_XYZ_TAR_NAME
    xyz_dir = data_dir / DEFAULT_XYZ_DIR_NAME

    need_csv = force_download or not csv_path.is_file()
    need_tar = force_download or not xyz_tar.is_file()
    need_xyz = force_download or not xyz_dir.is_dir()

    if skip_download:
        if not csv_path.is_file():
            raise FileNotFoundError(
                f"Missing {csv_path.resolve()}. Re-run without --skip-download, "
                "or place COMPAS-1x.csv there yourself."
            )
        if not xyz_dir.is_dir():
            print(
                f"Warning: XYZ directory missing at {xyz_dir} "
                "(training will fail until geometries are present)."
            )
        return csv_path

    if need_csv:
        _download(COMPAS_CSV_URL, csv_path)
    else:
        print(f"Using existing CSV: {csv_path}")

    if need_tar:
        _download(COMPAS_XYZ_TAR_URL, xyz_tar)
    else:
        print(f"Using existing XYZ archive: {xyz_tar}")

    if need_xyz or force_download:
        print(f"Extracting {xyz_tar} -> {data_dir}")
        with tarfile.open(xyz_tar, "r:gz") as tf:
            tf.extractall(path=data_dir, filter="data")
        if not xyz_dir.is_dir():
            raise RuntimeError(
                f"Expected {xyz_dir} after extracting {xyz_tar.name}; "
                "archive layout may have changed."
            )
        n_files = sum(1 for _ in xyz_dir.iterdir())
        print(f"XYZ directory ready: {xyz_dir} ({n_files} entries)")
    else:
        print(f"Using existing XYZ directory: {xyz_dir}")

    return csv_path


def load_table(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Input not found: {path.resolve()}")
    # Reduced file is a pickle saved with a .csv suffix; raw COMPAS is a true CSV.
    try:
        df = pd.read_pickle(path)
        print(f"Loaded pickle: {path} ({len(df)} rows)")
        return df
    except Exception:
        df = pd.read_csv(path)
        print(f"Loaded CSV: {path} ({len(df)} rows)")
        return df


def assign_iid_split(
    data: pd.DataFrame,
    *,
    n_train: int,
    n_val: int,
    n_test: int,
    seed: int,
    legacy_all_molecules: bool,
) -> np.ndarray:
    rng = random.Random(seed)
    n_needed = n_train + n_val + n_test
    split = np.full(len(data), -1, dtype=np.int64)

    if legacy_all_molecules:
        # Original get_cluster_splits.ipynb cell: shuffle every row index.
        order = list(range(len(data)))
        rng.shuffle(order)
        if n_needed > len(order):
            raise ValueError(f"Need {n_needed} molecules but only have {len(order)}")
        split[order[:n_train]] = 0
        split[order[n_train : n_train + n_val]] = 1
        split[order[n_train + n_val : n_needed]] = 2
        return split

    # Intended IID protocol: only partition 11-ring molecules; <11 rings stay -1.
    eleven = np.flatnonzero((data["n_rings"] == 11).to_numpy())
    if n_needed > len(eleven):
        raise ValueError(
            f"Need {n_needed} eleven-ring molecules for train/val/test "
            f"but only found {len(eleven)}"
        )
    order = eleven.tolist()
    rng.shuffle(order)
    split[order[:n_train]] = 0
    split[order[n_train : n_train + n_val]] = 1
    split[order[n_train + n_val : n_needed]] = 2
    return split


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir
    input_path = args.input if args.input is not None else data_dir / DEFAULT_CSV_NAME
    output_path = (
        args.output if args.output is not None else data_dir / "COMPAS-1x_reduced.csv"
    )

    # If the user points --input at an existing reduced pickle, don't re-download
    # unless they also asked for --force-download.
    refreshing_pickle = False
    if input_path.is_file():
        try:
            pd.read_pickle(input_path)
            refreshing_pickle = True
        except Exception:
            refreshing_pickle = False

    if refreshing_pickle and not args.force_download:
        print(f"Refreshing splits from existing table: {input_path}")
    else:
        default_csv = ensure_compas_raw(
            data_dir,
            skip_download=args.skip_download,
            force_download=args.force_download,
        )
        if args.input is None:
            input_path = default_csv

    data = load_table(input_path)

    if "n_rings" not in data.columns:
        raise KeyError("Expected column 'n_rings' in the input table")

    before = len(data)
    data = data[data["n_rings"] > 1].copy().reset_index(drop=True)
    print(f"Dropped benzene / n_rings<=1: {before} -> {len(data)}")

    n_train, n_val, n_test = args.train_size, args.val_size, args.test_size
    if args.match_cluster_sizes:
        if "cluster_split" not in data.columns:
            raise KeyError("--match-cluster-sizes requires a cluster_split column in the input")
        n_train = int((data["cluster_split"] == 0).sum())
        n_val = int((data["cluster_split"] == 1).sum())
        n_test = int((data["cluster_split"] == 2).sum())
        print(f"Matched cluster_split sizes: train={n_train} val={n_val} test={n_test}")

    if args.keep_cluster_split and "cluster_split" in data.columns:
        print("Keeping existing cluster_split column")
    else:
        data["cluster_split"] = -1
        if not args.keep_cluster_split:
            print("Set cluster_split = -1 for all rows (IID-only index file)")

    data["random_split"] = assign_iid_split(
        data,
        n_train=n_train,
        n_val=n_val,
        n_test=n_test,
        seed=args.seed,
        legacy_all_molecules=args.legacy_all_molecules,
    )

    print("\nrandom_split value counts:")
    print(data["random_split"].value_counts().sort_index().to_string())
    print("\nn_rings by random_split label:")
    for lab in sorted(data["random_split"].unique()):
        rings = sorted(data.loc[data["random_split"] == lab, "n_rings"].unique().tolist())
        n = int((data["random_split"] == lab).sum())
        print(f"  {lab:>2}: n={n:<6} rings={rings}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_pickle(output_path)
    print(f"\nWrote {output_path.resolve()}")
    print("Point training/generation at this file via get_paths (dataset=cata).")


if __name__ == "__main__":
    main()
