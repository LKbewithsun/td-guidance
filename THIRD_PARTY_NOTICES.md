# Third-party notices

Code written for this project is released under the MIT License (`LICENSE`).
The following third-party components are included in, or used by, this
repository. Their original licenses apply to those components.

## Included in this repository

| Component | Location | License | Notes |
|---|---|---|---|
| OpenAI guided-diffusion (`EncoderUNetModel` and helpers) | `cifar10/src/vendor_guided_diffusion/` | MIT, Copyright (c) 2021 OpenAI | `unet.py`, `nn.py`, `fp16_util.py`, `logger.py` from https://github.com/openai/guided-diffusion; license text in that folder. |
| Context-guided diffusion materials code base | `compas/` | BSD 3-Clause, Copyright (c) 2024 Leo Klarner | Base repository for the COMPAS experiment (https://github.com/leojklarner/context-guided-diffusion); license text in `compas/LICENSE`. Our TD-guidance arm and the reproduction scripts were added on top of it. |
| GaUDI (guided diffusion for polycyclic aromatic systems) | `compas/` (`data/`, `utils/`, `models_edm.py`, `sampling_edm.py`, `train_edm.py`, ...) | MIT, Copyright (c) 2023 Tomer Weiss, Luca Cosmo, Eduardo Mayo Yanes, Sabyasachi Chakraborty, Alex M. Bronstein, Renana Gershoni-Poranne | Weiss et al., Nat. Comput. Sci. 3, 873-882 (2023), https://gitlab.com/porannegroup/gaudi; license text in `compas/LICENSE-GaUDI`. |
| E(3)-equivariant diffusion model (EDM) / EGNN | `compas/edm/` | MIT | Portions of the code by Emiel Hoogeboom, Victor Garcia Satorras and Clement Vignac, https://github.com/ehoogeboom/e3_diffusion_for_molecules (see `compas/edm/README.md`). |
| xyz2mol | `compas/data/xyz2mol.py` | MIT (upstream) | Distributed with GaUDI; originally from https://github.com/jensengroup/xyz2mol. |

## Used but not included

| Component | Used by | License | How it is obtained |
|---|---|---|---|
| ELF (Embedded Language Flows) | `elf/` | MIT, Copyright (c) 2026 ELF authors | Clone https://github.com/lillian039/ELF at commit `b29d883`; not vendored. |
| `google/ddpm-cifar10-32` | `cifar10/` | Apache 2.0 (model card) | Downloaded from the Hugging Face Hub at a pinned revision. |
| Hugging Face models: `textattack/roberta-base-ag-news`, `google-t5/t5-small`, ELF-B | `elf/` | See each model card | Use the revisions specified in the ELF code and README. |
| COMPAS-1x dataset | `compas/` | See the COMPAS repository | Downloaded by `compas/get_iid_splits.py` from the COMPAS GitLab repository. |
| CIFAR-10 | `cifar10/` | See the dataset website | Downloaded with `torchvision`. |
