# COMPAS reward guidance

Use COMPAS-1x geometries and properties to train an E(3)-equivariant diffusion
model, then a Direct or TD guidance predictor. Both predictors use the terminal
weight `exp(-J_normalized)`, where `J = 3*GAP + IP - EA` and normalization
uses the training split. TD also uses a detached cleaner-time target from an
EMA network.

From this directory, use a dedicated Python 3.11 environment and install an
RDKit build for your platform. A CUDA device is recommended for training.

```bash
python -m pip install -r requirements.txt
bash run_compas.sh data
bash run_compas.sh edm

EDM=diffusion_training/edm_iid11/run_logs/edm_iid11_random_split
bash run_compas.sh train --arm direct --edm-run "$EDM" \
  --output-dir ../runs/compas/direct --seed 1
bash run_compas.sh train --arm td --edm-run "$EDM" \
  --output-dir ../runs/compas/td --seed 1 --td-dt 0.05 --td-tau 0.005 --td-alpha 1.0

bash run_compas.sh sample --edm-run "$EDM" --guidance-run ../runs/compas/td \
  --scale 1.0 --seed 1 --count 16 --output ../runs/compas/rings.npz
```

The data command prepares the COMPAS-1x CSV and XYZ files and writes the IID
split to `data/datasets/COMPAS-1x_reduced.csv`. That reduced file and graph
caches are locally created pickle artifacts. Recreate them from the raw data
instead of loading a copy from an untrusted source. `run_compas.sh data --help`
lists options for existing local COMPAS assets.

Training writes `model.pt` and `args.txt` to each run directory. Sampling
returns raw 11-ring graph positions, categorical node features and node
masks under the NPZ keys `positions`, `categories` and `node_mask`.
