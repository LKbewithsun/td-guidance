# 2D guidance

This CPU example generates its own training data. Tasks are `ring`, `bistable`,
`two_moons` (two-class labels), and `spiral` (scalar reward). Forward time
`s=0` is clean data and `s=1` is the noise endpoint.

From this directory in a dedicated Python environment:

```bash
python -m pip install -r requirements.txt
python run.py train --task ring --arm direct --seed 0 --output ../runs/2d/ring-direct.pt
python run.py train --task ring --arm td --seed 0 --output ../runs/2d/ring-td.pt
python run.py sample --checkpoint ../runs/2d/ring-td.pt --output ../runs/2d/ring-samples.npy
```

For `two_moons`, pass `--target 0` or `--target 1` when sampling. The output is
a NumPy array of shape `(count, 2)`. Sampling starts from the corresponding
tilted noise-end marginal available in these synthetic examples. Use
`--steps 5` on the training command for a quick installation check. The
default training settings are in `vendored/*config*.json`.
