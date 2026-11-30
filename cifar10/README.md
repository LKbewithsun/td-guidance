# CIFAR-10 classifier guidance

Train a time-conditioned ADM classifier against the noise schedule of the
frozen `google/ddpm-cifar10-32` generator. Direct uses label cross-entropy
and a near-clean Brier anchor. TD replaces the noisy-time cross-entropy with
stop-gradient, all-class forward KL between a cleaner and a noisier state,
and uses the same anchor. Training uses one visible CUDA device.

Run from this directory in a Python 3.11 environment:

```bash
python -m pip install -r requirements.txt
export CIFAR10_DATA_DIR="$PWD/../data/cifar10"
export TD_CIFAR_OUTPUT="$PWD/../runs/cifar10"

python -c 'import os; from torchvision.datasets import CIFAR10; CIFAR10(os.environ["CIFAR10_DATA_DIR"], train=True, download=True)'
python src/train.py --data-root "$CIFAR10_DATA_DIR" --out-root "$TD_CIFAR_OUTPUT" \
  --arm DirectC10 --seed-slot 0 --run-kind confirmation
python src/train.py --data-root "$CIFAR10_DATA_DIR" --out-root "$TD_CIFAR_OUTPUT" \
  --arm PureSingleNetSGTD --seed-slot 0 --run-kind confirmation

python src/sample.py \
  --checkpoint "$TD_CIFAR_OUTPUT/seed_990401/PureSingleNetSGTD/guidance_200.pt" \
  --class-id 3 --scale 25 --seed 0 --count 16 --output "$TD_CIFAR_OUTPUT/cats.npz"
```

The download yields `cifar-10-batches-py/`. Training checks those files and
the 45,000/5,000 training/validation split against their recorded hashes.
The seed slots and training settings are in `configs/fresh10.json`. The
generator revision and its checked file hashes are in `configs/base.json`.

A completed run writes `guidance_<epoch>.pt`, a model-only export for sampling,
and separate training logs and checkpoints. `--run-kind smoke` trains for two
epochs and writes `guidance_002.pt`; add `--test-only` to check configuration
without loading data or starting training. Use a different output root for a
smoke run. Sampling writes `images` (`uint8`, NCHW) and `labels` to an NPZ. For
unguided sampling, use `--scale 0` and omit the classifier checkpoint.
Run `python -m unittest discover -s tests` for CPU checks of the TD loss and
the sampler update.
