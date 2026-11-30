# ELF text guidance

Train a topic classifier on the noisy latents of ELF-B. Direct fits soft
AG News pseudo-labels on a fixed subset of OpenWebText documents. TD adds
an EMA-target consistency loss on Markov-coupled noisy/cleaner pairs from
the full training pool. In ELF time, `t=0` is noise and `t=1` is clean.

## Prepare data

Run from this directory in a dedicated Python 3.11 environment with CUDA.

```bash
git clone https://github.com/lillian039/ELF.git ../upstream-elf
git -C ../upstream-elf checkout b29d883
python -m pip install -r ../upstream-elf/requirements.txt -r requirements.txt
export ELF_SRC="$(cd ../upstream-elf/src && pwd)"
export ELF_DATA="$PWD/../data/elf"
export ELF_RUNS="$PWD/../runs/elf"

for i in 0 1 2 3 4 5 6 7 8 9; do
  hf download embedded-language-flows/openwebtext-t5 --repo-type dataset \
    "$(printf 'data-%05d-of-00075.arrow' "$i")" --local-dir "$ELF_DATA/openwebtext-t5"
done
bash scripts/label_shards.sh
```

Arrow stream shards must contain an `input_ids` column of T5 token ID
sequences. The script uses shards 0–8 for training and shard 9 for validation.
Label caches bind the probabilities to the source shard hash and the pinned
encoder/tokenizer and labeler revisions. If a cache comes from an older
format, use a fresh label output directory. Class IDs 0–3 are World, Sports,
Business, and SciTech.

## Train and sample

```bash
bash scripts/train.sh D 250 1
bash scripts/train.sh TDdt0.1 250 1
export ELF_BASE_CHECKPOINT="$(hf download embedded-language-flows/ELF-B-owt-torch \
  checkpoint_95085 --revision 146f84133c1389bfd4ef47f14ec7a955da22faa7)"
bash scripts/guided_sample.sh "$ELF_RUNS/k250/TDdt0.1_seed1/ckpt_005000.pt" \
  1 "$ELF_RUNS/generated-sports"
```

`train.sh` takes the arm (`D`, `TDdt0.05`, or `TDdt0.1`), the number of
pseudo-labelled documents, and the seed. It writes checkpoints and training
and validation logs. `python -m td_elf.train --help` lists the options for a
different shard layout or training budget.

The sampler writes JSONL rows with `id` and `generated`. Set `N` for the
number of samples, `TARGET_CLASS` for the topic, or `GEN_SEED` for the seed.
Run `bash scripts/guided_sample.sh none 0 "$ELF_RUNS/unguided"` for an
unguided sample. For the sampler hook check, run
`python tests/test_gaussian_guidance.py` with `ELF_SRC` set.
Use `python -m unittest discover -s tests -p test_input_identity.py` to check
the label cache without loading model weights.
