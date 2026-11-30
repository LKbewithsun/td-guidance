#!/usr/bin/env bash
# Train one guidance network on K labeled documents.
# Usage: bash scripts/train.sh ARM K SEED
#   ARM = D        Direct regression (soft cross-entropy on the K labeled documents)
#   ARM = TDdt0.05 TD guidance, dt = 0.05 (direct term on labeled docs + TD on the unlabeled pool, lambda = 4)
#   ARM = TDdt0.1  TD guidance, dt = 0.1
# Requires: ELF_DATA (openwebtext-t5 shards + topic_labels), ELF_RUNS (output root).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${ELF_DATA:?set ELF_DATA}"; : "${ELF_RUNS:?set ELF_RUNS}"
ARM="${1:?arm}"; K="${2:?K}"; SEED="${3:?seed}"
case "$ARM" in
  D) A=(--arm direct) ;;
  TDdt0.05) A=(--arm hybrid --td-unlabeled --lam 4 --dt 0.05) ;;
  TDdt0.1) A=(--arm hybrid --td-unlabeled --lam 4 --dt 0.1) ;;
  *) echo "unknown arm $ARM" >&2; exit 2 ;;
esac
D="$ELF_DATA/openwebtext-t5"
SHARDS=(); for i in 0 1 2 3 4 5 6 7 8; do SHARDS+=("$(printf "%s/data-%05d-of-00075.arrow" "$D" "$i")"); done
cd "$HERE"
python td_elf/train.py "${A[@]}" --lr 3e-4 --n-labeled "$K" --labeled-seed 0 --seed "$SEED" \
  --steps 5000 --bs 64 --warmup 200 \
  --shards "${SHARDS[@]}" --val-shard "$D/data-00009-of-00075.arrow" --label-dir "$ELF_DATA/topic_labels" \
  --out "$ELF_RUNS/k$K/${ARM}_seed$SEED" --eval-every 200 --save-every 1000
