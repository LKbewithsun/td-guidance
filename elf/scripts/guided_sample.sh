#!/usr/bin/env bash
# Usage: bash scripts/guided_sample.sh CHECKPOINT|none SCALE OUTPUT_DIR
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${ELF_SRC:?set ELF_SRC to the upstream src directory}"
: "${ELF_BASE_CHECKPOINT:?set ELF_BASE_CHECKPOINT to the absolute local path of the frozen base model}"
CKPT="${1:?guidance checkpoint or none}"
SCALE="${2:?guidance scale}"
OUT="${3:?new output directory}"
if [ -e "$OUT" ]; then
  echo "Output directory already exists: $OUT" >&2
  exit 2
fi
mkdir -p "$(dirname "$OUT")"
OUT="$(cd "$(dirname "$OUT")" && pwd)/$(basename "$OUT")"
G=(--guidance-scale "$SCALE")
[ "$CKPT" != none ] && G+=(--guidance-ckpt "$CKPT")
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"
python -m td_elf.guided_eval "${G[@]}" --target "${TARGET_CLASS:-1}" -- \
  --config src/configs/training_configs/train_owt_ELF-B.yml \
  --checkpoint_path "$ELF_BASE_CHECKPOINT" --seed "${GEN_SEED:-1234}" \
  --config_override "global_batch_size=${BATCH_SIZE:-16}" \
  --config_override "num_samples=${N:-16}" \
  --config_override "sampling_configs_path=$HERE/configs/uncond_sde32.yml" \
  --config_override "output_dir=$OUT"
