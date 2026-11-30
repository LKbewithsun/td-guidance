#!/usr/bin/env bash
# Soft AG-News topic labels for the OWT-T5 shards used for training (0-8) and validation (9).
# Requires: ELF_DATA (contains openwebtext-t5/data-XXXXX-of-00075.arrow, prepared with ELF's data scripts).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${ELF_DATA:?set ELF_DATA}"
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"
for i in 0 1 2 3 4 5 6 7 8 9; do
  python "$HERE/data/label_owt.py" \
    --shards "$(printf "%s/openwebtext-t5/data-%05d-of-00075.arrow" "$ELF_DATA" "$i")" \
    --out "$ELF_DATA/topic_labels"
done
