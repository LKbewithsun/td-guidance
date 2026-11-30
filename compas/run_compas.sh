#!/usr/bin/env bash
# Run from any directory; data and model outputs are relative to compas/.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PY="${PYTHON:-python3}"
stage="${1:?stage required: data|edm|train|sample}"
shift
case "$stage" in
  data)   exec "$PY" get_iid_splits.py "$@" ;;
  edm)    exec "$PY" train_edm.py --arg_id 0 --name edm_iid11 "$@" ;;
  train)  exec "$PY" train_guidance_model.py "$@" ;;
  sample) exec "$PY" generation_guidance.py "$@" ;;
  *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
