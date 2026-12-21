#!/bin/bash
# Run the real LeWM+Sub-JEPA training pipeline on the Two-Room subset, adapted for
# Apple MPS. Usage: run_train.sh <num_subspaces> <subdir> <max_epochs> [extra hydra overrides...]
#   num_subspaces=1  -> LeWM baseline (global SIGReg on a full-space rotation)
#   num_subspaces=32 -> Sub-JEPA
set -e
NUM_SUBSPACES=${1:-32}
SUBDIR=${2:-tworoom/subjepa_smoke}
MAX_EPOCHS=${3:-1}
shift 3 2>/dev/null || true

export STABLEWM_HOME=${STABLEWM_HOME:-$HOME/.stable-wm}
export PYTORCH_ENABLE_MPS_FALLBACK=1
export HYDRA_FULL_ERROR=1
export TOKENIZERS_PARALLELISM=false
HERE="$(cd "$(dirname "$0")" && pwd)"
CONDA="$HERE/condaenv"
ROOT="$HERE/Sub-JEPA"

cd "$ROOT"
PYTHONPATH=. "$CONDA/bin/python" le-wm/train.py \
  data=tworoom \
  data.dataset.name=tworoom_subset \
  output_model_name=subjepa \
  subdir="$SUBDIR" \
  wandb.enabled=false \
  trainer.accelerator=mps \
  trainer.devices=1 \
  trainer.precision=32 \
  trainer.max_epochs="$MAX_EPOCHS" \
  loader.batch_size=16 \
  loader.num_workers=0 \
  loader.persistent_workers=false \
  loader.prefetch_factor=null \
  loss.sigreg.kwargs.init_mode=orthogonal_frozen \
  loss.sigreg.kwargs.num_subspaces="$NUM_SUBSPACES" \
  "$@"
