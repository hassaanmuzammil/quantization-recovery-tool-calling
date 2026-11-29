#!/usr/bin/env bash
# AWQ 2-bit gate/up quantization (group size 32) of Qwen3-4B-Instruct-2507.
# Run on a GPU compute node (e.g. cs002) inside a SLURM allocation:
#   bash scripts/awq_q2.sh
# Needs, already in $HF_HOME/hub (download on coe-hpc1, which has internet):
#   - models--Qwen--Qwen3-4B-Instruct-2507        (base model)
#   - datasets--teknium--openhermes               (calibration data)
set -euo pipefail

case "$(hostname)" in
  coe-hpc1*) echo "Refusing to run on coe-hpc1 (login node): run this on a GPU node." >&2; exit 1 ;;
esac

export HF_HOME="${HF_HOME:-/fs/sfs/scratch/cmpe249-fa26/$USER/huggingface}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
# Keep the datasets cache on local disk (avoids file locking on NFS scratch).
export HF_DATASETS_CACHE="${TMPDIR:-/tmp}/$USER-hf-datasets"

HUB="$HF_HOME/hub"
MODEL="$HUB/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554"
CALIB="$(ls "$HUB"/datasets--teknium--openhermes/snapshots/*/openhermes.json 2>/dev/null | head -1 || true)"
OUTPUT="$HUB/models--Qwen--Qwen3-4B-Instruct-2507-awq2-gate-up-g32"

[ -f "$MODEL/config.json" ] || { echo "Base model not found: $MODEL" >&2; exit 1; }
[ -n "$CALIB" ] || { echo "openhermes.json not found under $HUB/datasets--teknium--openhermes" >&2; exit 1; }
[ -e "$OUTPUT" ] && { echo "Output already exists, not overwriting: $OUTPUT" >&2; exit 1; }

source ~/miniconda3/etc/profile.d/conda.sh
conda activate test
cd "$(dirname "$0")/.."

echo "GPU(s): ${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

python -m src.calibrated_quantization \
  --method awq \
  --bits 2 \
  --group-size 32 \
  --model "$MODEL" \
  --calib-data "$CALIB" \
  --output "$OUTPUT"

ls -lh "$OUTPUT"
