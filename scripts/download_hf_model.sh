#!/usr/bin/env bash
# Download a Hugging Face model or dataset into the shared HF cache on scratch.
#
# Run on coe-hpc1 (the only node with internet):
#   bash scripts/download_hf_model.sh Qwen/Qwen3.5-4B 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
#   bash scripts/download_hf_model.sh Rowan/hellaswag "" dataset
#
# Arguments: <repo id> [revision, default main] [model|dataset, default model]
#
# Downloading straight into $HF_HOME on the NFS scratch mount hangs on
# huggingface_hub's file locks, so this downloads to local disk first, then
# copies the cache entry (and the shared blob store it links into) to scratch
# and checks every large file against its SHA-256.
set -euo pipefail

REPO="${1:?usage: $0 <repo id> [revision] [model|dataset]}"
REVISION="${2:-}"
TYPE="${3:-model}"
case "$TYPE" in model|dataset) ;; *) echo "type must be model or dataset" >&2; exit 1 ;; esac

export HF_HOME="${HF_HOME:-/fs/sfs/scratch/cmpe249-fa26/$USER/huggingface}"
HUB="$HF_HOME/hub"
ENTRY="${TYPE}s--${REPO//\//--}"
STAGE="$(mktemp -d "${TMPDIR:-/tmp}/$USER-hf-stage.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT

source ~/miniconda3/etc/profile.d/conda.sh
conda activate test

echo "Downloading $TYPE $REPO${REVISION:+ @ $REVISION} via $STAGE"
HF_HOME="$STAGE" hf download "$REPO" --repo-type "$TYPE" ${REVISION:+--revision "$REVISION"}

SRC="$STAGE/hub/$ENTRY"
SNAPSHOT="$(ls -d "$SRC"/snapshots/* | head -1)"
COMMIT="$(basename "$SNAPSHOT")"
# Downloading by commit hash writes no refs/main; add it so the repo id loads offline.
mkdir -p "$SRC/refs"
[ -f "$SRC/refs/main" ] || printf '%s' "$COMMIT" > "$SRC/refs/main"

mkdir -p "$HUB"
cp -a "$SRC" "$HUB/"
if [ -d "$STAGE/hub/blobs" ]; then
  mkdir -p "$HUB/blobs"
  cp -an "$STAGE/hub/blobs/." "$HUB/blobs/" 2>/dev/null || true
fi

DEST="$HUB/$ENTRY/snapshots/$COMMIT"
echo "Verifying $DEST"
bad=0
while IFS= read -r -d '' f; do
  want="$(basename "$(readlink "$f")")"
  [ ${#want} -eq 64 ] || continue  # only LFS files are named by their SHA-256
  if [ "$(sha256sum -b "$f" | cut -c1-64)" = "$want" ]; then
    echo "OK  ${f#"$DEST"/}"
  else
    echo "BAD ${f#"$DEST"/}"; bad=1
  fi
done < <(find "$DEST" -type l -print0)
[ "$bad" -eq 0 ] || { echo "Checksum mismatch: re-run the download" >&2; exit 1; }

du -shL --apparent-size "$DEST"
echo "Done: $DEST"
