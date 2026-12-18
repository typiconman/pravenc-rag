#!/usr/bin/env bash
# Incremental re-index of the pravenc collection on a RunPod GPU pod.
#
# What it does: installs the GPU stack, starts Qdrant (no Docker on RunPod),
# restores the last released snapshot, builds a change manifest between two
# corpus tags (ignoring downloaded_at-only changes), runs `pravenc-index update`,
# then writes a new snapshot you can download.
#
# Work happens on the pod's local disk ($L), because the /workspace network
# volume refuses chmod (git, venv and tar all fail there). /workspace is used
# only for plain files: the model cache, the downloaded snapshot and the result.
# Re-running after a disconnect skips finished steps; after a pod *stop* the
# local disk is wiped, so the script starts over (the cached files survive).
#
# Usage (on the pod, ideally inside tmux):
#   OLD_TAG=v2026.08.05 NEW_TAG=v2026.12.16 bash update_on_pod.sh
# (clone the repo to local disk first: cd /root && git clone <repo>)
# Optional: FULL=1 skips the snapshot restore and runs `build --recreate` instead
# (several times slower, but needs no snapshot).
# Optional: ALSO='class="cu"' re-embeds every article containing that text, even if
# the file did not change. Needed when the indexing code changes, as it did for
# Church Slavonic after v2026.12.16.
set -euo pipefail

OLD_TAG=${OLD_TAG:?set OLD_TAG, the corpus tag the current index was built from}
NEW_TAG=${NEW_TAG:?set NEW_TAG, the corpus tag to index}
FULL=${FULL:-0}
ALSO=${ALSO:-}
SNAPSHOT_URL=${SNAPSHOT_URL:-https://github.com/typiconman/pravenc-rag/releases/download/v1.2/pravenc-v2026.12.16.snapshot.tar.gz}
CUDA_INDEX=${CUDA_INDEX:-https://download.pytorch.org/whl/cu124}   # cu121 for older drivers

W=/workspace                      # network volume: plain files only
L=${LOCAL:-/root/pravenc}         # local disk: git, venv, Qdrant, tar
REPO=$L/pravenc-rag
QDRANT_DIR=$L/qdrant
export HF_HOME=$W/hf-cache        # keep the ~2 GB BGE-M3 weights across restarts
export HF_HUB_ENABLE_HF_TRANSFER=0   # some pod templates set 1 without installing hf_transfer
mkdir -p "$L" "$W" "$QDRANT_DIR" "$HF_HOME"

step() { printf '\n=== %s\n' "$*"; }

step "GPU check"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

step "Repository and corpus"
[ -d "$REPO/.git" ] || git clone https://github.com/typiconman/pravenc-rag "$REPO"
cd "$REPO"
git submodule update --init --depth 1 data/pravenc-md
CORPUS=data/pravenc-md
git -C $CORPUS config core.sparseCheckout true
git -C $CORPUS sparse-checkout set articles
git -C $CORPUS fetch --depth 1 origin tag "$OLD_TAG" tag "$NEW_TAG"
git -C $CORPUS checkout -q "$NEW_TAG"
echo "corpus at $(git -C $CORPUS describe --tags)"

step "Python environment"
if [ ! -d .venv ]; then
  python3 -m venv .venv
fi
source .venv/bin/activate
if ! python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  pip install -U pip
  pip install -r requirements-gpu.txt --index-url "$CUDA_INDEX"
  pip install -e .
fi
python -c "import torch; print(torch.__version__, torch.cuda.is_available()); assert torch.cuda.is_available(), 'no CUDA: stop here'"

step "Qdrant"
if [ ! -x "$QDRANT_DIR/qdrant" ]; then
  curl -L https://github.com/qdrant/qdrant/releases/latest/download/qdrant-x86_64-unknown-linux-musl.tar.gz \
    | tar xz -C "$QDRANT_DIR"
fi
if ! curl -sf localhost:6333/readyz >/dev/null; then
  (cd "$QDRANT_DIR" && nohup ./qdrant > qdrant.log 2>&1 &)
  until curl -sf localhost:6333/readyz >/dev/null; do sleep 1; done
fi
echo "Qdrant up"

collection_points() { curl -s localhost:6333/collections/pravenc | python -c "import sys,json; print(json.load(sys.stdin).get('result',{}).get('points_count',0))" 2>/dev/null || echo 0; }

if [ "$FULL" = 1 ]; then
  step "Full rebuild"
  pravenc-index build --recreate
else
  if [ "$(collection_points)" = 0 ]; then
    step "Restore snapshot"
    [ -f $W/snap.tar.gz ] || curl -L "$SNAPSHOT_URL" -o $W/snap.tar.gz   # cached on the volume
    rm -rf $L/snap && mkdir -p $L/snap
    tar xzf $W/snap.tar.gz -C $L/snap --no-same-permissions
    SNAP=$(find $L/snap -name '*.snapshot' | head -1)
    curl -sf -X POST "localhost:6333/collections/pravenc/snapshots/upload?priority=snapshot" \
      -F "snapshot=@$SNAP" > /dev/null
    rm -rf $L/snap
  fi
  echo "points in collection: $(collection_points)"

  step "Change manifest $OLD_TAG -> $NEW_TAG"
  git -C $CORPUS diff --no-renames --numstat -I'^downloaded_at:' "$OLD_TAG" "$NEW_TAG" -- articles/ \
    | awk -F'\t' '$1+$2>0 {print "M\t"$3}' > $L/manifest.txt
  # numstat shows deletions as well, so list those explicitly as D
  git -C $CORPUS diff --no-renames --name-only --diff-filter=D "$OLD_TAG" "$NEW_TAG" -- articles/ \
    | sed 's/^/D\t/' >> $L/manifest.txt
  if [ -n "$ALSO" ]; then
    # duplicates of lines above are harmless
    { grep -rlF --include='*.md' -- "$ALSO" $CORPUS/articles || true; } \
      | sed "s|^$CORPUS/|M\t|" >> $L/manifest.txt
  fi
  wc -l $L/manifest.txt

  step "Reindex"
  pravenc-index update $L/manifest.txt
fi

step "Snapshot the result"
NAME=$(curl -s -X POST localhost:6333/collections/pravenc/snapshots | python -c "import sys,json; print(json.load(sys.stdin)['result']['name'])")
OUT=$L/pravenc-$NEW_TAG.snapshot
curl -s -o "$OUT" "localhost:6333/collections/pravenc/snapshots/$NAME"
tar czf "$OUT.tar.gz" -C $L "$(basename "$OUT")"
cp "$OUT.tar.gz" $W/                                   # keep it on the volume
OUT=$W/pravenc-$NEW_TAG.snapshot
md5sum "$OUT.tar.gz"
ls -lh "$OUT.tar.gz"
echo "points: $(collection_points)"
echo "Download it (e.g. 'runpodctl send $OUT.tar.gz' or scp), then stop the pod."
