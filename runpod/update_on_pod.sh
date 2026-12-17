#!/usr/bin/env bash
# Incremental re-index of the pravenc collection on a RunPod GPU pod.
#
# What it does: installs the GPU stack, starts Qdrant (no Docker on RunPod),
# restores the last released snapshot, builds a change manifest between two
# corpus tags (ignoring downloaded_at-only changes), runs `pravenc-index update`,
# then writes a new snapshot you can download.
#
# Everything lives under /workspace (the persistent volume), so the script can
# be re-run after a disconnect or a pod restart; finished steps are skipped.
#
# Usage (on the pod, ideally inside tmux):
#   OLD_TAG=v2026.08.05 NEW_TAG=v2026.12.16 bash runpod/update_on_pod.sh
# Optional: FULL=1 skips the snapshot restore and runs `build --recreate` instead
# (several times slower, but needs no snapshot).
set -euo pipefail

OLD_TAG=${OLD_TAG:?set OLD_TAG, the corpus tag the current index was built from}
NEW_TAG=${NEW_TAG:?set NEW_TAG, the corpus tag to index}
FULL=${FULL:-0}
SNAPSHOT_URL=${SNAPSHOT_URL:-https://github.com/typiconman/pravenc-rag/releases/download/v1.1/pravenc-2026-08-07.snapshot.tar.gz}
CUDA_INDEX=${CUDA_INDEX:-https://download.pytorch.org/whl/cu124}   # cu121 for older drivers

W=/workspace
REPO=$W/pravenc-rag
QDRANT_DIR=$W/qdrant
export HF_HOME=$W/hf-cache        # keep the ~2 GB BGE-M3 weights across restarts
mkdir -p "$W" "$QDRANT_DIR" "$HF_HOME"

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
    [ -f $W/pravenc.snapshot ] || {
      curl -L "$SNAPSHOT_URL" -o $W/snap.tar.gz
      tar xzf $W/snap.tar.gz -C $W
      # the archive holds one *.snapshot file; give it a fixed name
      mv "$(ls -t $W/*.snapshot | head -1)" $W/pravenc.snapshot 2>/dev/null || true
      rm -f $W/snap.tar.gz
    }
    curl -sf -X POST "localhost:6333/collections/pravenc/snapshots/upload?priority=snapshot" \
      -F "snapshot=@$W/pravenc.snapshot" > /dev/null
  fi
  echo "points in collection: $(collection_points)"

  step "Change manifest $OLD_TAG -> $NEW_TAG"
  git -C $CORPUS diff --no-renames --numstat -I'^downloaded_at:' "$OLD_TAG" "$NEW_TAG" -- articles/ \
    | awk -F'\t' '$1+$2>0 {print "M\t"$3}' > $W/manifest.txt
  # numstat shows deletions as well, so list those explicitly as D
  git -C $CORPUS diff --no-renames --name-only --diff-filter=D "$OLD_TAG" "$NEW_TAG" -- articles/ \
    | sed 's/^/D\t/' >> $W/manifest.txt
  wc -l $W/manifest.txt

  step "Reindex"
  pravenc-index update $W/manifest.txt
fi

step "Snapshot the result"
NAME=$(curl -s -X POST localhost:6333/collections/pravenc/snapshots | python -c "import sys,json; print(json.load(sys.stdin)['result']['name'])")
OUT=$W/pravenc-$NEW_TAG.snapshot
curl -s -o "$OUT" "localhost:6333/collections/pravenc/snapshots/$NAME"
tar czf "$OUT.tar.gz" -C $W "$(basename "$OUT")"
md5sum "$OUT.tar.gz"
ls -lh "$OUT.tar.gz"
echo "points: $(collection_points)"
echo "Download it (e.g. 'runpodctl send $OUT.tar.gz' or scp), then stop the pod."
