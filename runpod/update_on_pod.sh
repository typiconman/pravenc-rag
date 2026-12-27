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
#   cd /root && git clone https://github.com/typiconman/pravenc-rag
#   bash pravenc-rag/runpod/update_on_pod.sh
# It starts from the newest released snapshot and updates it to the newest
# pravenc-md tag. Church Slavonic articles are all re-embedded if the rules for
# them (slavonic.py, titlo.tsv) changed since that release.
#
# Optional settings, given as NAME=value before `bash`:
#   GH_TOKEN  publish the result as a release. A fine-grained GitHub token for
#             pravenc-rag with "Contents: read and write".
#   NEW_TAG   index this corpus tag instead of the newest one.
#   OLD_TAG   start from the released snapshot of this corpus tag.
#   ALSO      re-embed every article containing this text, even if unchanged.
#   FULL=1    rebuild from nothing instead of starting from a snapshot (several
#             times slower). For changes in chunk.py, embed.py or ingest.py.
set -euo pipefail

FULL=${FULL:-0}
ALSO=${ALSO:-}
CUDA_INDEX=${CUDA_INDEX:-https://download.pytorch.org/whl/cu124}   # cu121 for older drivers

W=/workspace                      # network volume: plain files only
L=${LOCAL:-/root/pravenc}         # local disk: git, venv, Qdrant, tar
REPO=$L/pravenc-rag
QDRANT_DIR=$L/qdrant
export HF_HOME=$W/hf-cache        # keep the ~2 GB BGE-M3 weights across restarts
export HF_HUB_ENABLE_HF_TRANSFER=0   # some pod templates set 1 without installing hf_transfer
mkdir -p "$L" "$W" "$QDRANT_DIR" "$HF_HOME"

step() { printf '\n=== %s\n' "$*"; }   # needed before common.sh is there

step "GPU check"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

step "Repository and corpus"
[ -d "$REPO/.git" ] || git clone https://github.com/typiconman/pravenc-rag "$REPO"
cd "$REPO"
source runpod/common.sh
if [ -z "${NEW_TAG:-}" ]; then
  latest=$(latest_corpus_tag)
  NEW_TAG=${latest#* }
fi
if [ "$FULL" != 1 ]; then
  snapshot=$(find_snapshot ${OLD_TAG:+"$OLD_TAG"})
  read -r OLD_TAG RELEASE SNAPSHOT_URLS <<<"$snapshot"
  if [ -z "$ALSO" ] && ! git diff --quiet "$RELEASE" HEAD -- scripts/slavonic.py scripts/titlo.tsv; then
    echo "The Church Slavonic rules changed since $RELEASE: re-embedding all articles with Church Slavonic."
    ALSO='class="cu"'
  fi
  if ! git diff --quiet "$RELEASE" HEAD -- scripts/chunk.py scripts/embed.py scripts/ingest.py; then
    echo "Note: chunk.py, embed.py or ingest.py changed since $RELEASE. If that affects all articles, run again with FULL=1."
  fi
  echo "Updating the index from $OLD_TAG (release $RELEASE) to $NEW_TAG"
  if [ "$OLD_TAG" = "$NEW_TAG" ] && [ -z "$ALSO" ]; then
    echo "The released index is already at $NEW_TAG. Nothing to do."
    exit
  fi
else
  OLD_TAG=$NEW_TAG
fi
git submodule update --init --depth 1 data/pravenc-md
CORPUS=data/pravenc-md
git -C $CORPUS config core.sparseCheckout true
git -C $CORPUS sparse-checkout set articles
git -C $CORPUS fetch --depth 1 origin \
  "+refs/tags/$OLD_TAG:refs/tags/$OLD_TAG" "+refs/tags/$NEW_TAG:refs/tags/$NEW_TAG"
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
    restore_snapshot "$OLD_TAG" "$RELEASE" "$SNAPSHOT_URLS" $W $L   # the download is kept on the volume
  fi
  echo "points in collection: $(collection_points)"

  step "Change manifest $OLD_TAG -> $NEW_TAG"
  bash runpod/make_manifest.sh $CORPUS "$OLD_TAG" "$NEW_TAG" > $L/manifest.txt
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
split_snapshot "$OUT.tar.gz" > $L/files.txt            # in parts if too big for GitHub
FILES=()
while read -r f; do
  cp "$f" $W/                                          # keep it on the volume
  FILES+=("$W/$(basename "$f")")
done < $L/files.txt
md5sum "${FILES[@]}"
ls -lh "${FILES[@]}"
echo "points: $(collection_points)"
if [ -n "${GH_TOKEN:-}" ]; then
  step "Publish the release"
  bash runpod/publish_release.sh "$NEW_TAG" "${FILES[@]}"
  echo "Stop the pod, then merge the pull request \"Corpus $NEW_TAG\"."
else
  echo "Download the ${#FILES[@]} file(s) above (with 'runpodctl send' or scp), then stop the pod."
  echo "Attach all of them to one new release under the same names, then merge the pull request \"Corpus $NEW_TAG\"."
fi
