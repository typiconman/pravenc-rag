#!/usr/bin/env bash
# Bring a query server up to date: newest code, articles and index. Run it in the
# pravenc-rag clone, with Qdrant running, after merging a "Corpus" pull request.
# Restart the app afterwards.
#
# If the newest released snapshot is for the articles on main, it is loaded.
# Otherwise the changed articles are indexed here, on the CPU. If there are more
# than MAX_ARTICLES (default 300) it stops without changing the index: use a GPU
# pod then (runpod/update_on_pod.sh), or set a higher limit.
#
# What the local index was built from is kept in .index-state. It is written last,
# so after an interruption just run the script again.
#
# Then the books, if data/azbuka-md is set up here (see README): their changed passages
# are always indexed here, because their index must not be published.
#
# Usage: [MAX_ARTICLES=n] bash deploy/update_server.sh
set -euo pipefail
STATE=.index-state     # "<corpus commit> <pravenc-rag commit or tag>"
CORPUS=data/pravenc-md
BOOKS=data/azbuka-md

# Lines for `pravenc-index update`: articles changed since corpus $1, plus those with
# Church Slavonic if the rules for it changed since code version $2.
plan() {
  local corpus=$1 code=$2
  git -C $CORPUS fetch -q --depth 1 origin "$corpus" "$target"
  bash runpod/make_manifest.sh $CORPUS "$corpus" "$target"
  if ! git diff --quiet "$code" HEAD -- scripts/slavonic.py scripts/titlo.tsv; then
    git -C $CORPUS grep -lF 'class="cu"' "$target" -- articles/ | sed 's/^[^:]*:/M\t/' || true
  fi
}

# need_memory: indexing loads the embedding model.
need_memory() {
  local free
  free=$(awk '/^MemAvailable/ {print int($2/1024)}' /proc/meminfo)
  if [ "$free" -lt "${MIN_FREE_MB:-4000}" ]; then
    echo "Only $free MB of memory is free, and indexing needs about 4000. Stop the app and run this again." >&2
    return 1
  fi
}

update_books() {
  local count
  step "Books"
  # Check before the files change: the old index must not be left with new files.
  if [ "$(git -C $BOOKS rev-parse HEAD)" != "$(git rev-parse HEAD:$BOOKS)" ]; then
    need_memory || return 1
  fi
  git submodule update --init --checkout --depth 1 $BOOKS || return 1
  count=$(pravenc-index books --count | tail -n 1) || return 1
  if [ "$count" = 0 ]; then echo "Nothing changed."; return; fi
  need_memory || return 1
  nice pravenc-index books       # continues where it stopped if interrupted
}

main() {
  cd "$(dirname "$0")/.."
  source runpod/common.sh
  local snapshot tag release urls snapshot_corpus target corpus='' code='' load='' count
  if [ -d .venv/bin ]; then PATH=$PWD/.venv/bin:$PATH; fi

  step "Code"
  git pull --ff-only
  git fetch -q --tags
  target=$(git rev-parse HEAD:$CORPUS)
  [ -e $CORPUS/.git ] || git submodule update --init --depth 1 $CORPUS
  curl -fsS localhost:6333/readyz > /dev/null || { echo "Qdrant is not running." >&2; exit 1; }

  step "What to do"
  snapshot=$(find_snapshot)
  read -r tag release urls <<<"$snapshot"
  snapshot_corpus=$(git ls-remote "$CORPUS_URL" "refs/tags/$tag" "refs/tags/$tag^{}" | tail -1 | cut -f1)
  if [ -f $STATE ]; then read -r corpus code < $STATE; fi
  manifest=$(mktemp)
  trap 'rm -f "$manifest"' EXIT
  if [ -n "$corpus" ]; then plan "$corpus" "$code" > "$manifest"; fi
  # Start from the snapshot if it is already complete, or if nothing is known about
  # the local index.
  if [ -z "$corpus" ] || { [ -s "$manifest" ] && [ "$snapshot_corpus" = "$target" ]; }; then
    load=1 corpus=$snapshot_corpus code=$release
    plan "$corpus" "$code" > "$manifest"
  fi
  count=$(cut -f2 "$manifest" | sort -u | wc -l)
  if [ -n "$load" ]; then echo "Load the snapshot of corpus $tag (release $release)."; fi
  echo "Index $count articles on the CPU."
  if [ "$count" -gt "${MAX_ARTICLES:-300}" ]; then
    echo "That is over the limit of ${MAX_ARTICLES:-300}. Use a GPU pod (runpod/update_on_pod.sh) and" >&2
    echo "run this again once its snapshot is released. The index and articles were not changed." >&2
    exit 1
  fi
  if ! git diff --quiet "$code" HEAD -- scripts/chunk.py scripts/embed.py scripts/ingest.py; then
    echo "Note: chunk.py, embed.py or ingest.py changed since this index was built."
    echo "If that affects all articles, do a full rebuild on a pod (FULL=1)."
  fi
  if [ "$count" -gt 0 ]; then need_memory || exit 1; fi

  if [ -n "$load" ]; then
    step "Load the snapshot"
    mkdir -p snapshots
    rm -f $STATE
    restore_snapshot "$tag" "$release" "$urls" snapshots snapshots
    rm -f "snapshots/$(snapshot_file "$release" "$tag")"
    echo "$corpus $code" > $STATE
  fi
  git submodule update --init --depth 1 $CORPUS
  if [ "$count" -gt 0 ]; then
    step "Index $count articles"
    nice pravenc-index update "$manifest"
  fi
  echo "$target $(git rev-parse HEAD)" > $STATE

  if [ -e $BOOKS/.git ] && ! update_books; then
    echo "The articles are up to date, but the books are not (see above). Run this again to continue." >&2
    exit 1
  fi
  echo "Done. Restart the app, and run 'pip install -e .' first if pyproject.toml changed."
}
main "$@"; exit   # read whole before running, because git pull may replace this file
