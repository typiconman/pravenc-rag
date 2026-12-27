#!/usr/bin/env bash
# First half of the corpus-update workflow: if pravenc-md has a newer version than
# data/pravenc-md, commit the moved submodule and updates/<tag>.txt on a local
# branch, and write the pull request text. Pushes nothing.
set -euo pipefail
source "$(dirname "$0")/common.sh"
TMP=${RUNNER_TEMP:-$(mktemp -d)}

old=$(git rev-parse HEAD:data/pravenc-md)
latest=$(latest_corpus_tag)
read -r new tag <<<"$latest"
if [ "$old" = "$new" ]; then echo "Already at $tag."; exit; fi
# File contents are fetched only for the articles that differ.
rm -rf "$TMP/corpus" && git init -q --bare "$TMP/corpus"
git -C "$TMP/corpus" remote add origin "$CORPUS_URL"
git -C "$TMP/corpus" fetch -q --depth 1 --filter=blob:none origin "$old" "$new"

git switch -q -C corpus-update
mkdir -p updates
bash runpod/make_manifest.sh "$TMP/corpus" "$old" "$new" > "updates/$tag.txt"
count() { grep -c "^$1" "updates/$tag.txt" || true; }
summary="$(count A) new, $(count M) changed and $(count D) deleted articles"

git add "updates/$tag.txt"
git update-index --cacheinfo "160000,$new,data/pravenc-md"
git -c user.name='github-actions[bot]' \
    -c user.email='41898282+github-actions[bot]@users.noreply.github.com' \
    commit -q -m "Update corpus to $tag" -m "$summary"

cat > "$TMP/body.md" <<BODY
Moves \`data/pravenc-md\` to **$tag**: $summary, listed in \`updates/$tag.txt\`.

**Small update** (up to about 300 articles): merge, then run \`bash deploy/update_server.sh\` on the server and restart the app. It indexes the changed articles on the CPU. If there are too many, for example because the Church Slavonic rules changed too, it says so and leaves the index alone.

**Large update:** first index on a GPU pod:
\`cd /root && git clone https://github.com/$RAG_REPO && bash pravenc-rag/runpod/update_on_pod.sh\`
With \`GH_TOKEN\` set, it also publishes the release; otherwise, upload the snapshot file it makes to a new release. Then merge, and run the same server script, which loads the released snapshot.
BODY
echo "$tag: $summary"
if [ -n "${GITHUB_OUTPUT:-}" ]; then echo "tag=$tag" >> "$GITHUB_OUTPUT"; fi
