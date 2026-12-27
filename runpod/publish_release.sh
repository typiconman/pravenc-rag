#!/usr/bin/env bash
# Publish an index snapshot as a pravenc-rag release. Needs GH_TOKEN, a GitHub token
# that may write "Contents" in pravenc-rag. Run from the pravenc-rag clone.
#
# Usage: publish_release.sh <corpus tag> <files made by split_snapshot>
set -euo pipefail
source "$(dirname "$0")/common.sh"
: "${GH_TOKEN:?set GH_TOKEN}"
tag=$1
shift

api() {  # the token goes through stdin, so it does not show in the process list
  curl -fsS -H @- -H 'Accept: application/vnd.github+json' "$@" <<<"Authorization: Bearer $GH_TOKEN"
}
field() { python3 -c 'import json,sys; print(json.load(sys.stdin)[sys.argv[1]])' "$1"; }

# The same corpus can be indexed again after a change in the indexing code.
release_tag=index-$tag
if git ls-remote --exit-code --tags "https://github.com/$RAG_REPO" "$release_tag" > /dev/null; then
  release_tag+=-$(date +%Y%m%d%H%M)
fi
body=$(python3 -c '
import json, sys
tag, release_tag, commit, sums = sys.argv[1:]
print(json.dumps(dict(
    tag_name=release_tag, target_commitish=commit, name=f"Index of corpus {tag}", draft=True,
    body=f"Qdrant snapshot of the pravenc-md corpus {tag}. "
         "If it is in several parts, join them in order with `cat`.\n\nMD5:\n```\n" + sums + "\n```")))' \
  "$tag" "$release_tag" "$(git rev-parse HEAD)" "$(cd "$(dirname "$1")" && md5sum "${@##*/}")")

# A draft until the upload is complete, so nobody can download half a snapshot.
release=$(api -d "$body" "$GITHUB_API/repos/$RAG_REPO/releases")
upload=$(field upload_url <<<"$release")
for file in "$@"; do
  api -X POST -H 'Content-Type: application/octet-stream' -T "$file" "${upload%%\{*}?name=${file##*/}" > /dev/null
done
api -X PATCH -d '{"draft": false, "make_latest": "true"}' "$(field url <<<"$release")" | field html_url
