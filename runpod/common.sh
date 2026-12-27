# Helpers shared by the update scripts and the corpus-update workflow. Source this file.
CORPUS_URL=${CORPUS_URL:-https://github.com/slavonic/pravenc-md}
RAG_REPO=${RAG_REPO:-typiconman/pravenc-rag}
GITHUB_API=${GITHUB_API:-https://api.github.com}

step() { printf '\n=== %s\n' "$*"; }

# Newest version tag of pravenc-md, as "<commit> <tag>".
latest_corpus_tag() {
  git ls-remote --tags "$CORPUS_URL" 'v*' | python3 -c '
import re, sys
tags = {}
for line in sys.stdin:
    sha, ref = line.split()
    # an annotated tag has a second line, ending in ^{}, with the commit itself
    tag, peeled = re.fullmatch(r"refs/tags/(.*?)(\^\{\})?", ref).groups()
    if re.fullmatch(r"v\d+(\.\d+)*", tag) and (peeled or tag not in tags):
        tags[tag] = sha
if not tags:
    sys.exit("no version tags found in pravenc-md")
tag = max(tags, key=lambda t: [int(n) for n in t[1:].split(".")])
print(tags[tag], tag)'
}

# find_snapshot [corpus tag]: the newest released index snapshot (or the one for
# that corpus tag), as "<corpus tag> <release tag> <download address>".
find_snapshot() {
  curl -fsSL "$GITHUB_API/repos/$RAG_REPO/releases?per_page=50" | python3 -c '
import json, re, sys
want = sys.argv[1] if len(sys.argv) > 1 else None
releases = [r for r in json.load(sys.stdin) if not r["draft"]]
for r in sorted(releases, key=lambda r: r["published_at"], reverse=True):
    for a in r["assets"]:
        m = re.fullmatch(r"pravenc-(v[\d.]+)\.snapshot\.tar\.gz", a["name"])
        if m and want in (None, m[1]):
            print(m[1], r["tag_name"], a["browser_download_url"])
            sys.exit()
sys.exit("no released index snapshot found" + (f" for {want}" if want else ""))' "$@"
}

# restore_snapshot <download address> <download folder> <scratch folder>
# The file is kept as <release tag>-<file name>, so an older one is never used by mistake.
restore_snapshot() {
  local release=${1%/*} tmp snap
  local file=$2/${release##*/}-${1##*/}
  if [ ! -f "$file" ]; then
    curl -fL "$1" -o "$file.part"
    mv "$file.part" "$file"
  fi
  tmp=$(mktemp -d -p "$3")
  tar xzf "$file" -C "$tmp" --no-same-permissions
  snap=$(find "$tmp" -name '*.snapshot' | head -1)
  curl -fsS -X POST "localhost:6333/collections/pravenc/snapshots/upload?priority=snapshot" \
    -F "snapshot=@$snap" > /dev/null
  rm -rf "$tmp"
}
