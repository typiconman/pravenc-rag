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

# find_snapshot [corpus tag]: the newest released index snapshot (or the one for that
# corpus tag), as "<corpus tag> <release tag> <download addresses>". A big snapshot is
# released in parts (see split_snapshot); a release with a part missing is an error.
find_snapshot() {
  curl -fsSL "$GITHUB_API/repos/$RAG_REPO/releases?per_page=50" | python3 -c '
import json, re, sys
want = sys.argv[1] if len(sys.argv) > 1 else None
releases = [r for r in json.load(sys.stdin) if not r["draft"]]
for r in sorted(releases, key=lambda r: r["published_at"], reverse=True):
    found = {}
    for a in r["assets"]:
        m = re.fullmatch(r"pravenc-(v[\d.]+)\.snapshot\.tar\.gz(?:\.(\d+)of(\d+))?", a["name"])
        if m and want in (None, m[1]):
            found[m[1], int(m[3] or 1), int(m[2] or 1)] = a["browser_download_url"]
    if found:
        tag, count, _ = min(found)
        urls = [found.get((tag, count, n)) for n in range(1, count + 1)]
        if None in urls:
            sys.exit("release " + r["tag_name"] + f" is missing a part of the snapshot (it has {count} parts)")
        print(tag, r["tag_name"], *urls)
        sys.exit()
sys.exit("no released index snapshot found" + (f" for {want}" if want else ""))' "$@"
}

# split_snapshot <file>: GitHub takes files under 2 GiB only. Replaces a bigger file
# with <file>.1of2, <file>.2of2 and so on. Prints the names of the resulting files.
split_snapshot() {
  local file=$1 max=${MAX_PART_BYTES:-$((2000 * 1024 ** 2))} count
  count=$((($(stat -c %s "$file") + max - 1) / max))
  if [ "$count" -le 1 ]; then echo "$file"; return; fi
  python3 - "$file" "$max" "$count" <<'PY'
import sys
name, size, count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
with open(name, "rb") as src:
    for n in range(1, count + 1):
        part = f"{name}.{n}of{count}"
        left = size
        with open(part, "wb") as out:
            while left and (data := src.read(min(left, 1 << 20))):
                out.write(data)
                left -= len(data)
        print(part)
PY
  rm "$file"
}

# snapshot_file <release tag> <corpus tag>: name a downloaded snapshot is kept under.
# With the release tag in it, an older one is never used by mistake.
snapshot_file() { echo "$1-pravenc-$2.snapshot.tar.gz"; }

# restore_snapshot <corpus tag> <release tag> <download addresses> <download folder> <scratch folder>
restore_snapshot() {
  local file tmp snap url
  file=$4/$(snapshot_file "$2" "$1")
  if [ ! -f "$file" ]; then
    : > "$file.partial"
    for url in $3; do
      curl -fL "$url" >> "$file.partial" || return 1
    done
    mv "$file.partial" "$file"
  fi
  tmp=$(mktemp -d -p "$5")
  tar xzf "$file" -C "$tmp" --no-same-permissions
  snap=$(find "$tmp" -name '*.snapshot' | head -1)
  curl -fsS -X POST "localhost:6333/collections/pravenc/snapshots/upload?priority=snapshot" \
    -F "snapshot=@$snap" > /dev/null
  rm -rf "$tmp"
}
