#!/usr/bin/env bash
# List the articles that changed between two pravenc-md versions, in the form
# `pravenc-index update` reads. Articles where only downloaded_at changed are left out.
#
# Usage: make_manifest.sh <path of a pravenc-md clone> <old> <new> > manifest.txt
set -euo pipefail
repo=$1 old=$2 new=$3
# --text: a few articles contain a NUL byte, and git would skip them as binary files.
changed() { git -C "$repo" -c core.quotePath=false diff --text --no-renames "$@" "$old" "$new" -- articles/; }

changed --name-only --diff-filter=A | sed 's/^/A\t/'
changed --numstat --diff-filter=M -I'^downloaded_at:' | awk -F'\t' '$1+$2>0 {print "M\t"$3}'
changed --name-only --diff-filter=D | sed 's/^/D\t/'
