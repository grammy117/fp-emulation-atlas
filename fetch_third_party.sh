#!/usr/bin/env bash
# Clone (or check out) each upstream Atlas repo at the commit in third_party/PINS. Clones are not committed.
set -euo pipefail
cd "$(dirname "$0")/third_party"
grep -v '^#' PINS | while read -r name url commit; do
  [ -z "$name" ] && continue
  [ -d "$name/.git" ] || git clone --quiet "$url" "$name"
  git -C "$name" fetch --quiet origin "$commit" 2>/dev/null || true
  git -C "$name" checkout --quiet "$commit"
  echo "$name @ $(git -C "$name" rev-parse --short HEAD)"
done
