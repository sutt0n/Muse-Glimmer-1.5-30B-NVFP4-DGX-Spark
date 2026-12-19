#!/usr/bin/env bash
# Verify the downloaded weights against the HF listing at the tested revisions:
# size for every file, sha256 for every LFS file (tools/expect_*.txt: path, size, sha256 or "-").
MODELS=${MODELS:-$HOME/models/muse-glimmer-1.5}
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$MODELS" || exit 1
rc=0
for d in NVFP4 NVFP4-assistant; do
  ok=0; bad=0
  while IFS=$'\t' read -r p s o; do
    [ -f "$d/$p" ] || { echo "MISSING $d/$p"; bad=$((bad+1)); continue; }
    [ "$(stat -c %s "$d/$p")" = "$s" ] || { echo "SIZE MISMATCH $d/$p"; bad=$((bad+1)); continue; }
    if [ "$o" != "-" ] && [ "$(sha256sum "$d/$p" | cut -d' ' -f1)" != "$o" ]; then echo "SHA MISMATCH $d/$p"; bad=$((bad+1)); continue; fi
    ok=$((ok+1))
  done < "$HERE/expect_$d.txt"
  echo "$d: ok=$ok bad=$bad"
  [ "$bad" = 0 ] || rc=1
done
exit $rc
