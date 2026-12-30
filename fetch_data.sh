#!/bin/sh
# Downloads the sample documents listed in data/sources.tsv from the regulators' own sites, four at a time.
cd "$(dirname "$0")/data" || exit 1
tr '\t' '\n' < sources.tsv | xargs -P 4 -n 2 sh -c '
  if [ -s "$0" ]; then echo "have    $0"
  elif curl -fsSL -m 60 -A "Mozilla/5.0" -o "$0.part" "$1"; then mv "$0.part" "$0"; echo "ok      $0"
  else rm -f "$0.part"; echo "FAILED  $0"; fi'
