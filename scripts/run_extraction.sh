#!/bin/sh
# Paced extraction: runs 01_extract_embeddings.py in a loop at low priority, a few shards per process (so GPU memory is returned between rounds) until a round adds no shard.
# usage: scripts/run_extraction.sh <encoder> <dataset> <out-dir> [extra args for 01_extract_embeddings.py]
enc=$1; ds=$2; out=$3; shift 3
dir="$out/$enc/$(echo $ds)"
while :; do
  before=$(ls "$dir"/*.npz 2>/dev/null | wc -l)
  nice -n 5 .venv/bin/python scripts/01_extract_embeddings.py --encoder "$enc" --dataset "$ds" --out-dir "$out" --max-new 8 "$@" || { echo "extraction failed"; exit 1; }
  after=$(ls "$dir"/*.npz 2>/dev/null | wc -l)
  [ "$after" -gt "$before" ] || break
done
echo "DONE $enc $ds $after shards"
