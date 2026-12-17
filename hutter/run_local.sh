#!/usr/bin/env bash
# Run the Hutter Prize test on your own machine. Free tools only.
#
#   bash hutter/run_local.sh enwik8          # about 6 minutes for ours, plus baselines
#   bash hutter/run_local.sh enwik9 24       # the real file: about an hour each way for ours
#
# Close heavy jobs first (GPU runs are fine; CPU jobs distort the time check).
# Set GEEKBENCH to your Geekbench 5 single-core score for an exact time budget (default 1400).
set -euo pipefail
FILE=${1:-enwik8}
MEMBITS=${2:-22}           # 22 = about 0.9 GB of tables; 24 = about 3.3 GB
GB5=${GEEKBENCH:-1400}
HERE=$(cd "$(dirname "$0")" && pwd)
DATA=${DATA:-$HERE/data}
mkdir -p "$DATA" "$HERE/results"

if [ ! -f "$DATA/$FILE" ]; then
  curl -L -o "$DATA/$FILE.zip" "http://mattmahoney.net/dc/$FILE.zip"
  (cd "$DATA" && unzip -o "$FILE.zip")
fi
cc -O2 -ffp-contract=off -o "$HERE/ac" "$HERE/ac.c" -lm

R="$HERE/results/$FILE-local.jsonl"
run() { python3 "$HERE/harness.py" run --input "$DATA/$FILE" --results "$R" --geekbench "$GB5" "$@" > /dev/null; echo "done: $2"; }

AC="$HERE/ac"
run --name "autocomplete-cm (both laws on, m$MEMBITS)" --compress "$AC c -m $MEMBITS {in} {out}" --decompress "$AC d {in} {out}" --decompressor "$HERE/ac.c"
run --name "autocomplete-cm (both laws off, m$MEMBITS)" --compress "$AC c -m $MEMBITS -s 0 -k 0 {in} {out}" --decompress "$AC d {in} {out}" --decompressor "$HERE/ac.c"
command -v xz >/dev/null && run --name "xz -9e" --compress 'xz -9e -c {in} > {out}' --decompress 'xz -d -c {in} > {out}' --decompressor-size 0
command -v zstd >/dev/null && run --name "zstd --ultra -22 --long=27" --compress 'zstd -q --ultra -22 --long=27 --single-thread -c {in} > {out}' --decompress 'zstd -q -d --long=27 -c {in} > {out}' --decompressor-size 0

python3 "$HERE/harness.py" report "$R"
