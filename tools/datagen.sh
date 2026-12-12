#!/usr/bin/env bash
# Generate NNUE training data on every CPU core in parallel.
# Usage: tools/datagen.sh [processes] [games_per_process] [nodes_per_move] [out_dir]
# Example (all cores, overnight): tools/datagen.sh 8 40000 5000 data
set -euo pipefail

P=${1:-$(nproc 2>/dev/null || sysctl -n hw.ncpu)}
G=${2:-20000}
N=${3:-5000}
OUT=${4:-data}
BIN=${BIN:-./build/sharpe-gambit}

mkdir -p "$OUT"
echo "running $P processes x $G games at $N nodes/move -> $OUT/"
for i in $(seq 1 "$P"); do
  "$BIN" datagen "$G" "$N" "$(( $(date +%s) * 100 + i ))" "$OUT/part$i.txt" > "$OUT/log$i.txt" &
done
wait
echo "positions: $(cat "$OUT"/part*.txt | wc -l)"
