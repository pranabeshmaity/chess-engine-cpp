#!/usr/bin/env bash
# One command for a full NNUE improvement round (leave it running overnight):
#   1. build the current engine as the baseline
#   2. self-play data on every core with the baseline
#   3. train a network on that data
#   4. build a candidate engine with the new network
#   5. gate: candidate vs baseline match; keep the network only if it is clearly stronger
#
# Run it again after an accepted round: the next data then comes from the NNUE engine,
# which is how each network bootstraps a better one.
#
# Usage: tools/overnight.sh [games_per_core] [nodes_per_move] [hidden] [epochs] [gate_games]
#   defaults: 60000 5000 256 20 200   (about 5M positions per core)
# Needs: python3 with numpy, scipy and chess  (python3 -m pip install numpy scipy chess)
set -euo pipefail
cd "$(dirname "$0")/.."

CORES=$(nproc 2>/dev/null || sysctl -n hw.ncpu)
GAMES=${1:-60000}
NODES=${2:-5000}
HIDDEN=${3:-256}
EPOCHS=${4:-20}
GATE=${5:-200}
PY=${PYTHON:-python3}
RUN="runs/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN"

"$PY" -c "import numpy, scipy, chess" 2>/dev/null || {
    echo "missing Python packages: run  $PY -m pip install numpy scipy chess"; exit 1; }

echo "[1/5] building baseline engine"
make -s clean && make -s
cp build/sharpe-gambit "$RUN/baseline"

echo "[2/5] self-play data: $CORES processes x $GAMES games, $NODES nodes per move"
BIN="$RUN/baseline" tools/datagen.sh "$CORES" "$GAMES" "$NODES" "$RUN/data"

echo "[3/5] training a $HIDDEN-neuron network for $EPOCHS epochs"
"$PY" tools/train_nnue.py "$RUN"/data/part*.txt --hidden "$HIDDEN" --epochs "$EPOCHS" \
    --cache "$RUN/cache" --save "$RUN/net.npz" --out "$RUN/net_data.h" | tee "$RUN/train.log"

echo "[4/5] building candidate engine"
if [ -f src/net_data.h ]; then cp src/net_data.h "$RUN/previous_net_data.h"; fi
cp "$RUN/net_data.h" src/net_data.h
make -s clean && make -s
cp build/sharpe-gambit "$RUN/candidate"

echo "[5/5] gate match: $GATE games"
CONC=$(( CORES / 2 > 0 ? CORES / 2 : 1 ))
"$PY" tools/match.py "$RUN/candidate" "$RUN/baseline" --games "$GATE" --tc 5+0.05 \
    --concurrency "$CONC" | tee "$RUN/gate.txt"
ELO=$(sed -n 's/.*Elo diff \([-+0-9]*\) .*/\1/p' "$RUN/gate.txt")

if [ -n "$ELO" ] && [ "$ELO" -gt 15 ]; then
    cp "$RUN/net_data.h" "nets/net-$(basename "$RUN").h"
    echo "ACCEPTED: new network is $ELO Elo stronger. It is now built into build/sharpe-gambit."
else
    echo "REJECTED: new network scored ${ELO:-?} Elo. Restoring the previous evaluation."
    if [ -f "$RUN/previous_net_data.h" ]; then cp "$RUN/previous_net_data.h" src/net_data.h; else rm -f src/net_data.h; fi
    make -s clean && make -s
fi
echo "run saved in $RUN"
