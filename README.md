# SharpeGambit

A UCI chess engine written from scratch in C++17. It searches about 1.6 million positions per second per core, scales across all CPU cores, plays perfect endgames with Syzygy tablebases, and includes a full pipeline for training its own neural network evaluation (NNUE).

It started after the Winter of Quants Chessbot League at IIT Bombay, where the bot had to be pure Python. This engine takes the same ideas without the speed limit.

## Highlights

- **Search:** alpha-beta (PVS) with iterative deepening, transposition table, null-move pruning, late move reductions, quiescence search with SEE
- **Speed:** magic bitboards, incremental Zobrist hashing, move generation verified with perft
- **Multithreading:** Lazy SMP over a lock-free hash table (XOR trick on relaxed atomics), checked with ThreadSanitizer
- **Endgames:** Syzygy tablebase probing
- **NNUE:** self-play data generation, NumPy trainer with hand-written backprop, int16 quantised inference with incremental updates
- **Testing:** perft suite, deterministic bench, match script with Elo confidence intervals, CI on Linux and macOS

## Strength

Against Stockfish 16 limited to fixed Elo levels (5 s + 0.05 s, one thread, 68 games) it plays at about **2650 on Stockfish's Elo scale** (95% range 2550 to 2760). A second thread adds about **+127 Elo** (40 games). These are small blitz samples, so treat them as rough guides, not ratings.

## Build and run

```bash
make && make test          # perft suite + bench
./build/sharpe-gambit      # UCI mode, works in any chess GUI
```

```
setoption name Threads value 8
setoption name Hash value 1024
setoption name SyzygyPath value /path/to/syzygy
```

## Neural network

The engine plays with an NNUE network trained on about 52 million positions from its own self-play games. In a 200-game gate match (5 s + 0.05 s) it beat the hand-crafted evaluation **+174 =21 -5, about +430 Elo** (95% range +369 to +519). Gains against an engine's own older version usually shrink against other engines, so this is not an absolute rating.

To train the next network, with data from this NNUE engine:

```bash
pip install numpy scipy "chess==1.11.2"
tools/overnight.sh
```

## Layout

```
src/          board, move generation, search, evaluation, NNUE, tablebases, UCI
tests/        perft correctness tests
tools/        match runner, data generation, NNUE trainer, overnight pipeline
third_party/  Fathom tablebase prober (MIT)
```

## Credits and license

MIT licence. Syzygy probing uses Fathom (MIT; Ronald de Man, basil00, Jon Dart), included unmodified in `third_party/fathom` with its licence.