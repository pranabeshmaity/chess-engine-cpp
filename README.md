# SharpeGambit

A UCI chess engine written from scratch in C++17: bitboard move generation, alpha-beta search with modern pruning, multithreaded search (Lazy SMP) over a lock-free hash table, Syzygy endgame tablebases, a hand-crafted evaluation, and a complete NNUE (neural network) pipeline from self-play data generation to quantised integer inference. About 1.6 million positions per second per core, and no opening book. The only third-party code is the MIT-licensed Fathom tablebase prober (see Credits).

In blitz matches against Stockfish locked to fixed Elo levels it scores at roughly **2650 on Stockfish's Elo scale** (details and caveats below).

The project started after the Winter of Quants Chessbot League at IIT Bombay, where the bot had to be pure Python. Python topped out around 50,000 positions per second; this engine was built to see what the same ideas can do when speed is no longer the bottleneck.

## Strength

Matches against Stockfish 16 with `UCI_LimitStrength`, time control 5 s + 0.05 s per move, one thread each, openings from a fixed list played with both colours (`tools/match.py`):

| Opponent | Games | W / D / L | Score |
|---|---|---|---|
| Stockfish, UCI_Elo 2000 | 20 | 17 / 2 / 1 | 90% |
| Stockfish, UCI_Elo 2500 | 24 | 14 / 5 / 5 | 69% |
| Stockfish, UCI_Elo 2800 | 24 | 6 / 7 / 11 | 40% |

A maximum-likelihood fit over all 68 games gives **about 2660, with a 95% interval of 2550 to 2760**. A bullet check (1 s + 0.01 s, 12 games against UCI_Elo 2400) scored 62.5% with no losses on time. These matches were single-threaded.

**Multithreading.** 2 threads against 1 thread (same engine, 2 s + 0.02 s, 40 games): **+17 =20 -3, 67.5%, about +127 Elo** (95% interval +56 to +210), no losses on time. More cores add more.

Caveats: these samples are small, Stockfish's `UCI_Elo` is calibrated at longer time controls, and engine ratings are not the same thing as FIDE ratings against humans. Treat the number as a rough guide, not a rating.

## Features

**Board and move generation**
- Bitboards with magic bitboards for sliding pieces (magics found at start-up by a seeded random search, so none are hard-coded)
- Pseudo-legal generation, legality checked on make; incremental Zobrist hashing
- Verified against the standard perft suite (see Testing)

**Search**
- Iterative deepening with aspiration windows
- Principal variation search (negamax alpha-beta)
- Transposition table with depth-preferred replacement and mate-score adjustment
- Null-move pruning, reverse futility pruning, futility pruning, late move pruning
- Late move reductions (log formula, adjusted by history, killers, checks and the "improving" flag)
- Internal iterative reduction, check extension, mate distance pruning
- Quiescence search with static exchange evaluation (SEE) and delta pruning
- Move ordering: hash move, good captures (MVV-LVA with SEE), killer moves, history heuristic with gravity
- Repetition, 50-move rule and insufficient material detection

**Evaluation** (tapered between middlegame and endgame)
- Material and piece-square tables generated from simple rules (centralisation, pawn advancement, king shelter)
- Mobility (squares not attacked by enemy pawns), bishop pair, rooks on open and semi-open files
- Pawn structure: passed, isolated and doubled pawns
- King pawn shield, endgame "mop-up" term to convert won endings, drawish-material scaling

**Parallel search**
- Lazy SMP: every thread searches the same position with its own history and killer tables; they share only the transposition table, so one thread's results speed up the others
- Lock-free transposition table (Hyatt's XOR trick on relaxed atomics): concurrent writes can never produce a corrupted entry, and there are no locks on the hot path
- Helper threads start on staggered depths so they do not move in lockstep; the main thread owns the clock and the final move
- Checked with ThreadSanitizer (no data races) and a 2-thread vs 1-thread match (see Strength)

**Endgame tablebases**
- Syzygy WDL probes inside the search (positions right after a capture or pawn move), with principal-variation scores clamped to the tablebase bounds
- DTZ probe at the root: with 7 or fewer pieces the engine plays the move that keeps the best result and respects the 50-move rule
- `tbhits` reported in UCI output

**Engineering**
- Full UCI support (`go wtime/btime/winc/binc/movestogo/movetime/depth/nodes/infinite`, `stop`, `Hash`, `Threads`, `SyzygyPath`, `Move Overhead`, `UseNNUE`)
- Time management with soft and hard limits
- Deterministic `bench` command for regression checks, `go perft N`, `d`, `eval`
- CI on Linux and macOS (build, perft, bench, UCI smoke test); clean under AddressSanitizer, UBSan and ThreadSanitizer

## Neural network evaluation (NNUE)

Version 0.2 added an efficiently updatable neural network (NNUE) that replaces the hand-crafted evaluation. Everything is built in this repo: the data comes from the engine's own games, the trainer is plain NumPy/SciPy with hand-written backpropagation, and inference is integer-only C++.

**Architecture.** `(768 -> H) x 2 -> SCReLU -> 1`. The 768 inputs are 12 piece types times 64 squares. Each side gets its own view of the board (own pieces first, board flipped for Black), so one weight matrix serves both perspectives. The side to move's half is placed first.

**Why it is fast.** The first layer (the accumulator) is not recomputed per position. A move only adds and subtracts two or three weight columns, and unmaking a move restores a saved copy. Weights are quantised to int16 (scales 255 and 64), the accumulator updates are int16 adds that the compiler vectorises, and the output layer uses the `(v * w) * v` trick so SCReLU fits in 32-bit integer maths.

**Pipeline.**

```bash
# 1. self-play data: <fen> | <search score> | <game result>
./build/sharpe-gambit datagen 100000 5000 1 data.txt   # one process
tools/datagen.sh 8 40000 5000 data                      # or every core in parallel

# 2. train and export src/net_data.h (target = 0.75 * sigmoid(score/400) + 0.25 * result)
python3 tools/train_nnue.py data.txt --hidden 128 --epochs 20 --out src/net_data.h

# 3. rebuild: the network is compiled into the binary
make clean && make
```

If `src/net_data.h` is missing the engine builds with the hand-crafted evaluation only. With a network built in, the UCI option `UseNNUE` switches between the two.

**Checks.** The quantised C++ output is compared against the float model in Python on sample positions (agreement within a few centipawns), the NNUE code paths run clean under AddressSanitizer and UBSan, and a new network only replaces the old evaluation after winning a head-to-head match.

**Status of the first network.** Trained on 1.32 million positions from 5,000-node self-play games (256 hidden neurons, 30 epochs, validation loss 0.0045). It evaluates sensibly (a queen up is about +990 cp, the start position about +20 cp) and only costs about 15% in speed. Against the hand-crafted evaluation at 2 s + 0.02 s it scored **25% (+7 =6 -27, about -190 Elo, 40 games)**, so it did not pass the gate and the default build still uses the hand-crafted evaluation. That result is expected at this data size: NNUE engines are usually trained on tens to hundreds of millions of positions. The network is kept in `nets/experimental-256.h` (copy it to `src/net_data.h` and rebuild to try it).

**Training at scale.** The trainer converts each data file once (in parallel, one process per file) into memory-mapped `.npy` arrays and streams shuffled chunks from disk, so 50M+ positions train in a few GB of RAM. Training can resume from saved weights (`--init`).

**One-command improvement round.** `tools/overnight.sh` builds the current engine, generates self-play data on every core, trains a network, builds a candidate and plays a gate match against the baseline. The network is kept only if it wins by more than 15 Elo; otherwise the previous evaluation is restored. After an accepted round, the next run's data comes from the NNUE engine itself, so each network bootstraps a better one.

```bash
python3 -m pip install numpy scipy chess
tools/overnight.sh                     # defaults: 60000 games per core, 5000 nodes, 256 neurons, 20 epochs, 200 gate games
```

## Build

Needs a C++17 compiler (GCC, Clang or Apple Clang).

```bash
# with CMake
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/sharpe-gambit

# or with make
make            # builds build/sharpe-gambit
make test       # perft suite + bench
```

The build optimises for the current CPU (`-march=native`, or `-mcpu=native` on Apple Silicon). Pass `-DNATIVE=OFF` to CMake for a portable binary.

## Usage

SharpeGambit speaks UCI, so it works with any chess GUI: add the binary as an engine in Cute Chess, Arena, En Croissant or BanksiaGUI. It can also play on lichess through lichess-bot.

From a terminal:

```
$ ./build/sharpe-gambit
uci
position startpos moves e2e4 e7e5
go movetime 1000
info depth 21 seldepth 30 score cp 6 nodes 1292312 nps 1892111 ... pv g1f3 b8c6 d2d4 ...
bestmove g1f3
```

Useful options:

```
setoption name Threads value 8
setoption name Hash value 256
setoption name SyzygyPath value /path/to/syzygy
```

Syzygy files are free to download (for example from tablebase.lichess.ovh or syzygy-tables.info). The 3-, 4- and 5-piece set is about 1 GB, 6 pieces about 150 GB.

Extra commands: `d` (print the board), `eval` (static evaluation), `go perft 5`, `bench [depth]`. Running `./build/sharpe-gambit bench` from the shell prints the node count and speed.

## Testing

**Perft.** `tests/perft_test.cpp` counts every leaf of the move tree to a fixed depth and compares the result with published values. Any bug in castling, en passant, promotions or check handling shows up as a wrong count.

| Position | Depth | Nodes |
|---|---|---|
| Start position | 5 | 4,865,609 |
| Kiwipete | 4 | 4,085,603 |
| Position 3 | 5 | 674,624 |
| Position 4 | 4 | 422,333 |
| Position 5 | 4 | 2,103,487 |
| Position 6 | 4 | 3,894,594 |

All six match, at about 32 million nodes per second.

**Bench.** `bench 13` searches ten fixed positions and must report **973690 nodes**. Any change to search or evaluation changes this number, which makes accidental behaviour changes easy to spot.

**Matches.** `tools/match.py` plays two UCI engines against each other and reports the score with an Elo estimate and 95% confidence interval:

```bash
pip install chess
python3 tools/match.py build/sharpe-gambit stockfish --opp-elo 2500 --games 40 --tc 5+0.05
python3 tools/match.py build/sharpe-gambit build/sharpe-gambit-old --games 400 --tc 2+0.02
```

## Project layout

```
src/
  types.h          moves, pieces, squares, score constants
  bitboard.*       attack tables and magic bitboards
  position.*       board state, FEN, make/unmake, Zobrist keys, repetition
  movegen.*        move generation and perft
  eval.*           hand-crafted tapered evaluation (and the NNUE switch)
  nnue.*           neural network inference with incremental accumulators
  datagen.*        self-play training data generation
  tt.*             transposition table
  search.*         Lazy SMP threads, iterative deepening, PVS, pruning, quiescence, SEE, time management
  syzygy.*         tablebase probing (wraps Fathom)
  uci.*            UCI protocol and bench
  main.cpp
tests/perft_test.cpp
tools/match.py
tools/train_nnue.py   NNUE trainer (NumPy/SciPy) and C++ header exporter
tools/datagen.sh      parallel self-play data generation
tools/overnight.sh    full NNUE round: data, training, candidate build, gate match
third_party/fathom/   Syzygy prober (MIT)
nets/                 trained networks (experimental)
```

## How the search works, in one paragraph

The engine searches one move deep, then two, then three, and so on until its time runs out, always keeping the best move from the last finished depth. Each search is alpha-beta: once a move is proven good enough for the opponent to avoid this line, the rest of the moves are skipped. Most of the speed comes from trying the best moves first (the move stored in the hash table, then winning captures, then moves that caused cut-offs elsewhere) and from searching moves that look unpromising less deeply, re-searching them only if they surprise. At the end of every line a quiescence search resolves pending captures so positions are only evaluated when they are quiet.

## Roadmap

- [ ] SPRT testing for every change (fastchess or OpenBench) instead of fixed-length matches
- [ ] King safety (attack units), counter-move and continuation history
- [ ] Tune evaluation weights on self-play data (Texel tuning)
- [x] NNUE pipeline: self-play data generation, NumPy trainer, quantised incremental inference
- [ ] Train a network that beats the hand-crafted evaluation (needs far more data, see above)
- [x] Lazy SMP multithreading with a lock-free transposition table
- [x] Syzygy endgame tablebases
- [ ] Chess960 support

## Credits

- Syzygy tablebases were created by Ronald de Man. Probing uses **Fathom** (MIT licence; Ronald de Man, basil00, Jon Dart), included unmodified in `third_party/fathom` with its licence file.
- Perft reference counts come from the Chess Programming Wiki.
- Everything else in this repository was written for this project.

## License

MIT, see [LICENSE](LICENSE). Fathom keeps its own MIT licence (`third_party/fathom/LICENSE`).
