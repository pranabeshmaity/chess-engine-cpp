#!/usr/bin/env python3
"""Play a match between two UCI engines and report the score with an Elo estimate.

Each opening is played twice with colours swapped, so neither side gets an easier set.

Examples
  python3 tools/match.py build/sharpe-gambit stockfish --opp-elo 2000 --games 40 --tc 5+0.05
  python3 tools/match.py build/sharpe-gambit build/sharpe-gambit-old --games 200 --tc 2+0.02

Needs:  pip install chess
"""
import argparse
import math
import multiprocessing as mp
import random
import time

import chess
import chess.engine

# Short, common opening lines (UCI moves) so games do not all start the same way.
OPENINGS = [
    "e2e4 e7e5 g1f3 b8c6", "e2e4 c7c5 g1f3 d7d6", "e2e4 c7c5 g1f3 b8c6", "e2e4 e7e6 d2d4 d7d5",
    "e2e4 c7c6 d2d4 d7d5", "e2e4 d7d6 d2d4 g8f6", "e2e4 e7e5 f1c4 g8f6", "e2e4 d7d5 e4d5 d8d5",
    "d2d4 d7d5 c2c4 e7e6", "d2d4 d7d5 c2c4 c7c6", "d2d4 g8f6 c2c4 g7g6", "d2d4 g8f6 c2c4 e7e6",
    "d2d4 g8f6 g1f3 d7d5", "d2d4 f7f5 g2g3 g8f6", "c2c4 e7e5 b1c3 g8f6", "c2c4 c7c5 g1f3 b8c6",
    "g1f3 d7d5 g2g3 g8f6", "g1f3 g8f6 c2c4 g7g6", "e2e4 g7g6 d2d4 f8g7", "d2d4 d7d5 g1f3 g8f6",
    "e2e4 e7e5 g1f3 g8f6", "e2e4 c7c5 b1c3 b8c6", "d2d4 g8f6 c2c4 c7c5", "b2b3 e7e5 c1b2 b8c6",
]


def play_game(args):
    eng_a, eng_b, opp_elo, opening, a_white, base, inc, hash_mb, threads_a, threads_b = args
    a = chess.engine.SimpleEngine.popen_uci(eng_a)
    b = chess.engine.SimpleEngine.popen_uci(eng_b)
    try:
        for e, th in ((a, threads_a), (b, threads_b)):
            if "Hash" in e.options:
                e.configure({"Hash": hash_mb})
            if "Threads" in e.options:
                e.configure({"Threads": th})
        if opp_elo:
            b.configure({"UCI_LimitStrength": True, "UCI_Elo": opp_elo})
        board = chess.Board()
        for u in opening.split():
            board.push_uci(u)
        clocks = {chess.WHITE: base, chess.BLACK: base}
        white, black = (a, b) if a_white else (b, a)
        result = None
        while not board.is_game_over(claim_draw=True) and board.ply() < 400:
            eng = white if board.turn == chess.WHITE else black
            limit = chess.engine.Limit(white_clock=clocks[chess.WHITE], black_clock=clocks[chess.BLACK],
                                       white_inc=inc, black_inc=inc)
            t0 = time.perf_counter()
            r = eng.play(board, limit)
            spent = time.perf_counter() - t0
            clocks[board.turn] += inc - spent
            if clocks[board.turn] < 0:  # flag fall: the side that ran out of time loses
                a_flagged = (board.turn == chess.WHITE) == a_white
                result = (0.0, "A on time") if a_flagged else (1.0, "B on time")
                break
            board.push(r.move)
        if result is not None:
            return result
        o = board.outcome(claim_draw=True)
        if o is None or o.winner is None:
            return 0.5, ""
        return (1.0 if (o.winner == chess.WHITE) == a_white else 0.0), ""
    finally:
        a.quit()
        b.quit()


def elo(score):
    score = min(max(score, 1e-3), 1 - 1e-3)
    return -400 * math.log10(1 / score - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine_a")
    ap.add_argument("engine_b")
    ap.add_argument("--opp-elo", type=int, default=0, help="limit engine_b with UCI_Elo (Stockfish)")
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--tc", default="5+0.05", help="base seconds + increment seconds")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--hash", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads-a", type=int, default=1)
    ap.add_argument("--threads-b", type=int, default=1)
    args = ap.parse_args()

    base, inc = (float(x) for x in args.tc.split("+"))
    rng = random.Random(args.seed)
    jobs = []
    for _ in range(args.games // 2):
        op = rng.choice(OPENINGS)
        jobs.append((args.engine_a, args.engine_b, args.opp_elo, op, True, base, inc, args.hash, args.threads_a, args.threads_b))
        jobs.append((args.engine_a, args.engine_b, args.opp_elo, op, False, base, inc, args.hash, args.threads_a, args.threads_b))

    scores, reasons = [], []
    with mp.Pool(args.concurrency) as pool:
        for s, why in pool.imap_unordered(play_game, jobs):
            scores.append(s)
            reasons.append(why)
    n = len(scores)
    w, d, l = scores.count(1.0), scores.count(0.5), scores.count(0.0)
    m = sum(scores) / n
    var = (w * (1 - m) ** 2 + d * (0.5 - m) ** 2 + l * m ** 2) / n
    se = math.sqrt(var / n)
    opp = f"{args.engine_b} (UCI_Elo {args.opp_elo})" if args.opp_elo else args.engine_b
    print(f"{args.engine_a} vs {opp}, tc {args.tc}: +{w} ={d} -{l}  score {m:.3f}  "
          f"Elo diff {elo(m):+.0f} (95% CI {elo(m - 1.96 * se):+.0f} .. {elo(m + 1.96 * se):+.0f})  "
          f"time losses: A {reasons.count('A on time')}, B {reasons.count('B on time')}")


if __name__ == "__main__":
    main()
