// search.cpp: principal variation search with the usual modern pruning, run on one or
// more threads (Lazy SMP).
//
//   iterative deepening + aspiration windows
//   negamax alpha-beta (PVS) with a shared lock-free transposition table
//   null-move pruning, reverse futility pruning, futility pruning,
//   late move pruning, late move reductions, internal iterative reduction,
//   check extension, mate distance pruning
//   quiescence search with SEE pruning
//   move ordering: TT move, good captures (MVV-LVA + SEE), killers, history
#include "search.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>

#include "eval.h"
#include "movegen.h"
#include "syzygy.h"

namespace {

const int SEE_VAL[7] = {100, 320, 330, 500, 950, 20000, 0};
int LMR[64][64];

// Selection sort step: brings the best remaining move to position i.
Move pick_next(MoveList& list, int i) {
    int best = i;
    for (int j = i + 1; j < list.size; ++j)
        if (list.moves[j].score > list.moves[best].score) best = j;
    std::swap(list.moves[i], list.moves[best]);
    return list.moves[i].move;
}

std::string score_str(int s) {
    if (s >= MATE_BOUND) return "mate " + std::to_string((MATE_SCORE - s + 1) / 2);
    if (s <= -MATE_BOUND) return "mate -" + std::to_string((MATE_SCORE + s) / 2);
    return "cp " + std::to_string(s);
}

}  // namespace

void init_search() {
    for (int d = 1; d < 64; ++d)
        for (int m = 1; m < 64; ++m) LMR[d][m] = int(0.75 + std::log(d) * std::log(m) / 2.25);
}

// Static exchange evaluation: material outcome of the capture sequence on the target
// square, assuming both sides always recapture with their least valuable piece.
int see(const Position& pos, Move m) {
    if (is_castle(m)) return 0;
    const int from = from_sq(m), to = to_sq(m);
    int gain[40], d = 0;
    U64 occ = pos.occupied;
    PieceType victim = flag_of(m) == EP_CAPTURE ? PAWN
                     : pos.board[to] == NO_PIECE ? NO_PIECE_TYPE : type_of(pos.board[to]);
    gain[0] = SEE_VAL[victim];
    PieceType apt = type_of(pos.board[from]);
    if (is_promotion(m)) {
        gain[0] += SEE_VAL[promo_type(m)] - SEE_VAL[PAWN];
        apt = promo_type(m);
    }
    if (flag_of(m) == EP_CAPTURE) occ ^= bit(to ^ 8);
    const U64 diag = pos.type_bb(BISHOP) | pos.type_bb(QUEEN);
    const U64 orth = pos.type_bb(ROOK) | pos.type_bb(QUEEN);
    U64 attackers = pos.attackers_to(to, occ);
    U64 from_set = bit(from);
    Color stm = pos.side;
    do {
        ++d;
        gain[d] = SEE_VAL[apt] - gain[d - 1];
        if (std::max(-gain[d - 1], gain[d]) < 0) break;
        attackers ^= from_set;
        occ ^= from_set;
        attackers |= ((bishop_attacks(to, occ) & diag) | (rook_attacks(to, occ) & orth)) & occ;
        attackers &= occ;
        stm = ~stm;
        from_set = 0;
        U64 mine = attackers & pos.colors[stm];
        if (mine)
            for (int pt = PAWN; pt <= KING; ++pt) {
                U64 b = mine & pos.pieces[make_piece(stm, PieceType(pt))];
                if (b) {
                    from_set = b & (~b + 1);
                    apt = PieceType(pt);
                    break;
                }
            }
    } while (from_set && d < 38);
    while (--d) gain[d - 1] = -std::max(-gain[d - 1], gain[d]);
    return gain[0];
}

// ---------------------------------------------------------------------------
// Worker: one search thread.
// ---------------------------------------------------------------------------

Worker::Worker(Searcher& o, int i) : owner(o), id(i) { clear(); }

void Worker::clear() {
    std::memset(killers, 0, sizeof(killers));
    std::memset(history, 0, sizeof(history));
}

void Worker::prepare() {
    for (auto& k : killers) k[0] = k[1] = NO_MOVE;
    for (auto& side : history)
        for (auto& row : side)
            for (int& h : row) h /= 2;
    nodes = 0;
    tb_hits.store(0, std::memory_order_relaxed);
    node_snapshot.store(0, std::memory_order_relaxed);
    best_move = NO_MOVE;
    best_score = 0;
    completed_depth = 0;
}

inline void Worker::count_node() {
    if ((++nodes & 1023) == 0) {
        node_snapshot.store(nodes, std::memory_order_relaxed);
        if (id == 0) owner.check_limits();
    }
}

void Worker::score_moves(const Position& pos, MoveList& list, Move tt_move, int ply) {
    for (int i = 0; i < list.size; ++i) {
        Move m = list.moves[i].move;
        int& s = list.moves[i].score;
        if (m == tt_move) {
            s = 10'000'000;
        } else if (is_capture(m)) {
            PieceType victim = flag_of(m) == EP_CAPTURE ? PAWN : type_of(pos.board[to_sq(m)]);
            PieceType attacker = type_of(pos.board[from_sq(m)]);
            int mvv_lva = SEE_VAL[victim] * 8 - SEE_VAL[attacker] / 16;
            s = (see(pos, m) >= 0 ? 2'000'000 : -2'000'000) + mvv_lva;
            if (is_promotion(m)) s += 100'000;
        } else if (is_promotion(m)) {
            s = promo_type(m) == QUEEN ? 1'900'000 : -3'000'000;
        } else if (m == killers[ply][0]) {
            s = 1'000'000;
        } else if (m == killers[ply][1]) {
            s = 990'000;
        } else {
            s = history[pos.side][from_sq(m)][to_sq(m)];
        }
    }
}

int Worker::qsearch(Position& pos, int alpha, int beta, int ply) {
    count_node();
    if (owner.stop.load(std::memory_order_relaxed)) return 0;
    seldepth = std::max(seldepth, ply);
    if (ply >= MAX_PLY - 1) return evaluate(pos);

    const bool in_check = pos.in_check();
    int best = -INF_SCORE, stand = -INF_SCORE;

    TTData e;
    const bool hit = pos.halfmove < 100 && owner.tt.probe(pos.key, e);
    Move tt_move = hit ? e.move : NO_MOVE;
    if (hit) {
        int s = TranspositionTable::from_tt(e.score, ply);
        if ((e.bound == BOUND_EXACT) || (e.bound == BOUND_LOWER && s >= beta) || (e.bound == BOUND_UPPER && s <= alpha))
            return s;
    }

    if (!in_check) {
        stand = hit ? e.eval : evaluate(pos);
        if (stand >= beta) return stand;
        if (stand > alpha) alpha = stand;
        best = stand;
    }

    MoveList list;
    generate_moves(pos, list, !in_check);
    score_moves(pos, list, tt_move, ply);
    int legal = 0;
    for (int i = 0; i < list.size; ++i) {
        Move m = pick_next(list, i);
        if (!in_check) {
            // Skip captures that lose material, and captures that cannot raise alpha.
            if (list.moves[i].score < 0) break;  // bad captures are sorted last
            if (!is_promotion(m)) {
                PieceType victim = flag_of(m) == EP_CAPTURE ? PAWN : type_of(pos.board[to_sq(m)]);
                if (stand + SEE_VAL[victim] + 200 <= alpha) continue;
            }
        }
        if (!pos.make_move(m)) continue;
        ++legal;
        int score = -qsearch(pos, -beta, -alpha, ply + 1);
        pos.unmake_move(m);
        if (owner.stop.load(std::memory_order_relaxed)) return 0;
        if (score > best) {
            best = score;
            if (score > alpha) {
                alpha = score;
                if (score >= beta) break;
            }
        }
    }
    if (in_check && legal == 0) return -MATE_SCORE + ply;
    return best;
}

int Worker::negamax(Position& pos, int depth, int alpha, int beta, int ply, bool allow_null) {
    pv_len[ply] = ply;
    const bool pv_node = beta - alpha > 1;
    const bool root = ply == 0;

    if (!root) {
        if (pos.halfmove >= 100 || pos.is_repetition() || pos.insufficient_material()) return 0;
        // Mate distance pruning: no line can beat a mate we have already found.
        alpha = std::max(alpha, -MATE_SCORE + ply);
        beta = std::min(beta, MATE_SCORE - ply - 1);
        if (alpha >= beta) return alpha;
    }

    const bool in_check = pos.in_check();
    if (in_check) ++depth;                       // check extension
    if (depth <= 0) return qsearch(pos, alpha, beta, ply);
    if (ply >= MAX_PLY - 1) return evaluate(pos);

    count_node();
    if (owner.stop.load(std::memory_order_relaxed)) return 0;
    seldepth = std::max(seldepth, ply);

    // Transposition table (shared by all threads).
    TTData e;
    const bool hit = owner.tt.probe(pos.key, e);
    Move tt_move = hit ? e.move : NO_MOVE;
    if (hit && !pv_node && e.depth >= depth) {
        int s = TranspositionTable::from_tt(e.score, ply);
        if ((e.bound == BOUND_EXACT) || (e.bound == BOUND_LOWER && s >= beta) || (e.bound == BOUND_UPPER && s <= alpha))
            return s;
    }

    // Endgame tablebases: the exact result replaces search and evaluation. A tablebase
    // win is a lower bound (a quicker mate may still be found), a loss an upper bound.
    // In PV nodes the search continues, but its score is clamped to the tablebase bounds.
    const int alpha_before_tb = alpha;
    int tb_floor = -INF_SCORE, tb_ceiling = INF_SCORE;
    if (!root && syzygy_largest()) {
        int tbs;
        if (syzygy_probe_wdl(pos, ply, tbs)) {
            tb_hits.fetch_add(1, std::memory_order_relaxed);
            Bound b = tbs > 1 ? BOUND_LOWER : tbs < -1 ? BOUND_UPPER : BOUND_EXACT;
            if (b == BOUND_EXACT || (b == BOUND_LOWER && tbs >= beta) || (b == BOUND_UPPER && tbs <= alpha))
                return tbs;
            if (pv_node) {
                if (b == BOUND_LOWER) {
                    tb_floor = tbs;
                    alpha = std::max(alpha, tbs);
                } else {
                    tb_ceiling = tbs;
                }
            }
        }
    }

    int eval = in_check ? -INF_SCORE : (hit ? e.eval : evaluate(pos));
    static_eval[ply] = eval;
    const bool improving = !in_check && ply >= 2 && eval > static_eval[ply - 2];

    if (!pv_node && !in_check) {
        // Reverse futility pruning: far above beta near the leaves, assume a cut-off.
        if (depth <= 7 && eval - 80 * (depth - improving) >= beta && eval < MATE_BOUND) return eval;

        // Null move pruning: let the opponent move twice; if we are still above beta, cut.
        if (allow_null && depth >= 3 && eval >= beta && pos.non_pawn_material(pos.side)) {
            int r = 3 + depth / 4 + std::min((eval - beta) / 200, 3);
            pos.make_null();
            int s = -negamax(pos, depth - 1 - r, -beta, -beta + 1, ply + 1, false);
            pos.unmake_null();
            if (owner.stop.load(std::memory_order_relaxed)) return 0;
            if (s >= beta) return s >= MATE_BOUND ? beta : s;
        }
    }

    // Internal iterative reduction: no hash move to try first, so search a bit shallower.
    if (depth >= 4 && tt_move == NO_MOVE) --depth;

    MoveList list;
    generate_moves(pos, list, false);
    score_moves(pos, list, tt_move, ply);

    const int orig_alpha = alpha_before_tb;
    int best = tb_floor, legal = 0, quiets_tried = 0;
    Move best_move = NO_MOVE;
    Move quiets[256];
    bool skip_quiets = false;

    for (int i = 0; i < list.size; ++i) {
        Move m = pick_next(list, i);
        const bool quiet = !is_capture(m) && !is_promotion(m);

        if (!root && best > -MATE_BOUND) {
            if (quiet) {
                if (skip_quiets) continue;
                // Late move pruning: after enough quiet moves at low depth, stop trying them.
                if (!pv_node && !in_check && depth <= 8 && quiets_tried >= (3 + depth * depth) / (improving ? 1 : 2)) {
                    skip_quiets = true;
                    continue;
                }
                // Futility pruning: static eval too far below alpha for a quiet move to help.
                if (!pv_node && !in_check && depth <= 8 && eval + 100 + 90 * depth <= alpha) {
                    skip_quiets = true;
                    continue;
                }
            } else if (!pv_node && depth <= 6 && list.moves[i].score < 0 && see(pos, m) < -100 * depth) {
                continue;  // clearly losing capture
            }
        }

        if (!pos.make_move(m)) continue;
        ++legal;
        if (quiet) quiets[quiets_tried++] = m;
        const bool gives_check = pos.in_check();

        int new_depth = depth - 1;
        int score;
        if (legal == 1) {
            score = -negamax(pos, new_depth, -beta, -alpha, ply + 1, true);
        } else {
            // Late move reductions: later quiet moves are probably worse, search them shallower.
            int r = 0;
            if (depth >= 3 && quiet && !in_check) {
                r = LMR[std::min(depth, 63)][std::min(legal, 63)];
                if (pv_node) --r;
                if (gives_check) --r;
                if (m == killers[ply][0] || m == killers[ply][1]) --r;
                if (!improving) ++r;
                r -= history[~pos.side][from_sq(m)][to_sq(m)] / 8192;
                r = std::clamp(r, 0, new_depth - 1);
            }
            score = -negamax(pos, new_depth - r, -alpha - 1, -alpha, ply + 1, true);
            if (score > alpha && r > 0) score = -negamax(pos, new_depth, -alpha - 1, -alpha, ply + 1, true);
            if (score > alpha && score < beta) score = -negamax(pos, new_depth, -beta, -alpha, ply + 1, true);
        }
        pos.unmake_move(m);
        if (owner.stop.load(std::memory_order_relaxed)) return 0;

        if (score > best) {
            best = score;
            if (score > alpha) {
                alpha = score;
                best_move = m;
                pv[ply][ply] = m;
                for (int j = ply + 1; j < pv_len[ply + 1]; ++j) pv[ply][j] = pv[ply + 1][j];
                pv_len[ply] = std::max(pv_len[ply + 1], ply + 1);
                if (score >= beta) {
                    if (quiet) {
                        if (killers[ply][0] != m) {
                            killers[ply][1] = killers[ply][0];
                            killers[ply][0] = m;
                        }
                        // History with "gravity": rewards the cut move, punishes the quiets tried before it.
                        int bonus = std::min(16 * depth * depth, 1600);
                        auto update = [&](Move q, int b) {
                            int& h = history[pos.side][from_sq(q)][to_sq(q)];
                            h += b - h * std::abs(b) / 16384;
                        };
                        update(m, bonus);
                        for (int q = 0; q < quiets_tried - 1; ++q) update(quiets[q], -bonus);
                    }
                    break;
                }
            }
        }
    }

    if (legal == 0) return in_check ? -MATE_SCORE + ply : 0;
    best = std::min(best, tb_ceiling);

    Bound bound = best >= beta ? BOUND_LOWER : alpha > orig_alpha ? BOUND_EXACT : BOUND_UPPER;
    owner.tt.store(pos.key, best_move, TranspositionTable::to_tt(best, ply), in_check ? 0 : eval, depth, bound);
    return best;
}

void Worker::run(Position pos, int max_depth) {
    int score = 0;
    // Helper threads start one depth later on odd ids so the threads do not move in lockstep.
    for (int depth = 1 + (id % 2); depth <= max_depth; ++depth) {
        seldepth = 0;
        int delta = 25;
        int alpha = -INF_SCORE, beta = INF_SCORE;
        if (depth >= 5) {
            alpha = std::max(score - delta, -INF_SCORE);
            beta = std::min(score + delta, INF_SCORE);
        }
        int s;
        for (;;) {  // aspiration window: widen and re-search when the score falls outside
            s = negamax(pos, depth, alpha, beta, 0, false);
            if (owner.stop.load(std::memory_order_relaxed)) break;
            if (s <= alpha) {
                beta = (alpha + beta) / 2;
                alpha = std::max(s - delta, -INF_SCORE);
            } else if (s >= beta) {
                beta = std::min(s + delta, INF_SCORE);
            } else {
                break;
            }
            delta += delta / 2;
        }
        const bool stopped = owner.stop.load(std::memory_order_relaxed);
        if (stopped && depth > 1) break;
        score = s;
        if (pv_len[0] > 0 && pv[0][0] != NO_MOVE) best_move = pv[0][0];
        best_score = score;
        completed_depth = depth;

        if (id == 0) {
            if (!owner.silent) owner.report(*this, depth, seldepth, score, pv[0], pv_len[0]);
            if (stopped) break;
            long ms = owner.elapsed_ms();
            if (owner.soft_limit && ms >= owner.soft_limit * 6 / 10) break;  // next depth would not finish
        } else if (stopped) {
            break;
        }
    }
    if (id == 0) owner.stop = true;  // main thread is done: stop the helpers
}

// ---------------------------------------------------------------------------
// Searcher: owns the threads, the shared table and the clock.
// ---------------------------------------------------------------------------

Searcher::Searcher() { set_threads(1); }
Searcher::~Searcher() = default;

void Searcher::set_threads(int n) {
    n = std::max(1, std::min(n, 256));
    workers.clear();
    for (int i = 0; i < n; ++i) workers.push_back(std::make_unique<Worker>(*this, i));
}

void Searcher::new_game() {
    tt.clear();
    for (auto& w : workers) w->clear();
}

long Searcher::elapsed_ms() const {
    return long(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count());
}

U64 Searcher::total_nodes() const {
    U64 n = workers[0]->nodes;
    for (size_t i = 1; i < workers.size(); ++i) n += workers[i]->node_snapshot.load(std::memory_order_relaxed);
    return n;
}

void Searcher::check_limits() {
    if ((hard_limit && elapsed_ms() >= hard_limit) || (node_limit && total_nodes() >= node_limit)) stop = true;
}

void Searcher::report(const Worker& w, int depth, int sel, int score, const Move* line, int len) const {
    long ms = elapsed_ms();
    U64 n = total_nodes();
    U64 tb = 0;
    for (const auto& x : workers) tb += x->tb_hits.load(std::memory_order_relaxed);
    (void)w;
    std::string out = "info depth " + std::to_string(depth) + " seldepth " + std::to_string(sel) +
                      " score " + score_str(score) + " nodes " + std::to_string(n) +
                      " nps " + std::to_string(ms > 0 ? n * 1000 / ms : n) + " time " + std::to_string(ms) +
                      " hashfull " + std::to_string(tt.hashfull()) + " tbhits " + std::to_string(tb) + " pv";
    for (int j = 0; j < len; ++j) out += " " + move_to_uci(line[j]);
    std::printf("%s\n", out.c_str());
    std::fflush(stdout);
}

Move Searcher::search(Position& pos, const SearchLimits& lim) {
    start = std::chrono::steady_clock::now();
    stop = false;
    node_limit = lim.nodes;
    soft_limit = hard_limit = 0;

    // Time management.
    if (lim.movetime > 0) {
        soft_limit = hard_limit = std::max(1, lim.movetime - move_overhead);
    } else if (lim.time[pos.side] >= 0 && !lim.infinite) {
        long t = std::max(1, lim.time[pos.side] - move_overhead);
        long inc = lim.inc[pos.side];
        long mtg = lim.movestogo > 0 ? std::min(lim.movestogo, 40) : 30;
        long optimum = t / mtg + inc * 3 / 4;
        soft_limit = std::max(1L, std::min(optimum, t / 2));
        hard_limit = std::max(1L, std::min(optimum * 4, t * 3 / 5));
    }

    for (auto& w : workers) w->prepare();

    // Fallback: first legal move, in case the search is stopped immediately.
    Move fallback = NO_MOVE;
    {
        MoveList list;
        generate_moves(pos, list, false);
        for (int i = 0; i < list.size && fallback == NO_MOVE; ++i)
            if (pos.make_move(list.moves[i].move)) {
                pos.unmake_move(list.moves[i].move);
                fallback = list.moves[i].move;
            }
    }

    // Tablebase position at the root: play the move the tables say is best.
    if (!lim.infinite && syzygy_largest()) {
        int tbs;
        Move tbm = syzygy_probe_root(pos, tbs);
        if (tbm != NO_MOVE) {
            nodes = 0;
            last_score = tbs;
            if (!silent) {
                std::printf("info depth 1 score cp %d nodes 0 tbhits 1 pv %s\n", tbs, move_to_uci(tbm).c_str());
                std::fflush(stdout);
            }
            return tbm;
        }
    }

    std::vector<std::thread> helpers;
    for (size_t i = 1; i < workers.size(); ++i)
        helpers.emplace_back([this, i, &pos, &lim]() { workers[i]->run(pos, lim.depth); });
    workers[0]->run(pos, lim.depth);
    stop = true;
    for (auto& t : helpers) t.join();

    nodes = 0;
    for (auto& w : workers) nodes += w->nodes;
    const Worker& main = *workers[0];
    last_score = main.best_score;
    return main.best_move != NO_MOVE ? main.best_move : fallback;
}
