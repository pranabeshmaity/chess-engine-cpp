// datagen.cpp: self-play data generation for training the NNUE evaluation.
//
// Each game starts from a few random moves (for variety), then the engine plays itself
// with a small fixed node budget per move. Every quiet position is written out with the
// search score (White's view, centipawns) and the final game result (1 / 0.5 / 0 for White):
//     <fen> | <score> | <result>
#include "datagen.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "movegen.h"
#include "search.h"

namespace {

void legal_moves(Position& pos, std::vector<Move>& out) {
    out.clear();
    MoveList list;
    generate_moves(pos, list, false);
    for (int i = 0; i < list.size; ++i) {
        Move m = list.moves[i].move;
        if (pos.make_move(m)) {
            pos.unmake_move(m);
            out.push_back(m);
        }
    }
}

}  // namespace

void datagen(int games, int nodes, unsigned long long seed, const std::string& path) {
    std::ofstream out(path, std::ios::app);
    std::mt19937_64 rng(seed);
    Searcher s;
    s.silent = true;
    s.tt.resize(16);
    std::vector<Move> moves;
    std::vector<std::pair<std::string, int>> records;
    long long written = 0;
    auto t0 = std::chrono::steady_clock::now();

    for (int g = 0; g < games; ++g) {
        Position pos;
        pos.set_fen(Position::START_FEN);
        int random_plies = 8 + int(rng() % 2);
        bool ok = true;
        for (int i = 0; i < random_plies && ok; ++i) {
            legal_moves(pos, moves);
            if (moves.empty()) ok = false;
            else pos.make_move(moves[rng() % moves.size()]);
        }
        if (!ok) continue;

        s.new_game();
        records.clear();
        double result = 0.5;
        int win_plies = 0, draw_plies = 0;
        bool discard = false;
        for (int ply = 0;; ++ply) {
            legal_moves(pos, moves);
            if (moves.empty()) {
                result = pos.in_check() ? (pos.side == WHITE ? 0.0 : 1.0) : 0.5;
                break;
            }
            if (pos.halfmove >= 100 || pos.is_repetition() || pos.insufficient_material() || ply >= 400) {
                result = 0.5;
                break;
            }
            SearchLimits lim;
            lim.nodes = U64(nodes);
            Move best = s.search(pos, lim);
            int score = s.last_score;
            int white_score = pos.side == WHITE ? score : -score;

            // Random openings can be lost outright; such games teach little.
            if (ply == 0 && std::abs(score) > 400) {
                discard = true;
                break;
            }
            // Keep quiet positions only: the net should learn positions, not tactics in flight.
            if (!pos.in_check() && !is_capture(best) && !is_promotion(best) && std::abs(score) < MATE_BOUND)
                records.emplace_back(pos.fen(), white_score);

            // Adjudicate clear wins and dead draws to save time.
            if (std::abs(score) >= 2000) {
                if (++win_plies >= 4) { result = white_score > 0 ? 1.0 : 0.0; break; }
            } else {
                win_plies = 0;
            }
            if (ply >= 80 && std::abs(score) <= 10) {
                if (++draw_plies >= 12) { result = 0.5; break; }
            } else {
                draw_plies = 0;
            }
            pos.make_move(best);
        }
        if (discard) continue;
        for (const auto& r : records) out << r.first << " | " << r.second << " | " << result << "\n";
        written += long(records.size());
        if ((g + 1) % 50 == 0) {
            double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("games %d  positions %lld  (%.0f pos/s)\n", g + 1, written, written / secs);
            std::fflush(stdout);
            out.flush();
        }
    }
}
