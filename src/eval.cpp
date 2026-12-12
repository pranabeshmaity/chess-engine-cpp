// eval.cpp: hand-crafted evaluation.
//
// Every term has a middlegame (mg) and endgame (eg) weight; the final score blends the
// two by game phase (how much non-pawn material is left). Piece-square tables are not
// typed in by hand: they are generated from a few simple rules (centralisation, pawn
// advancement, king shelter), which keeps the evaluation small and easy to reason about.
#include "eval.h"

#include <algorithm>
#include <cstdlib>

namespace {

struct Score {
    int mg = 0, eg = 0;
    void add(int m, int e) { mg += m; eg += e; }
};

const int MG_VAL[6] = {100, 320, 330, 500, 950, 0};
const int EG_VAL[6] = {120, 300, 320, 540, 1000, 0};
const int PHASE_W[6] = {0, 1, 1, 2, 4, 0};   // full middlegame = 24

int PST_MG[6][64], PST_EG[6][64];             // from White's view; Black uses flip_sq
U64 SHIELD[2][64];
int CENTRE_DIST[64];                          // Manhattan distance to the centre (0..6)

const int PASSED_MG[8] = {0, 5, 8, 14, 24, 40, 60, 0};
const int PASSED_EG[8] = {0, 10, 16, 30, 50, 80, 120, 0};

int centre(int sq) {  // 0 on the edge, 3 on the four central squares
    int f = file_of(sq), r = rank_of(sq);
    return 3 - std::max(std::abs(2 * f - 7), std::abs(2 * r - 7)) / 2;
}

// Bitboard of squares attacked by all pawns of one colour.
U64 pawn_attacks(U64 pawns, Color c) {
    if (c == WHITE) return ((pawns << 7) & ~FILE_H_BB) | ((pawns << 9) & ~FILE_A_BB);
    return ((pawns >> 9) & ~FILE_H_BB) | ((pawns >> 7) & ~FILE_A_BB);
}

Score eval_side(const Position& pos, Color c, int& phase, int& material) {
    Score s;
    const Color them = ~c;
    const U64 own = pos.colors[c];
    const U64 occ = pos.occupied;
    const U64 my_pawns = pos.pieces_of(c, PAWN);
    const U64 their_pawns = pos.pieces_of(them, PAWN);
    const U64 safe = ~own & ~pawn_attacks(their_pawns, them);
    auto rel = [c](int sq) { return c == WHITE ? sq : flip_sq(sq); };

    // Pawns: table, isolated, doubled, passed.
    U64 b = my_pawns;
    while (b) {
        int sq = pop_lsb(b), r = rel(sq);
        s.add(PST_MG[PAWN][r], PST_EG[PAWN][r]);
        if (!(my_pawns & ADJACENT_FILES[file_of(sq)])) s.add(-10, -14);
        if (my_pawns & FORWARD_FILE[c][sq]) s.add(-8, -18);
        if (!(their_pawns & PASSED_MASK[c][sq])) s.add(PASSED_MG[rank_of(r)], PASSED_EG[rank_of(r)]);
        material += 100;
    }

    b = pos.pieces_of(c, KNIGHT);
    while (b) {
        int sq = pop_lsb(b), r = rel(sq);
        int mob = popcount(KNIGHT_ATTACKS[sq] & safe) - 4;
        s.add(PST_MG[KNIGHT][r] + 4 * mob, PST_EG[KNIGHT][r] + 4 * mob);
        phase += PHASE_W[KNIGHT];
        material += 320;
    }

    b = pos.pieces_of(c, BISHOP);
    if (popcount(b) >= 2) s.add(28, 48);
    while (b) {
        int sq = pop_lsb(b), r = rel(sq);
        int mob = popcount(bishop_attacks(sq, occ) & safe) - 6;
        s.add(PST_MG[BISHOP][r] + 5 * mob, PST_EG[BISHOP][r] + 5 * mob);
        phase += PHASE_W[BISHOP];
        material += 330;
    }

    b = pos.pieces_of(c, ROOK);
    while (b) {
        int sq = pop_lsb(b), r = rel(sq);
        int mob = popcount(rook_attacks(sq, occ) & ~own) - 7;
        s.add(PST_MG[ROOK][r] + 2 * mob, PST_EG[ROOK][r] + 4 * mob);
        U64 file = FILE_BB[file_of(sq)];
        if (!(my_pawns & file)) {
            if (!(their_pawns & file)) s.add(20, 10);  // open file
            else s.add(10, 5);                          // semi-open file
        }
        phase += PHASE_W[ROOK];
        material += 500;
    }

    b = pos.pieces_of(c, QUEEN);
    while (b) {
        int sq = pop_lsb(b), r = rel(sq);
        int mob = popcount(queen_attacks(sq, occ) & safe) - 13;
        s.add(PST_MG[QUEEN][r] + mob, PST_EG[QUEEN][r] + 2 * mob);
        phase += PHASE_W[QUEEN];
        material += 950;
    }

    int ksq = pos.king_sq(c), kr = rel(ksq);
    s.add(PST_MG[KING][kr] + 9 * std::min(3, popcount(my_pawns & SHIELD[c][ksq])), PST_EG[KING][kr]);
    return s;
}

}  // namespace

void init_eval() {
    const int pawn_mg[8] = {0, 0, 2, 6, 14, 28, 50, 0};
    const int pawn_eg[8] = {0, 0, 6, 14, 28, 50, 80, 0};
    const int king_back[8] = {20, 30, 12, 0, 0, 12, 30, 20};
    for (int sq = 0; sq < 64; ++sq) {
        int f = file_of(sq), r = rank_of(sq), c = centre(sq);
        int centre_pawn = (f == 3 || f == 4) && (r == 3 || r == 4) ? 12
                        : (f == 2 || f == 5) && (r >= 2 && r <= 4) ? 6 : 0;
        PST_MG[PAWN][sq] = pawn_mg[r] + centre_pawn;
        PST_EG[PAWN][sq] = pawn_eg[r];
        PST_MG[KNIGHT][sq] = 9 * c - 22 - (r == 0 ? 8 : 0);
        PST_EG[KNIGHT][sq] = 7 * c - 18;
        PST_MG[BISHOP][sq] = 4 * c - 6 - (r == 0 ? 8 : 0);
        PST_EG[BISHOP][sq] = 4 * c - 6;
        PST_MG[ROOK][sq] = (r == 6 ? 18 : 0) + (f == 3 || f == 4 ? 4 : 0);
        PST_EG[ROOK][sq] = r == 6 ? 10 : 0;
        PST_MG[QUEEN][sq] = 2 * c - 4 - (r == 0 ? 4 : 0);
        PST_EG[QUEEN][sq] = 5 * c - 8;
        PST_MG[KING][sq] = r == 0 ? king_back[f] : r == 1 ? king_back[f] / 3 - 10 : -25 * r;
        PST_EG[KING][sq] = 12 * c - 18;
        for (int pt = PAWN; pt <= QUEEN; ++pt) {
            PST_MG[pt][sq] += MG_VAL[pt];
            PST_EG[pt][sq] += EG_VAL[pt];
        }
        CENTRE_DIST[sq] = std::abs(2 * f - 7) / 2 + std::abs(2 * r - 7) / 2;

        U64 files = FILE_BB[f] | ADJACENT_FILES[f];
        SHIELD[WHITE][sq] = files & ((r + 1 < 8 ? RANK_BB[r + 1] : 0) | (r + 2 < 8 ? RANK_BB[r + 2] : 0));
        SHIELD[BLACK][sq] = files & ((r - 1 >= 0 ? RANK_BB[r - 1] : 0) | (r - 2 >= 0 ? RANK_BB[r - 2] : 0));
    }
}

int evaluate_hce(const Position& pos) {
    int phase = 0, wmat = 0, bmat = 0;
    Score w = eval_side(pos, WHITE, phase, wmat);
    Score b = eval_side(pos, BLACK, phase, bmat);
    phase = std::min(phase, 24);
    int score = ((w.mg - b.mg) * phase + (w.eg - b.eg) * (24 - phase)) / 24;

    // Mop-up: with a clear material edge in the endgame, push the enemy king to the
    // edge and bring our king closer, so won endings actually get converted.
    int diff = wmat - bmat;
    if (phase <= 10 && std::abs(diff) >= 300) {
        int wk = pos.king_sq(WHITE), bk = pos.king_sq(BLACK);
        int dist = std::abs(file_of(wk) - file_of(bk)) + std::abs(rank_of(wk) - rank_of(bk));
        if (diff > 0) score += 10 * CENTRE_DIST[bk] + 4 * (14 - dist);
        else score -= 10 * CENTRE_DIST[wk] + 4 * (14 - dist);
    }

    // Without pawns, a small material edge usually is not enough to win.
    if (score > 0 && !pos.pieces[WP] && diff < 400) score /= 4;
    else if (score < 0 && !pos.pieces[BP] && -diff < 400) score /= 4;

    return (pos.side == WHITE ? score : -score) + 10;  // +10: tempo for the side to move
}

int evaluate(const Position& pos) {
#if NNUE_AVAILABLE
    if (USE_NNUE) {
        int v = nnue_evaluate(pos.acc, pos.side);
        // Fade the score towards a draw as the 50-move counter runs up, so the engine
        // makes progress instead of shuffling in won positions.
        return v * (200 - pos.halfmove) / 200;
    }
#endif
    return evaluate_hce(pos);
}
