// movegen.cpp: pseudo-legal move generation with bitboards.
#include "movegen.h"

namespace {

void add_promotions(MoveList& list, int from, int to, bool capture, bool captures_only) {
    int base = capture ? PC_KNIGHT : PR_KNIGHT;
    list.add(make_move(from, to, base + 3));  // queen
    if (captures_only) return;
    list.add(make_move(from, to, base + 0));
    list.add(make_move(from, to, base + 1));
    list.add(make_move(from, to, base + 2));
}

void gen_pawns(const Position& pos, MoveList& list, bool captures_only) {
    const Color us = pos.side;
    const U64 pawns = pos.pieces_of(us, PAWN);
    const U64 enemies = pos.colors[~us];
    const U64 empty = ~pos.occupied;
    const int up = us == WHITE ? 8 : -8;
    const U64 promo_rank = us == WHITE ? RANK_8_BB : RANK_1_BB;
    const U64 third_rank = us == WHITE ? RANK_BB[2] : RANK_BB[5];

    U64 single = us == WHITE ? (pawns << 8) & empty : (pawns >> 8) & empty;
    U64 dbl = us == WHITE ? ((single & third_rank) << 8) & empty : ((single & third_rank) >> 8) & empty;

    U64 b = single & promo_rank;
    while (b) { int to = pop_lsb(b); add_promotions(list, to - up, to, false, captures_only); }
    if (!captures_only) {
        b = single & ~promo_rank;
        while (b) { int to = pop_lsb(b); list.add(make_move(to - up, to, QUIET)); }
        while (dbl) { int to = pop_lsb(dbl); list.add(make_move(to - 2 * up, to, DOUBLE_PUSH)); }
    }

    U64 p = pawns;
    while (p) {
        int from = pop_lsb(p);
        U64 att = PAWN_ATTACKS[us][from] & enemies;
        while (att) {
            int to = pop_lsb(att);
            if (bit(to) & promo_rank) add_promotions(list, from, to, true, captures_only);
            else list.add(make_move(from, to, CAPTURE));
        }
        if (pos.ep != NO_SQ && (PAWN_ATTACKS[us][from] & bit(pos.ep)))
            list.add(make_move(from, pos.ep, EP_CAPTURE));
    }
}

void gen_piece(const Position& pos, MoveList& list, PieceType pt, bool captures_only) {
    const Color us = pos.side;
    U64 pcs = pos.pieces_of(us, pt);
    const U64 own = pos.colors[us], enemies = pos.colors[~us];
    while (pcs) {
        int from = pop_lsb(pcs);
        U64 att;
        switch (pt) {
            case KNIGHT: att = KNIGHT_ATTACKS[from]; break;
            case BISHOP: att = bishop_attacks(from, pos.occupied); break;
            case ROOK: att = rook_attacks(from, pos.occupied); break;
            case QUEEN: att = queen_attacks(from, pos.occupied); break;
            default: att = KING_ATTACKS[from]; break;
        }
        att &= ~own;
        U64 caps = att & enemies;
        while (caps) list.add(make_move(from, pop_lsb(caps), CAPTURE));
        if (!captures_only) {
            U64 quiets = att & ~enemies;
            while (quiets) list.add(make_move(from, pop_lsb(quiets), QUIET));
        }
    }
}

void gen_castling(const Position& pos, MoveList& list) {
    const Color us = pos.side;
    const int k = us == WHITE ? 4 : 60;
    const int ks = us == WHITE ? WK_SIDE : BK_SIDE;
    const int qs = us == WHITE ? WQ_SIDE : BQ_SIDE;
    if (!(pos.castling & (ks | qs)) || pos.attacked(k, ~us)) return;
    // King side: f and g empty; king does not pass through or land on an attacked square.
    if ((pos.castling & ks) && !(pos.occupied & (bit(k + 1) | bit(k + 2))) &&
        !pos.attacked(k + 1, ~us) && !pos.attacked(k + 2, ~us))
        list.add(make_move(k, k + 2, KING_CASTLE));
    // Queen side: b, c and d empty; d and c not attacked.
    if ((pos.castling & qs) && !(pos.occupied & (bit(k - 1) | bit(k - 2) | bit(k - 3))) &&
        !pos.attacked(k - 1, ~us) && !pos.attacked(k - 2, ~us))
        list.add(make_move(k, k - 2, QUEEN_CASTLE));
}

}  // namespace

void generate_moves(const Position& pos, MoveList& list, bool captures_only) {
    list.size = 0;
    gen_pawns(pos, list, captures_only);
    for (PieceType pt : {KNIGHT, BISHOP, ROOK, QUEEN, KING}) gen_piece(pos, list, pt, captures_only);
    if (!captures_only) gen_castling(pos, list);
}

U64 perft(Position& pos, int depth) {
    MoveList list;
    generate_moves(pos, list, false);
    U64 nodes = 0;
    for (int i = 0; i < list.size; ++i) {
        Move m = list.moves[i].move;
        if (!pos.make_move(m)) continue;
        nodes += depth > 1 ? perft(pos, depth - 1) : 1;
        pos.unmake_move(m);
    }
    return nodes;
}
