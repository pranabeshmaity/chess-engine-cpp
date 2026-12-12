// syzygy.cpp: glue between the engine's Position and Fathom's bitboard interface.
#include "syzygy.h"

#include "../third_party/fathom/tbprobe.h"
#include "movegen.h"

namespace {

int largest = 0;

struct TBBoards {
    U64 white, black, kings, queens, rooks, bishops, knights, pawns;
};

TBBoards boards_of(const Position& pos) {
    return {pos.colors[WHITE], pos.colors[BLACK], pos.type_bb(KING), pos.type_bb(QUEEN),
            pos.type_bb(ROOK), pos.type_bb(BISHOP), pos.type_bb(KNIGHT), pos.type_bb(PAWN)};
}

bool probeable(const Position& pos) {
    return largest > 0 && pos.castling == 0 && popcount(pos.occupied) <= largest;
}

}  // namespace

int syzygy_init(const std::string& path) {
    if (path.empty() || path == "<empty>") {
        tb_free();
        largest = 0;
        return 0;
    }
    if (!tb_init(path.c_str())) {
        largest = 0;
        return 0;
    }
    largest = int(TB_LARGEST);
    return largest;
}

int syzygy_largest() { return largest; }

bool syzygy_probe_wdl(const Position& pos, int ply, int& score) {
    if (!probeable(pos) || pos.halfmove != 0) return false;
    TBBoards b = boards_of(pos);
    unsigned r = tb_probe_wdl(b.white, b.black, b.kings, b.queens, b.rooks, b.bishops, b.knights, b.pawns,
                              0, 0, pos.ep == NO_SQ ? 0 : unsigned(pos.ep), pos.side == WHITE);
    if (r == TB_RESULT_FAILED) return false;
    switch (r) {
        case TB_WIN: score = TB_WIN_SCORE - ply; break;
        case TB_LOSS: score = -TB_WIN_SCORE + ply; break;
        case TB_CURSED_WIN: score = 1; break;     // winning, but the 50-move rule saves the defender
        case TB_BLESSED_LOSS: score = -1; break;
        default: score = 0; break;
    }
    return true;
}

Move syzygy_probe_root(Position& pos, int& score) {
    if (!probeable(pos)) return NO_MOVE;
    TBBoards b = boards_of(pos);
    unsigned r = tb_probe_root(b.white, b.black, b.kings, b.queens, b.rooks, b.bishops, b.knights, b.pawns,
                               unsigned(pos.halfmove), 0, pos.ep == NO_SQ ? 0 : unsigned(pos.ep),
                               pos.side == WHITE, nullptr);
    if (r == TB_RESULT_FAILED || r == TB_RESULT_CHECKMATE || r == TB_RESULT_STALEMATE) return NO_MOVE;

    const int from = int(TB_GET_FROM(r)), to = int(TB_GET_TO(r));
    const unsigned promo = TB_GET_PROMOTES(r);
    // Fathom promotion codes: 1 queen, 2 rook, 3 bishop, 4 knight.
    const PieceType promo_pt = promo == TB_PROMOTES_QUEEN ? QUEEN : promo == TB_PROMOTES_ROOK ? ROOK
                             : promo == TB_PROMOTES_BISHOP ? BISHOP : promo == TB_PROMOTES_KNIGHT ? KNIGHT
                             : NO_PIECE_TYPE;
    MoveList list;
    generate_moves(pos, list, false);
    Move found = NO_MOVE;
    for (int i = 0; i < list.size; ++i) {
        Move m = list.moves[i].move;
        if (from_sq(m) != from || to_sq(m) != to) continue;
        if (is_promotion(m) != (promo_pt != NO_PIECE_TYPE)) continue;
        if (is_promotion(m) && promo_type(m) != promo_pt) continue;
        if (pos.make_move(m)) {
            pos.unmake_move(m);
            found = m;
            break;
        }
    }
    if (found == NO_MOVE) return NO_MOVE;

    const unsigned wdl = TB_GET_WDL(r);
    const int dtz = int(TB_GET_DTZ(r));
    score = wdl == TB_WIN ? TB_WIN_SCORE - dtz : wdl == TB_LOSS ? -TB_WIN_SCORE + dtz
          : wdl == TB_CURSED_WIN ? 1 : wdl == TB_BLESSED_LOSS ? -1 : 0;
    return found;
}
