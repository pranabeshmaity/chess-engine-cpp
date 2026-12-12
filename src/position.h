// position.h: board state, make/unmake, Zobrist hashing.
#pragma once

#include <string>
#include <vector>

#include "bitboard.h"
#include "nnue.h"
#include "types.h"

// Everything make_move() changes that unmake_move() cannot recompute.
struct StateInfo {
    U64 key;
    int castling;
    int ep;
    int halfmove;
    Piece captured;
};

class Position {
public:
    U64 pieces[12];   // one bitboard per piece
    U64 colors[2];    // all pieces of a colour
    U64 occupied;
    Piece board[64];  // mailbox: piece on each square
    Color side;
    int castling;
    int ep;           // en-passant target square or NO_SQ
    int halfmove;
    int fullmove;
    U64 key;          // Zobrist hash of the position
    Accumulator acc;  // NNUE first layer, kept up to date incrementally

    Position() { set_fen(START_FEN); }

    static const std::string START_FEN;

    bool set_fen(const std::string& fen);
    std::string fen() const;

    // Plays a pseudo-legal move. Returns false (and undoes it) if it leaves our king in check.
    bool make_move(Move m);
    void unmake_move(Move m);
    void make_null();
    void unmake_null();

    U64 pieces_of(Color c, PieceType pt) const { return pieces[make_piece(c, pt)]; }
    U64 type_bb(PieceType pt) const { return pieces[pt] | pieces[pt + 6]; }
    int king_sq(Color c) const { return lsb(pieces[make_piece(c, KING)]); }

    bool attacked(int sq, Color by) const;
    U64 attackers_to(int sq, U64 occ) const;
    bool in_check() const { return attacked(king_sq(side), ~side); }
    bool is_repetition() const;
    bool insufficient_material() const;
    bool non_pawn_material(Color c) const;

    // Parses a move in UCI notation ("e2e4", "e7e8q") among the legal moves; NO_MOVE if none.
    Move parse_uci(const std::string& s);
    std::string pretty() const;

private:
    std::vector<StateInfo> history;
    std::vector<U64> key_history;
    std::vector<Accumulator> acc_history;
    bool track_acc = true;  // false while unmake restores pieces (the saved accumulator is reused)

    void refresh_accumulator();

    void put(Piece p, int sq);
    void remove(int sq);
    void move_piece(int from, int to);
};

namespace zobrist {
extern U64 PIECE_SQ[12][64];
extern U64 CASTLING[16];
extern U64 EP_FILE[8];
extern U64 SIDE;
void init();
}  // namespace zobrist
