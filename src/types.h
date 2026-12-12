// SharpeGambit - a UCI chess engine.
// types.h: basic types shared by every module.
#pragma once

#include <cstdint>
#include <string>

using U64 = std::uint64_t;
using Move = std::uint16_t;

enum Color : int { WHITE = 0, BLACK = 1 };
inline Color operator~(Color c) { return Color(c ^ 1); }

enum PieceType : int { PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, NO_PIECE_TYPE };

// Piece = color * 6 + type.
enum Piece : int { WP, WN, WB, WR, WQ, WK, BP, BN, BB, BR, BQ, BK, NO_PIECE };

inline Piece make_piece(Color c, PieceType pt) { return Piece(c * 6 + pt); }
inline PieceType type_of(Piece p) { return PieceType(p % 6); }
inline Color color_of(Piece p) { return Color(p / 6); }

// Squares are 0..63, a1 = 0, h1 = 7, a8 = 56, h8 = 63.
constexpr int NO_SQ = 64;
inline int file_of(int sq) { return sq & 7; }
inline int rank_of(int sq) { return sq >> 3; }
inline int make_sq(int file, int rank) { return rank * 8 + file; }
// Same square seen from the other side of the board (rank mirrored).
inline int flip_sq(int sq) { return sq ^ 56; }

// Castling-right bits.
enum : int { WK_SIDE = 1, WQ_SIDE = 2, BK_SIDE = 4, BQ_SIDE = 8 };

// ---------------------------------------------------------------------------
// Moves are packed in 16 bits: from (6) | to (6) | flag (4).
// ---------------------------------------------------------------------------
enum MoveFlag : int {
    QUIET = 0, DOUBLE_PUSH = 1, KING_CASTLE = 2, QUEEN_CASTLE = 3,
    CAPTURE = 4, EP_CAPTURE = 5,
    PR_KNIGHT = 8, PR_BISHOP = 9, PR_ROOK = 10, PR_QUEEN = 11,
    PC_KNIGHT = 12, PC_BISHOP = 13, PC_ROOK = 14, PC_QUEEN = 15
};

constexpr Move NO_MOVE = 0;

inline Move make_move(int from, int to, int flag) { return Move(from | (to << 6) | (flag << 12)); }
inline int from_sq(Move m) { return m & 63; }
inline int to_sq(Move m) { return (m >> 6) & 63; }
inline int flag_of(Move m) { return m >> 12; }
inline bool is_capture(Move m) { return (flag_of(m) & 4) != 0; }      // flags 4, 5, 12..15
inline bool is_promotion(Move m) { return (flag_of(m) & 8) != 0; }
inline PieceType promo_type(Move m) { return PieceType((flag_of(m) & 3) + KNIGHT); }
inline bool is_castle(Move m) { return flag_of(m) == KING_CASTLE || flag_of(m) == QUEEN_CASTLE; }

std::string sq_to_str(int sq);
std::string move_to_uci(Move m);

// ---------------------------------------------------------------------------
// Scores.
// ---------------------------------------------------------------------------
constexpr int INF_SCORE = 32000;
constexpr int MATE_SCORE = 31000;
constexpr int MATE_BOUND = MATE_SCORE - 512;   // anything above is "mate in N"
constexpr int MAX_PLY = 128;
