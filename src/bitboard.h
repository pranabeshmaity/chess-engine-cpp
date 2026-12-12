// bitboard.h: 64-bit board sets and precomputed attack tables (magic bitboards).
#pragma once

#include "types.h"

constexpr U64 FILE_A_BB = 0x0101010101010101ULL;
constexpr U64 FILE_H_BB = FILE_A_BB << 7;
constexpr U64 RANK_1_BB = 0xFFULL;
constexpr U64 RANK_8_BB = 0xFFULL << 56;

inline U64 bit(int sq) { return 1ULL << sq; }
inline int popcount(U64 b) { return __builtin_popcountll(b); }
inline int lsb(U64 b) { return __builtin_ctzll(b); }
inline int msb(U64 b) { return 63 - __builtin_clzll(b); }
inline int pop_lsb(U64& b) { int s = lsb(b); b &= b - 1; return s; }

extern U64 PAWN_ATTACKS[2][64];
extern U64 KNIGHT_ATTACKS[64];
extern U64 KING_ATTACKS[64];
extern U64 FILE_BB[8];
extern U64 RANK_BB[8];
extern U64 ADJACENT_FILES[8];
extern U64 PASSED_MASK[2][64];   // squares ahead on own + adjacent files
extern U64 FORWARD_FILE[2][64];  // squares ahead on the same file
extern U64 BETWEEN[64][64];      // squares strictly between two aligned squares
extern int DISTANCE[64][64];     // king distance (Chebyshev)

U64 bishop_attacks(int sq, U64 occ);
U64 rook_attacks(int sq, U64 occ);
inline U64 queen_attacks(int sq, U64 occ) { return bishop_attacks(sq, occ) | rook_attacks(sq, occ); }

void init_bitboards();
