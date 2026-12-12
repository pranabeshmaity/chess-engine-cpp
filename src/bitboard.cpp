// bitboard.cpp: attack tables. Sliding pieces use "magic bitboards": the relevant
// blockers of a square are multiplied by a magic number so that the top bits form a
// perfect index into a table of precomputed attack sets. The magics are found at
// start-up with a seeded random search, so no magic constants are hard-coded.
#include "bitboard.h"

#include <cstdlib>

U64 PAWN_ATTACKS[2][64];
U64 KNIGHT_ATTACKS[64];
U64 KING_ATTACKS[64];
U64 FILE_BB[8];
U64 RANK_BB[8];
U64 ADJACENT_FILES[8];
U64 PASSED_MASK[2][64];
U64 FORWARD_FILE[2][64];
U64 BETWEEN[64][64];
int DISTANCE[64][64];

namespace {

struct Magic {
    U64 mask;
    U64 magic;
    U64* attacks;
    int shift;
};

Magic BISHOP_MAGICS[64];
Magic ROOK_MAGICS[64];
U64 BISHOP_TABLE[64 * 512];
U64 ROOK_TABLE[64 * 4096];

// Attacks of a slider computed the slow way, by walking each direction.
U64 slide(int sq, U64 occ, const int dirs[4][2]) {
    U64 att = 0;
    for (int d = 0; d < 4; ++d) {
        int f = file_of(sq) + dirs[d][0], r = rank_of(sq) + dirs[d][1];
        while (f >= 0 && f < 8 && r >= 0 && r < 8) {
            int s = make_sq(f, r);
            att |= bit(s);
            if (occ & bit(s)) break;
            f += dirs[d][0];
            r += dirs[d][1];
        }
    }
    return att;
}

const int BISHOP_DIRS[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
const int ROOK_DIRS[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};

// Blockers that matter: the ray squares excluding the board edge at the ray's end.
U64 relevant_mask(int sq, const int dirs[4][2]) {
    U64 m = 0;
    for (int d = 0; d < 4; ++d) {
        int f = file_of(sq) + dirs[d][0], r = rank_of(sq) + dirs[d][1];
        while (f + dirs[d][0] >= 0 && f + dirs[d][0] < 8 && r + dirs[d][1] >= 0 && r + dirs[d][1] < 8) {
            m |= bit(make_sq(f, r));
            f += dirs[d][0];
            r += dirs[d][1];
        }
    }
    return m;
}

U64 rng_state = 0x9E3779B97F4A7C15ULL;
U64 rand64() {  // xorshift64*
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return rng_state * 2685821657736338717ULL;
}
U64 sparse_rand() { return rand64() & rand64() & rand64(); }

void init_magics(Magic* magics, U64* table, const int dirs[4][2]) {
    U64 occs[4096], atts[4096];
    U64* next = table;
    for (int sq = 0; sq < 64; ++sq) {
        Magic& m = magics[sq];
        m.mask = relevant_mask(sq, dirs);
        int bits = popcount(m.mask);
        m.shift = 64 - bits;
        m.attacks = next;
        int n = 0;
        U64 sub = 0;
        do {  // enumerate every subset of the mask (Carry-Rippler trick)
            occs[n] = sub;
            atts[n] = slide(sq, sub, dirs);
            ++n;
            sub = (sub - m.mask) & m.mask;
        } while (sub);
        U64 used[4096];
        int epoch[4096] = {0};
        int attempt = 0;
        for (;;) {
            m.magic = sparse_rand();
            if (popcount((m.mask * m.magic) >> 56) < 6) continue;
            ++attempt;
            bool ok = true;
            for (int i = 0; i < n && ok; ++i) {
                unsigned idx = unsigned((occs[i] * m.magic) >> m.shift);
                if (epoch[idx] != attempt) {
                    epoch[idx] = attempt;
                    used[idx] = atts[i];
                } else if (used[idx] != atts[i]) {
                    ok = false;
                }
            }
            if (ok) break;
        }
        for (int i = 0; i < n; ++i) m.attacks[(occs[i] * m.magic) >> m.shift] = atts[i];
        next += (1 << bits);
    }
}

}  // namespace

U64 bishop_attacks(int sq, U64 occ) {
    const Magic& m = BISHOP_MAGICS[sq];
    return m.attacks[((occ & m.mask) * m.magic) >> m.shift];
}

U64 rook_attacks(int sq, U64 occ) {
    const Magic& m = ROOK_MAGICS[sq];
    return m.attacks[((occ & m.mask) * m.magic) >> m.shift];
}

void init_bitboards() {
    for (int f = 0; f < 8; ++f) FILE_BB[f] = FILE_A_BB << f;
    for (int r = 0; r < 8; ++r) RANK_BB[r] = RANK_1_BB << (8 * r);
    for (int f = 0; f < 8; ++f)
        ADJACENT_FILES[f] = (f > 0 ? FILE_BB[f - 1] : 0) | (f < 7 ? FILE_BB[f + 1] : 0);

    for (int sq = 0; sq < 64; ++sq) {
        int f = file_of(sq), r = rank_of(sq);
        U64 b = bit(sq);
        PAWN_ATTACKS[WHITE][sq] = ((b << 7) & ~FILE_H_BB) | ((b << 9) & ~FILE_A_BB);
        PAWN_ATTACKS[BLACK][sq] = ((b >> 9) & ~FILE_H_BB) | ((b >> 7) & ~FILE_A_BB);

        KNIGHT_ATTACKS[sq] = 0;
        const int kn[8][2] = {{1, 2}, {2, 1}, {2, -1}, {1, -2}, {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2}};
        for (auto& d : kn) {
            int nf = f + d[0], nr = r + d[1];
            if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8) KNIGHT_ATTACKS[sq] |= bit(make_sq(nf, nr));
        }
        KING_ATTACKS[sq] = 0;
        for (int df = -1; df <= 1; ++df)
            for (int dr = -1; dr <= 1; ++dr) {
                int nf = f + df, nr = r + dr;
                if ((df || dr) && nf >= 0 && nf < 8 && nr >= 0 && nr < 8) KING_ATTACKS[sq] |= bit(make_sq(nf, nr));
            }

        U64 files = FILE_BB[f] | ADJACENT_FILES[f];
        U64 above = 0, below = 0;
        for (int rr = r + 1; rr < 8; ++rr) above |= RANK_BB[rr];
        for (int rr = 0; rr < r; ++rr) below |= RANK_BB[rr];
        PASSED_MASK[WHITE][sq] = files & above;
        PASSED_MASK[BLACK][sq] = files & below;
        FORWARD_FILE[WHITE][sq] = FILE_BB[f] & above;
        FORWARD_FILE[BLACK][sq] = FILE_BB[f] & below;
    }

    for (int a = 0; a < 64; ++a)
        for (int b = 0; b < 64; ++b) {
            int df = std::abs(file_of(a) - file_of(b)), dr = std::abs(rank_of(a) - rank_of(b));
            DISTANCE[a][b] = df > dr ? df : dr;
        }

    init_magics(BISHOP_MAGICS, BISHOP_TABLE, BISHOP_DIRS);
    init_magics(ROOK_MAGICS, ROOK_TABLE, ROOK_DIRS);

    for (int a = 0; a < 64; ++a)
        for (int b = 0; b < 64; ++b) {
            BETWEEN[a][b] = 0;
            if (a == b) continue;
            if (rook_attacks(a, 0) & bit(b))
                BETWEEN[a][b] = rook_attacks(a, bit(b)) & rook_attacks(b, bit(a));
            else if (bishop_attacks(a, 0) & bit(b))
                BETWEEN[a][b] = bishop_attacks(a, bit(b)) & bishop_attacks(b, bit(a));
        }
}
