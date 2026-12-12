// tt.cpp: lock-free transposition table (power-of-two size, depth-preferred replacement).
#include "tt.h"

namespace {

// data word: move (16) | score (16) | eval (16) | depth (8) | bound (2)
U64 pack(Move move, int score, int eval, int depth, Bound bound) {
    return U64(move) | (U64(std::uint16_t(std::int16_t(score))) << 16) |
           (U64(std::uint16_t(std::int16_t(eval))) << 32) | (U64(std::uint8_t(depth)) << 48) |
           (U64(bound) << 56);
}

TTData unpack(U64 d) {
    TTData t;
    t.move = Move(d & 0xFFFF);
    t.score = std::int16_t(std::uint16_t(d >> 16));
    t.eval = std::int16_t(std::uint16_t(d >> 32));
    t.depth = int((d >> 48) & 0xFF);
    t.bound = Bound((d >> 56) & 3);
    return t;
}

}  // namespace

void TranspositionTable::resize(int mb) {
    if (mb < 1) mb = 1;
    U64 slots = (U64(mb) << 20) / sizeof(TTSlot);
    U64 size = 1;
    while (size * 2 <= slots) size *= 2;
    table.reset(new TTSlot[size]);
    count = size;
    mask = size - 1;
}

void TranspositionTable::clear() {
    for (U64 i = 0; i < count; ++i) {
        table[i].check.store(0, std::memory_order_relaxed);
        table[i].data.store(0, std::memory_order_relaxed);
    }
}

bool TranspositionTable::probe(U64 key, TTData& out) const {
    const TTSlot& s = table[key & mask];
    U64 d = s.data.load(std::memory_order_relaxed);
    U64 c = s.check.load(std::memory_order_relaxed);
    if (d == 0 || (c ^ d) != key) return false;
    out = unpack(d);
    return out.bound != BOUND_NONE;
}

void TranspositionTable::store(U64 key, Move move, int score, int eval, int depth, Bound bound) {
    TTSlot& s = table[key & mask];
    U64 old_d = s.data.load(std::memory_order_relaxed);
    U64 old_c = s.check.load(std::memory_order_relaxed);
    if (old_d && (old_c ^ old_d) == key) {
        TTData old = unpack(old_d);
        // Keep a deeper result for the same position unless the new one is exact.
        if (depth < old.depth - 2 && bound != BOUND_EXACT) return;
        if (move == NO_MOVE) move = old.move;
    }
    U64 d = pack(move, score, eval, depth < 0 ? 0 : depth > 255 ? 255 : depth, bound);
    s.data.store(d, std::memory_order_relaxed);
    s.check.store(key ^ d, std::memory_order_relaxed);
}

int TranspositionTable::hashfull() const {
    int used = 0;
    for (U64 i = 0; i < 1000 && i < count; ++i) used += table[i].data.load(std::memory_order_relaxed) != 0;
    return used;
}
