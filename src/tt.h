// tt.h: lock-free transposition table shared by all search threads.
//
// Each slot holds two 64-bit words: the packed entry ("data") and the position key XOR-ed
// with that data ("check"). If two threads write the same slot at once, a reader can see
// one thread's data with the other's check word; then check ^ data no longer equals the
// key and the slot simply reads as empty. No locks, no torn entries (Hyatt's lockless
// hashing). Both words are relaxed atomics, which compile to plain loads and stores.
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>

#include "types.h"

enum Bound : std::uint8_t { BOUND_NONE = 0, BOUND_UPPER = 1, BOUND_LOWER = 2, BOUND_EXACT = 3 };

struct TTData {
    Move move = NO_MOVE;
    int score = 0;
    int eval = 0;
    int depth = 0;
    Bound bound = BOUND_NONE;
};

struct TTSlot {
    std::atomic<U64> check{0};
    std::atomic<U64> data{0};
};

class TranspositionTable {
public:
    TranspositionTable() { resize(64); }
    void resize(int mb);
    void clear();

    // Fills `out` and returns true if this position is stored.
    bool probe(U64 key, TTData& out) const;
    void store(U64 key, Move move, int score, int eval, int depth, Bound bound);
    int hashfull() const;  // permille of the first 1000 slots in use

    // Mate scores are stored relative to the node, not the root.
    static int to_tt(int score, int ply) {
        return score >= MATE_BOUND ? score + ply : score <= -MATE_BOUND ? score - ply : score;
    }
    static int from_tt(int score, int ply) {
        return score >= MATE_BOUND ? score - ply : score <= -MATE_BOUND ? score + ply : score;
    }

private:
    std::unique_ptr<TTSlot[]> table;
    U64 count = 0;
    U64 mask = 0;
};
