// movegen.h: pseudo-legal move generation (legality is checked in make_move).
#pragma once

#include "position.h"

struct ScoredMove {
    Move move;
    int score;
};

struct MoveList {
    ScoredMove moves[256];
    int size = 0;
    void add(Move m) { moves[size++].move = m; }
};

// captures_only: captures and queen promotions (used by quiescence search).
void generate_moves(const Position& pos, MoveList& list, bool captures_only);

// Counts leaf nodes to a fixed depth; the standard correctness test for move generators.
U64 perft(Position& pos, int depth);
