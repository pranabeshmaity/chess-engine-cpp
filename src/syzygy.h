// syzygy.h: Syzygy endgame tablebase probing (through the MIT-licensed Fathom library).
//
// Tablebases hold the exact result of every position with few pieces. During the search
// the win/draw/loss (WDL) tables replace the evaluation; at the root the distance-to-zero
// (DTZ) tables pick a move that keeps the best result and respects the 50-move rule.
#pragma once

#include <string>

#include "position.h"

constexpr int TB_WIN_SCORE = 20000;  // above any evaluation, below real mate scores

// Loads tablebases from a path list (separated by ':' on Unix, ';' on Windows).
// Returns the largest piece count found (0 if none).
int syzygy_init(const std::string& path);
int syzygy_largest();

// WDL probe for use inside the search. Only valid right after a capture or pawn move
// (halfmove clock 0) and without castling rights. Returns false if not available.
bool syzygy_probe_wdl(const Position& pos, int ply, int& score);

// Root probe: best move according to DTZ, with its score. NO_MOVE if not available.
Move syzygy_probe_root(Position& pos, int& score);
