// eval.h: static evaluation (hand-crafted, tapered middlegame/endgame).
#pragma once

#include "position.h"

void init_eval();

// Score in centipawns from the side to move's point of view.
// Uses the neural network when one is built in (and UseNNUE is on), else the hand-crafted eval.
int evaluate(const Position& pos);
int evaluate_hce(const Position& pos);
