// datagen.h: self-play training data for the neural network evaluation.
#pragma once

#include <string>

void datagen(int games, int nodes, unsigned long long seed, const std::string& path);
