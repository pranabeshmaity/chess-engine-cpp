// uci.h: Universal Chess Interface loop (talks to GUIs such as Cute Chess, Arena, lichess-bot).
#pragma once

#include <string>

void uci_loop();
void bench(int depth);  // fixed-depth search over test positions: node count + speed
