// SharpeGambit: a UCI chess engine written from scratch in C++17.
#include <cstdlib>
#include <string>

#include "bitboard.h"
#include "datagen.h"
#include "eval.h"
#include "position.h"
#include "search.h"
#include "uci.h"

int main(int argc, char** argv) {
    init_bitboards();
    zobrist::init();
    init_eval();
    init_search();

    if (argc > 1 && std::string(argv[1]) == "bench") {  // ./sharpe-gambit bench [depth]
        bench(argc > 2 ? std::atoi(argv[2]) : 10);
        return 0;
    }
    if (argc > 5 && std::string(argv[1]) == "datagen") {  // datagen <games> <nodes> <seed> <file>
        datagen(std::atoi(argv[2]), std::atoi(argv[3]), std::strtoull(argv[4], nullptr, 10), argv[5]);
        return 0;
    }
    uci_loop();
    return 0;
}
