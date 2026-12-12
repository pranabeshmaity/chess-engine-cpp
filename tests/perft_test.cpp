// perft_test.cpp: checks the move generator against published node counts
// (Chess Programming Wiki "Perft Results" positions). Exit code 0 = all correct.
#include <chrono>
#include <cstdio>
#include <string>

#include "../src/bitboard.h"
#include "../src/movegen.h"
#include "../src/position.h"

struct Case {
    const char* name;
    const char* fen;
    int depth;
    U64 nodes;
};

int main(int argc, char** argv) {
    init_bitboards();
    zobrist::init();
    const bool quick = argc > 1 && std::string(argv[1]) == "--quick";
    const Case cases[] = {
        {"start", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", quick ? 4 : 5, quick ? 197281ULL : 4865609ULL},
        {"kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", quick ? 3 : 4, quick ? 97862ULL : 4085603ULL},
        {"pos3", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", quick ? 4 : 5, quick ? 43238ULL : 674624ULL},
        {"pos4", "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", quick ? 3 : 4, quick ? 9467ULL : 422333ULL},
        {"pos5", "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", quick ? 3 : 4, quick ? 62379ULL : 2103487ULL},
        {"pos6", "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", quick ? 3 : 4, quick ? 89890ULL : 3894594ULL},
    };
    int failed = 0;
    U64 total = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (const Case& c : cases) {
        Position pos;
        pos.set_fen(c.fen);
        U64 n = perft(pos, c.depth);
        total += n;
        bool ok = n == c.nodes;
        failed += !ok;
        std::printf("%-9s depth %d: %10llu (expected %10llu) %s\n", c.name, c.depth, (unsigned long long)n,
                    (unsigned long long)c.nodes, ok ? "OK" : "FAIL");
    }
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("%s, %.1f M nodes/s\n", failed ? "PERFT FAILED" : "ALL PERFT TESTS PASSED", total / secs / 1e6);
    return failed ? 1 : 0;
}
