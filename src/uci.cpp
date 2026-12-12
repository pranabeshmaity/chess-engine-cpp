// uci.cpp: UCI protocol. The search runs on its own thread so "stop" can interrupt it.
#include "uci.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <thread>

#include "eval.h"
#include "movegen.h"
#include "nnue.h"
#include "search.h"
#include "syzygy.h"

#ifndef ENGINE_VERSION
#define ENGINE_VERSION "0.3"
#endif

namespace {

const char* BENCH_FENS[] = {
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "rnbqkb1r/pp1p1ppp/2p5/4P3/2B5/8/PPP1NnPP/RNBQK2R w KQkq - 0 6",
    "2r3k1/pp3ppp/2n5/3p4/3P4/2P2N2/P4PPP/2R3K1 w - - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP1BBPPP/R2QK2R w KQ - 0 8",
    "6k1/5p2/6p1/8/7p/8/6PP/6K1 b - - 0 1",
    "4rrk1/pp1n3p/3q2pQ/2p1pb2/2PP4/2P3N1/P2B2PP/4RRK1 b - - 7 19",
    "r3r1k1/2p2ppp/p1p1bn2/8/1q2P3/2NPQN2/PPP3PP/R4RK1 b - - 2 15",
};

Position pos;
Searcher searcher;
std::thread search_thread;

void wait_for_search() {
    if (search_thread.joinable()) search_thread.join();
}

void cmd_position(std::istringstream& is) {
    std::string token, fen;
    is >> token;
    if (token == "startpos") {
        fen = Position::START_FEN;
        is >> token;  // "moves" (if any)
    } else if (token == "fen") {
        while (is >> token && token != "moves") fen += token + " ";
    } else {
        return;
    }
    pos.set_fen(fen);
    while (is >> token) {
        Move m = pos.parse_uci(token);
        if (m == NO_MOVE) break;
        pos.make_move(m);
    }
}

void cmd_go(std::istringstream& is) {
    SearchLimits lim;
    std::string token;
    bool perft_mode = false;
    int perft_depth = 0;
    while (is >> token) {
        if (token == "wtime") is >> lim.time[WHITE];
        else if (token == "btime") is >> lim.time[BLACK];
        else if (token == "winc") is >> lim.inc[WHITE];
        else if (token == "binc") is >> lim.inc[BLACK];
        else if (token == "movestogo") is >> lim.movestogo;
        else if (token == "movetime") is >> lim.movetime;
        else if (token == "depth") is >> lim.depth;
        else if (token == "nodes") is >> lim.nodes;
        else if (token == "infinite") lim.infinite = true;
        else if (token == "perft") { perft_mode = true; is >> perft_depth; }
    }
    if (perft_mode) {
        auto t0 = std::chrono::steady_clock::now();
        MoveList list;
        generate_moves(pos, list, false);
        U64 total = 0;
        for (int i = 0; i < list.size; ++i) {
            Move m = list.moves[i].move;
            if (!pos.make_move(m)) continue;
            U64 n = perft_depth > 1 ? perft(pos, perft_depth - 1) : 1;
            pos.unmake_move(m);
            total += n;
            std::printf("%s: %llu\n", move_to_uci(m).c_str(), (unsigned long long)n);
        }
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("\nNodes searched: %llu (%.0f nps)\n", (unsigned long long)total, total / std::max(s, 1e-9));
        std::fflush(stdout);
        return;
    }
    lim.depth = std::max(1, std::min(lim.depth, MAX_PLY - 1));
    wait_for_search();
    search_thread = std::thread([lim]() {
        Position copy = pos;
        Move best = searcher.search(copy, lim);
        std::printf("bestmove %s\n", move_to_uci(best).c_str());
        std::fflush(stdout);
    });
}

}  // namespace

void bench(int depth) {
    Searcher s;
    s.silent = true;
    U64 total = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (const char* fen : BENCH_FENS) {
        Position p;
        p.set_fen(fen);
        s.new_game();
        SearchLimits lim;
        lim.depth = depth;
        s.search(p, lim);
        total += s.nodes;
    }
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("bench depth %d: %llu nodes, %.2f s, %.0f nps\n", depth, (unsigned long long)total, secs, total / secs);
}

void uci_loop() {
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream is(line);
        std::string cmd;
        is >> cmd;
        if (cmd == "uci") {
            std::printf("id name SharpeGambit %s\nid author Pranabesh Maity\n", ENGINE_VERSION);
            std::printf("option name Hash type spin default 64 min 1 max 65536\n");
            std::printf("option name Threads type spin default 1 min 1 max 256\n");
            std::printf("option name SyzygyPath type string default <empty>\n");
            std::printf("option name Move Overhead type spin default 30 min 0 max 5000\n");
            if (NNUE_AVAILABLE) std::printf("option name UseNNUE type check default true\n");
            std::printf("uciok\n");
        } else if (cmd == "isready") {
            std::printf("readyok\n");
        } else if (cmd == "setoption") {
            std::string token, name, value;
            is >> token;  // "name"
            while (is >> token && token != "value") name += (name.empty() ? "" : " ") + token;
            std::getline(is, value);  // the rest of the line (paths may contain spaces)
            value.erase(0, value.find_first_not_of(' '));
            while (!value.empty() && (value.back() == ' ' || value.back() == '\r')) value.pop_back();
            wait_for_search();
            if (name == "Hash") searcher.tt.resize(std::stoi(value));
            else if (name == "Threads") searcher.set_threads(std::stoi(value));
            else if (name == "SyzygyPath") {
                int n = syzygy_init(value);
                std::printf("info string Syzygy tablebases: %s\n",
                            n ? ("up to " + std::to_string(n) + " pieces").c_str() : "none loaded");
            }
            else if (name == "Move Overhead") searcher.move_overhead = std::stoi(value);
            else if (name == "UseNNUE") USE_NNUE = NNUE_AVAILABLE && value == "true";
        } else if (cmd == "ucinewgame") {
            wait_for_search();
            searcher.new_game();
        } else if (cmd == "position") {
            wait_for_search();
            cmd_position(is);
        } else if (cmd == "go") {
            cmd_go(is);
        } else if (cmd == "stop") {
            searcher.stop = true;
            wait_for_search();
        } else if (cmd == "quit") {
            searcher.stop = true;
            wait_for_search();
            break;
        } else if (cmd == "d") {
            std::printf("%s", pos.pretty().c_str());
        } else if (cmd == "eval") {
            std::printf("static eval (side to move): %d cp  [nnue %s, hand-crafted %d cp]\n", evaluate(pos),
                        NNUE_AVAILABLE ? std::to_string(nnue_evaluate(pos.acc, pos.side)).c_str() : "n/a",
                        evaluate_hce(pos));
        } else if (cmd == "bench") {
            int depth = 10;
            is >> depth;
            bench(depth);
        }
        std::fflush(stdout);
    }
    searcher.stop = true;
    wait_for_search();
}
