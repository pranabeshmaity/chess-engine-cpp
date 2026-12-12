// search.h: iterative-deepening alpha-beta search, multithreaded with Lazy SMP.
//
// Lazy SMP: every thread runs its own full search of the same position. They share only
// the transposition table, so whatever one thread finds (best moves, bounds) speeds up
// the others, and their searches naturally drift apart and cover different lines.
// The main thread manages time, prints UCI output and decides the move.
#pragma once

#include <atomic>
#include <chrono>
#include <memory>
#include <vector>

#include "position.h"
#include "tt.h"

struct SearchLimits {
    int depth = MAX_PLY - 1;
    U64 nodes = 0;          // 0 = unlimited
    int movetime = 0;       // ms, 0 = not set
    int time[2] = {-1, -1}; // remaining clock (ms) for White / Black, -1 = not set
    int inc[2] = {0, 0};
    int movestogo = 0;
    bool infinite = false;
};

class Searcher;
struct MoveList;

// One search thread with its own heuristics tables.
class Worker {
public:
    Worker(Searcher& owner, int id);
    void clear();               // new game: forget killers and history
    void prepare();             // before each search
    void run(Position pos, int max_depth);

    Move best_move = NO_MOVE;
    int best_score = 0;
    int completed_depth = 0;
    std::atomic<U64> node_snapshot{0};  // published every 1024 nodes for the main thread
    U64 nodes = 0;
    std::atomic<U64> tb_hits{0};

private:
    int negamax(Position& pos, int depth, int alpha, int beta, int ply, bool allow_null);
    int qsearch(Position& pos, int alpha, int beta, int ply);
    void score_moves(const Position& pos, MoveList& list, Move tt_move, int ply);
    void count_node();

    Searcher& owner;
    int id;
    Move killers[MAX_PLY][2];
    int history[2][64][64];
    int static_eval[MAX_PLY + 4];
    Move pv[MAX_PLY][MAX_PLY];
    int pv_len[MAX_PLY];
    int seldepth = 0;
};

class Searcher {
public:
    Searcher();
    ~Searcher();

    // Runs the search and returns the best move. Prints UCI "info" lines unless silent.
    Move search(Position& pos, const SearchLimits& limits);
    void new_game();
    void set_threads(int n);
    int threads() const { return int(workers.size()); }

    std::atomic<bool> stop{false};
    bool silent = false;
    U64 nodes = 0;          // total nodes of the last search
    int last_score = 0;
    int move_overhead = 30; // ms kept in reserve for communication lag
    TranspositionTable tt;

private:
    friend class Worker;
    long elapsed_ms() const;
    void check_limits();    // main thread only
    U64 total_nodes() const;
    void report(const Worker& w, int depth, int seldepth, int score, const Move* line, int len) const;

    std::vector<std::unique_ptr<Worker>> workers;
    std::chrono::steady_clock::time_point start;
    long soft_limit = 0, hard_limit = 0;  // ms; 0 = none
    U64 node_limit = 0;
};

int see(const Position& pos, Move m);
void init_search();
