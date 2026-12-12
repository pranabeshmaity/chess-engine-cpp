// nnue.cpp: NNUE inference. The loops are written so the compiler vectorises them
// (int16 adds for accumulator updates, int32 multiply-adds for the output layer).
#include "nnue.h"

#include <algorithm>
#include <cstring>

bool USE_NNUE = NNUE_AVAILABLE;

#if NNUE_AVAILABLE

namespace {
inline const std::int16_t* column(int index) { return NNUE_FT_W + index * NNUE_HIDDEN; }
}  // namespace

void nnue_reset(Accumulator& acc) {
    std::memcpy(acc.v[WHITE], NNUE_FT_B, sizeof(acc.v[WHITE]));
    std::memcpy(acc.v[BLACK], NNUE_FT_B, sizeof(acc.v[BLACK]));
}

void nnue_add(Accumulator& acc, Piece p, int sq) {
    const std::int16_t* w = column(nnue_index(WHITE, p, sq));
    const std::int16_t* b = column(nnue_index(BLACK, p, sq));
    for (int i = 0; i < NNUE_HIDDEN; ++i) {
        acc.v[WHITE][i] += w[i];
        acc.v[BLACK][i] += b[i];
    }
}

void nnue_sub(Accumulator& acc, Piece p, int sq) {
    const std::int16_t* w = column(nnue_index(WHITE, p, sq));
    const std::int16_t* b = column(nnue_index(BLACK, p, sq));
    for (int i = 0; i < NNUE_HIDDEN; ++i) {
        acc.v[WHITE][i] -= w[i];
        acc.v[BLACK][i] -= b[i];
    }
}

void nnue_move(Accumulator& acc, Piece p, int from, int to) {
    const std::int16_t* wf = column(nnue_index(WHITE, p, from));
    const std::int16_t* wt = column(nnue_index(WHITE, p, to));
    const std::int16_t* bf = column(nnue_index(BLACK, p, from));
    const std::int16_t* bt = column(nnue_index(BLACK, p, to));
    for (int i = 0; i < NNUE_HIDDEN; ++i) {
        acc.v[WHITE][i] += wt[i] - wf[i];
        acc.v[BLACK][i] += bt[i] - bf[i];
    }
}

int nnue_evaluate(const Accumulator& acc, Color stm) {
    const std::int16_t* us = acc.v[stm];
    const std::int16_t* them = acc.v[~stm];
    // SCReLU: v = clamp(x, 0, QA); v * v * w. Computed as (v * w) * v, which fits in int32
    // per term; each half is summed in int32 (bounded well below 2^31) then widened.
    std::int32_t s_us = 0, s_them = 0;
    for (int i = 0; i < NNUE_HIDDEN; ++i) {
        std::int32_t v = std::clamp<std::int32_t>(us[i], 0, NNUE_QA);
        s_us += (v * NNUE_OUT_W[i]) * v;
    }
    for (int i = 0; i < NNUE_HIDDEN; ++i) {
        std::int32_t v = std::clamp<std::int32_t>(them[i], 0, NNUE_QA);
        s_them += (v * NNUE_OUT_W[NNUE_HIDDEN + i]) * v;
    }
    std::int64_t sum = (std::int64_t(s_us) + s_them) / NNUE_QA + NNUE_OUT_B;
    return int(sum * NNUE_SCALE / (NNUE_QA * NNUE_QB));
}

#else

void nnue_reset(Accumulator&) {}
void nnue_add(Accumulator&, Piece, int) {}
void nnue_sub(Accumulator&, Piece, int) {}
void nnue_move(Accumulator&, Piece, int, int) {}
int nnue_evaluate(const Accumulator&, Color) { return 0; }

#endif
