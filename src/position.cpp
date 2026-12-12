// position.cpp: board state, FEN, make/unmake with incremental Zobrist hashing.
#include "position.h"

#include <cstring>
#include <sstream>

#include "movegen.h"

const std::string Position::START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

namespace zobrist {
U64 PIECE_SQ[12][64];
U64 CASTLING[16];
U64 EP_FILE[8];
U64 SIDE;

void init() {
    U64 s = 0x2545F4914F6CDD1DULL;
    auto next = [&s]() {  // splitmix64
        U64 z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    for (auto& p : PIECE_SQ)
        for (auto& k : p) k = next();
    for (auto& k : CASTLING) k = next();
    for (auto& k : EP_FILE) k = next();
    SIDE = next();
}
}  // namespace zobrist

namespace {
// Castling rights that survive a move touching each square (king/rook squares clear rights).
int CASTLE_MASK[64];
struct CastleMaskInit {
    CastleMaskInit() {
        for (int& m : CASTLE_MASK) m = 15;
        CASTLE_MASK[0] &= ~WQ_SIDE;
        CASTLE_MASK[7] &= ~WK_SIDE;
        CASTLE_MASK[4] &= ~(WK_SIDE | WQ_SIDE);
        CASTLE_MASK[56] &= ~BQ_SIDE;
        CASTLE_MASK[63] &= ~BK_SIDE;
        CASTLE_MASK[60] &= ~(BK_SIDE | BQ_SIDE);
    }
} castle_mask_init;

const char PIECE_CHARS[] = "PNBRQKpnbrqk";
}  // namespace

std::string sq_to_str(int sq) {
    std::string s;
    s += char('a' + file_of(sq));
    s += char('1' + rank_of(sq));
    return s;
}

std::string move_to_uci(Move m) {
    if (m == NO_MOVE) return "0000";
    std::string s = sq_to_str(from_sq(m)) + sq_to_str(to_sq(m));
    if (is_promotion(m)) s += "nbrq"[promo_type(m) - KNIGHT];
    return s;
}

void Position::put(Piece p, int sq) {
    pieces[p] |= bit(sq);
    colors[color_of(p)] |= bit(sq);
    occupied |= bit(sq);
    board[sq] = p;
    key ^= zobrist::PIECE_SQ[p][sq];
#if NNUE_AVAILABLE
    if (track_acc) nnue_add(acc, p, sq);
#endif
}

void Position::remove(int sq) {
    Piece p = board[sq];
    pieces[p] &= ~bit(sq);
    colors[color_of(p)] &= ~bit(sq);
    occupied &= ~bit(sq);
    board[sq] = NO_PIECE;
    key ^= zobrist::PIECE_SQ[p][sq];
#if NNUE_AVAILABLE
    if (track_acc) nnue_sub(acc, p, sq);
#endif
}

void Position::move_piece(int from, int to) {
    Piece p = board[from];
    U64 ft = bit(from) | bit(to);
    pieces[p] ^= ft;
    colors[color_of(p)] ^= ft;
    occupied ^= ft;
    board[from] = NO_PIECE;
    board[to] = p;
    key ^= zobrist::PIECE_SQ[p][from] ^ zobrist::PIECE_SQ[p][to];
#if NNUE_AVAILABLE
    if (track_acc) nnue_move(acc, p, from, to);
#endif
}

void Position::refresh_accumulator() {
    nnue_reset(acc);
#if NNUE_AVAILABLE
    for (int sq = 0; sq < 64; ++sq)
        if (board[sq] != NO_PIECE) nnue_add(acc, board[sq], sq);
#endif
}

bool Position::set_fen(const std::string& fen) {
    for (auto& b : pieces) b = 0;
    colors[0] = colors[1] = occupied = 0;
    for (auto& p : board) p = NO_PIECE;
    key = 0;
    history.clear();
    key_history.clear();
    acc_history.clear();
    track_acc = false;

    std::istringstream ss(fen);
    std::string placement, stm, cast, eps;
    ss >> placement >> stm >> cast >> eps;
    if (placement.empty()) return false;
    halfmove = 0;
    fullmove = 1;
    ss >> halfmove >> fullmove;

    int rank = 7, file = 0;
    for (char c : placement) {
        if (c == '/') { --rank; file = 0; }
        else if (c >= '1' && c <= '8') file += c - '0';
        else {
            const char* p = std::strchr(PIECE_CHARS, c);
            if (!p || file > 7 || rank < 0) return false;
            put(Piece(p - PIECE_CHARS), make_sq(file, rank));
            ++file;
        }
    }
    side = (stm == "b") ? BLACK : WHITE;
    castling = 0;
    for (char c : cast) {
        if (c == 'K') castling |= WK_SIDE;
        if (c == 'Q') castling |= WQ_SIDE;
        if (c == 'k') castling |= BK_SIDE;
        if (c == 'q') castling |= BQ_SIDE;
    }
    ep = NO_SQ;
    if (eps.size() == 2 && eps[0] >= 'a' && eps[0] <= 'h') ep = make_sq(eps[0] - 'a', eps[1] - '1');

    if (side == BLACK) key ^= zobrist::SIDE;
    key ^= zobrist::CASTLING[castling];
    if (ep != NO_SQ) key ^= zobrist::EP_FILE[file_of(ep)];
    refresh_accumulator();
    track_acc = true;
    return popcount(pieces[WK]) == 1 && popcount(pieces[BK]) == 1;
}

std::string Position::fen() const {
    std::string s;
    for (int r = 7; r >= 0; --r) {
        int empty = 0;
        for (int f = 0; f < 8; ++f) {
            Piece p = board[make_sq(f, r)];
            if (p == NO_PIECE) { ++empty; continue; }
            if (empty) { s += char('0' + empty); empty = 0; }
            s += PIECE_CHARS[p];
        }
        if (empty) s += char('0' + empty);
        if (r) s += '/';
    }
    s += side == WHITE ? " w " : " b ";
    std::string c;
    if (castling & WK_SIDE) c += 'K';
    if (castling & WQ_SIDE) c += 'Q';
    if (castling & BK_SIDE) c += 'k';
    if (castling & BQ_SIDE) c += 'q';
    s += c.empty() ? "-" : c;
    s += " " + (ep == NO_SQ ? std::string("-") : sq_to_str(ep));
    s += " " + std::to_string(halfmove) + " " + std::to_string(fullmove);
    return s;
}

U64 Position::attackers_to(int sq, U64 occ) const {
    return (PAWN_ATTACKS[BLACK][sq] & pieces[WP]) | (PAWN_ATTACKS[WHITE][sq] & pieces[BP]) |
           (KNIGHT_ATTACKS[sq] & (pieces[WN] | pieces[BN])) |
           (bishop_attacks(sq, occ) & (pieces[WB] | pieces[BB] | pieces[WQ] | pieces[BQ])) |
           (rook_attacks(sq, occ) & (pieces[WR] | pieces[BR] | pieces[WQ] | pieces[BQ])) |
           (KING_ATTACKS[sq] & (pieces[WK] | pieces[BK]));
}

bool Position::attacked(int sq, Color by) const {
    const int o = by * 6;
    if (PAWN_ATTACKS[~by][sq] & pieces[o + PAWN]) return true;
    if (KNIGHT_ATTACKS[sq] & pieces[o + KNIGHT]) return true;
    if (KING_ATTACKS[sq] & pieces[o + KING]) return true;
    U64 diag = pieces[o + BISHOP] | pieces[o + QUEEN];
    if (diag && (bishop_attacks(sq, occupied) & diag)) return true;
    U64 orth = pieces[o + ROOK] | pieces[o + QUEEN];
    if (orth && (rook_attacks(sq, occupied) & orth)) return true;
    return false;
}

bool Position::make_move(Move m) {
    history.push_back({key, castling, ep, halfmove, NO_PIECE});
    key_history.push_back(key);
    acc_history.push_back(acc);
    StateInfo& st = history.back();

    const int from = from_sq(m), to = to_sq(m), flag = flag_of(m);
    const Color us = side;
    const Piece moving = board[from];

    if (ep != NO_SQ) key ^= zobrist::EP_FILE[file_of(ep)];
    ep = NO_SQ;
    ++halfmove;

    if (flag == EP_CAPTURE) {
        int cap_sq = to + (us == WHITE ? -8 : 8);
        st.captured = board[cap_sq];
        remove(cap_sq);
        halfmove = 0;
    } else if (is_capture(m)) {
        st.captured = board[to];
        remove(to);
        halfmove = 0;
    }

    move_piece(from, to);

    if (type_of(moving) == PAWN) {
        halfmove = 0;
        if (flag == DOUBLE_PUSH) {
            ep = from + (us == WHITE ? 8 : -8);
            key ^= zobrist::EP_FILE[file_of(ep)];
        } else if (is_promotion(m)) {
            remove(to);
            put(make_piece(us, promo_type(m)), to);
        }
    } else if (flag == KING_CASTLE) {
        move_piece(to + 1, to - 1);  // rook h-file -> f-file
    } else if (flag == QUEEN_CASTLE) {
        move_piece(to - 2, to + 1);  // rook a-file -> d-file
    }

    key ^= zobrist::CASTLING[castling];
    castling &= CASTLE_MASK[from] & CASTLE_MASK[to];
    key ^= zobrist::CASTLING[castling];

    side = ~side;
    key ^= zobrist::SIDE;
    if (us == BLACK) ++fullmove;

    if (attacked(king_sq(us), side)) {
        unmake_move(m);
        return false;
    }
    return true;
}

void Position::unmake_move(Move m) {
    const StateInfo st = history.back();
    history.pop_back();
    key_history.pop_back();

    side = ~side;
    const Color us = side;
    if (us == BLACK) --fullmove;
    const int from = from_sq(m), to = to_sq(m), flag = flag_of(m);
    track_acc = false;  // pieces are put back below; the saved accumulator is restored instead

    if (is_promotion(m)) {
        remove(to);
        put(make_piece(us, PAWN), to);
    }
    if (flag == KING_CASTLE) move_piece(to - 1, to + 1);
    else if (flag == QUEEN_CASTLE) move_piece(to + 1, to - 2);

    move_piece(to, from);

    if (flag == EP_CAPTURE) put(st.captured, to + (us == WHITE ? -8 : 8));
    else if (st.captured != NO_PIECE) put(st.captured, to);

    castling = st.castling;
    ep = st.ep;
    halfmove = st.halfmove;
    key = st.key;  // restore exactly (put/remove above changed it)
    acc = acc_history.back();
    acc_history.pop_back();
    track_acc = true;
}

void Position::make_null() {
    history.push_back({key, castling, ep, halfmove, NO_PIECE});
    key_history.push_back(key);
    if (ep != NO_SQ) key ^= zobrist::EP_FILE[file_of(ep)];
    ep = NO_SQ;
    ++halfmove;
    side = ~side;
    key ^= zobrist::SIDE;
}

void Position::unmake_null() {
    const StateInfo st = history.back();
    history.pop_back();
    key_history.pop_back();
    side = ~side;
    ep = st.ep;
    halfmove = st.halfmove;
    key = st.key;
}

bool Position::is_repetition() const {
    // Only positions since the last capture or pawn move can repeat, and only with
    // the same side to move (every second entry).
    int n = int(key_history.size());
    int stop = n - halfmove;
    if (stop < 0) stop = 0;
    for (int i = n - 2; i >= stop; i -= 2)
        if (key_history[i] == key) return true;
    return false;
}

bool Position::insufficient_material() const {
    if (pieces[WP] | pieces[BP] | pieces[WR] | pieces[BR] | pieces[WQ] | pieces[BQ]) return false;
    return popcount(occupied) <= 3;  // K v K, K+minor v K
}

bool Position::non_pawn_material(Color c) const {
    const int o = c * 6;
    return (pieces[o + KNIGHT] | pieces[o + BISHOP] | pieces[o + ROOK] | pieces[o + QUEEN]) != 0;
}

Move Position::parse_uci(const std::string& s) {
    MoveList list;
    generate_moves(*this, list, false);
    for (int i = 0; i < list.size; ++i) {
        Move m = list.moves[i].move;
        if (move_to_uci(m) != s) continue;
        if (make_move(m)) {
            unmake_move(m);
            return m;
        }
    }
    return NO_MOVE;
}

std::string Position::pretty() const {
    std::string s;
    for (int r = 7; r >= 0; --r) {
        s += char('1' + r);
        s += "  ";
        for (int f = 0; f < 8; ++f) {
            Piece p = board[make_sq(f, r)];
            s += p == NO_PIECE ? '.' : PIECE_CHARS[p];
            s += ' ';
        }
        s += '\n';
    }
    s += "   a b c d e f g h\n\nFen: " + fen() + "\n";
    return s;
}
