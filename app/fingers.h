// Where on the neck a few notes are played. The same note can sit on several strings and the sound doesn't tell which one, so this picks
// the most likely place: how real players do it (counted from GuitarSet, also moved up the neck), which strings 46 million notes of
// DadaGP are on, the shapes in a chord book (chords-db), and where the hand
// just was. Every way to play the notes within 6 frets is tried, like in arXiv 2510.10619, and the best one wins. Only the past is used.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <unordered_map>
#include <vector>
#include "finger-table.h"

namespace fingers {
using Frets = std::array<int, 6>; // low E first, -1 = not played
constexpr int kFrets = 24;
constexpr Frets kNone = {-1, -1, -1, -1, -1, -1}, kStandard = {40, 45, 50, 55, 59, 64};
struct Shape { Frets fret = kNone; bool found = false; };

class Hand {
public:
    Hand() { // kind of shape: 0 in the book, 1 a part of one, 2 the same but moved along the neck
        std::vector<Frets> all;
        for (int i = 0; i < kShapes; ++i) { Frets s; for (int k = 0; k < 6; ++k) { const char c = kBook[i * 6 + k]; s[k] = c == '.' ? -1 : c - 'A'; } all.push_back(s); book_[key(s)] = 0; if (i < kFirstShapes) first_[key(s)] = 0; }
        for (int i = 0; i < kShapes; ++i) for (int mask = 1; mask < 64; ++mask) {
            Frets s = all[i]; int n = 0; bool ok = true; for (int k = 0; k < 6; ++k) if (mask >> k & 1) { ok &= s[k] >= 0; ++n; } else s[k] = -1;
            if (ok && n > 2 && book_.emplace(key(s), 1).second) all.push_back(s);
        }
        for (const Frets& s : all) { const int z = low(s); if (z > 0) moved_[key(down(s, z))] = 0; }
    }
    // notes: MIDI, lowest first, no doubles. time: seconds. ringing: no silence since the last call. open: MIDI of the open strings.
    Shape next(const std::vector<int>& notes, double time, bool ringing, const Frets& open = kStandard) {
        if (open != open_) { open_ = open; forget(); }
        if (ringing && found_) { // strings that fade out don't move the others
            Frets s = kNone; size_t n = 0; for (int k = 0; k < 6; ++k) if (past_[k] >= 0 && std::count(notes.begin(), notes.end(), open_[k] + past_[k])) { s[k] = past_[k]; ++n; }
            if (n && n == notes.size()) return {s, true};
        }
        if (time - last_ > 3) forget();
        Shape best; if (notes.empty() || notes.size() > 6) return best;
        float most = -1e9f; Frets now = kNone; search(notes, 0, time - last_, now, best, most);
        if (best.found) { past_ = best.fret; found_ = true; last_ = time; int n = 0, sum = 0; for (int f : past_) if (f > 0) { ++n; sum += f; } if (n) { hand_ = double(sum) / n; placed_ = true; } }
        return best;
    }
    void forget() { found_ = placed_ = false; }
private:
    static int key(const Frets& s) { int r = 0; for (int f : s) r = r * 26 + f + 1; return r; }
    static int low(const Frets& s) { int z = 99; for (int f : s) if (f >= 0) z = std::min(z, f); return z; }
    static Frets down(Frets s, int z) { for (int& f : s) if (f >= 0) f -= z; return s; }
    void search(const std::vector<int>& notes, size_t i, double gap, Frets& now, Shape& best, float& most) const {
        if (i == notes.size()) { int lo = 99, hi = 0; for (int f : now) if (f > 0) { lo = std::min(lo, f); hi = std::max(hi, f); } if (hi && hi - lo > 5) return; const float s = score(now, gap, lo, hi); if (s > most) { most = s; best = {now, true}; } return; }
        for (int k = 0; k < 6; ++k) { const int f = notes[i] - open_[k]; if (now[k] >= 0 || f < 0 || f > kFrets) continue; now[k] = f; search(notes, i + 1, gap, now, best, most); now[k] = -1; }
    }
    float score(const Frets& c, double gap, int lo, int hi) const { // the sum of the clues, in the order of the table
        enum { Place = 0, Move = Place + 4 * 6 * 25, Span = Move + 2 * 3 * 25, Gaps = Span + 2 * 7, Keep = Gaps + 5, Lost = Keep + 2, Step = Lost + 4, Book = Step + 3 * 11, Order = Book + 6, Seen = Order + 2, End = Seen + 4 * 16 }; static_assert(End == kClues, "make the table again");
        int first = -1, last = -1, n = 0; bool order = true; float s = 0; for (int k = 0; k < 6; ++k) if (c[k] >= 0) { if (first < 0) first = k; else order &= open_[last] + c[last] <= open_[k] + c[k]; last = k; ++n; }
        const int many = n > 1;
        for (int k = 0; k < 6; ++k) if (c[k] >= 0) {
            s += kWeight[Seen + (placed_ * 2 + many) * 16 + kSeen[k][c[k]] - 'A'];
            s += kWeight[Place + ((placed_ * 2 + many) * 6 + k) * 25 + std::min(17, c[k])];
            if (placed_) s += kWeight[Move + (many * 3 + (gap < 0.4 ? 0 : gap < 1.2 ? 1 : 2)) * 25 + (c[k] ? std::clamp(int(std::nearbyint(c[k] - hand_)) + 12, 1, 24) : 0)];
        }
        s += kWeight[Span + (hi >= 12) * 7 + (hi ? hi - lo : 6)] + kWeight[Gaps + std::min(4, last - first + 1 - n)] + kWeight[Order + !order];
        if (found_) {
            int same = 0, moved = 0, before = 0, at = 0;
            for (int j = 0; j < 6; ++j) if (past_[j] >= 0) { ++before; at = j; for (int k = 0; k < 6; ++k) if (c[k] >= 0 && open_[k] + c[k] == open_[j] + past_[j]) ++(j == k ? same : moved); }
            s += same * kWeight[Keep + many]; if (moved) s += kWeight[Lost + std::min(3, moved)];
            if (n == 1 && before == 1) { const int d = open_[first] + c[first] - open_[at] - past_[at], jump = std::abs(d); s += kWeight[Step + (jump <= 2 ? 0 : jump <= 5 ? 1 : 2) * 11 + (d >= 0 ? first - at : at - first) + 5]; }
        } else s += (first_.count(key(c)) ? 2.0f : 0.0f) - 0.3f * hi; // out of silence: the usual shape, low on the neck
        if (n > 2) { const auto b = book_.find(key(c)); const int z = low(c); s += kWeight[Book + (b != book_.end() ? b->second : z > 0 && moved_.count(key(down(c, z))) ? 2 : 3)]; }
        return s;
    }
    std::unordered_map<int, int> book_, first_, moved_; Frets past_ = kNone, open_ = kStandard; bool found_ = false, placed_ = false; double hand_ = 0, last_ = -9;
};
}
