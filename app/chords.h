// The name of a set of ringing notes, and one way to play them on a guitar in standard tuning.
#pragma once
#include <algorithm>
#include <string>
#include <vector>

namespace chords {
inline const wchar_t* letter(int note) { static const wchar_t* n[] = {L"C", L"C#", L"D", L"D#", L"E", L"F", L"F#", L"G", L"G#", L"A", L"A#", L"B"}; return n[(note % 12 + 12) % 12]; }
inline std::wstring note(int midi) { return letter(midi) + std::to_wstring(midi / 12 - 1); }

struct Name { std::wstring title, words; }; // "Em7", "E minor 7"

// A chord is a root, a third (or what stands in for it), a fifth and maybe a seventh. Whatever is left over is an added note.
// Every note that rings is tried as the root, and the simplest reading wins.
struct Reading { int cost = 1 << 20; std::wstring sign, words; };
inline Reading read(int set) { // set: which of the 12 steps above the root ring
    auto has = [&](int i) { return (set >> i & 1) != 0; };
    int left = set & ~1; auto use = [&](int i) { left &= ~(1 << i); }; Reading r; r.cost = 0;
    const bool major = has(4), minor = !major && has(3), four = !major && !minor && has(5), two = !major && !minor && !four && has(2);
    use(major ? 4 : minor ? 3 : four ? 5 : two ? 2 : 0);
    std::wstring stem, after, words, more; auto add = [&](const wchar_t* s, const wchar_t* w, int c) { after += (after.empty() ? L"" : L",") + std::wstring(s); more += L", " + std::wstring(w); r.cost += c; };
    const bool perfect = has(7), dim = minor && !perfect && has(6), aug = major && !perfect && !dim && has(8); use(perfect ? 7 : dim ? 6 : aug ? 8 : 0);
    const bool dim7 = dim && !has(10) && !has(11) && has(9), seven = has(10), maj7 = !seven && has(11), any = seven || maj7; use(dim7 ? 9 : seven ? 10 : maj7 ? 11 : 0);
    if (!major && !minor && !four && !two && (!perfect || any)) return {}; // no third and nothing in its place: only a power chord may do that
    const bool nine = any && has(2) && !two; if (nine) { use(2); r.cost += 1; }
    const std::wstring number = nine ? L"9" : any ? L"7" : L"", spoken = nine ? L"9" : L"7";
    if (dim7) { stem = L"dim7"; words = L"diminished 7"; r.cost += 1; }
    else if (dim && seven) { stem = L"m" + number + L"b5"; words = L"half diminished"; r.cost += 1; }
    else {
        stem = dim ? L"dim" : minor ? L"m" : aug ? L"aug" : L""; words = dim ? L"diminished" : minor ? L"minor" : aug ? L"augmented" : major ? L"major" : L""; r.cost += dim || aug;
        if (seven) { stem += number; words = major && !aug ? (nine ? L"ninth" : L"seventh") : words + (words.empty() ? (nine ? L"ninth" : L"seventh") : L" " + spoken); }
        else if (maj7) { stem += minor || dim ? L"(maj" + number + L")" : L"maj" + number; words += minor || dim ? L", major " + spoken : (words == L"major" ? L" " + spoken : L" major " + spoken); r.cost += minor || dim ? 2 : 0; }
        if (four || two) { stem += four ? L"sus4" : L"sus2"; words += (words.empty() ? L"" : L", ") + std::wstring(four ? L"suspended 4" : L"suspended 2"); r.cost += 1 + (any ? four ? 1 : 4 : 0); } // hardly anyone says 7sus2
        else if (!major && !minor) { stem = L"5"; words = L"power chord"; }
        if (!any && left >> 9 & 1 && (major || minor)) { use(9); stem += L"6"; words = major ? L"sixth" : words + L" 6"; r.cost += 2; }
    }
    if (!perfect && !dim && !aug) { more += L", no 5th"; r.cost += 3; }
    static const struct { int step; const wchar_t *low, *lowWords, *high, *highWords; int cost; } added[] = { // without and with a seventh
        {2, L"add9", L"added 9", L"9", L"added 9", 1}, {5, L"add4", L"added 4", L"11", L"added 11", 2}, {9, L"add6", L"added 6", L"13", L"added 13", 2}, {3, L"#9", L"sharp 9", L"#9", L"sharp 9", 1},
        {1, L"b9", L"flat 9", L"b9", L"flat 9", 3}, {6, L"#11", L"sharp 11", L"#11", L"sharp 11", 3}, {8, L"b13", L"flat 13", L"b13", L"flat 13", 3}, {7, L"5", L"with 5th", L"5", L"with 5th", 3}, {10, L"b7", L"flat 7", L"b7", L"flat 7", 4}, {11, L"maj7", L"major 7", L"maj7", L"major 7", 4}};
    for (const auto& x : added) if (left >> x.step & 1) add(any ? x.high : x.low, any ? x.highWords : x.lowWords, x.cost);
    r.sign = stem + (after.empty() ? L"" : L"(" + after + L")"); r.words = words + more; return r;
}

// notes: MIDI, lowest first
inline Name name(const std::vector<int>& notes) {
    if (notes.empty()) return {};
    int all = 0; for (int n : notes) all |= 1 << n % 12;
    const int bass = notes.front() % 12;
    if (!(all & (all - 1))) return {notes.size() == 1 ? note(notes[0]) : std::wstring(letter(bass)), notes.size() == 1 ? L"single note" : L"octaves"};
    Reading top; int root = 0;
    for (int i = 0; i < 12; ++i) {
        const int at = (bass + i) % 12; if (!(all >> at & 1)) continue;
        Reading r = read((all >> at | all << (12 - at)) & 0xFFF); r.cost += i ? 2 : 0; if (r.cost < top.cost) { top = r; root = at; }
    }
    if (top.cost > 6) { std::wstring s; for (int i = 0; i < 12; ++i) if (all >> (bass + i) % 12 & 1) s += (s.empty() ? L"" : L" ") + std::wstring(letter(bass + i)); return {s, L"several notes"}; }
    const bool turned = root != bass;
    return {letter(root) + top.sign + (turned ? std::wstring(L"/") + letter(bass) : L""), letter(root) + std::wstring(L" ") + top.words + (turned ? std::wstring(L", ") + letter(bass) + L" lowest" : L"")};
}

struct Shape { int fret[6]; bool found = false; }; // low E first, -1 = not played
inline void search(const std::vector<int>& notes, const int (&open)[6], size_t i, int from, int (&now)[6], Shape& best, int& cost) {
    if (i == notes.size()) {
        int lo = 99, hi = 0, first = -1, last = -1;
        for (int k = 0; k < 6; ++k) { if (now[k] < 0) continue; if (first < 0) first = k; last = k; if (now[k]) { lo = std::min(lo, now[k]); hi = std::max(hi, now[k]); } }
        if (hi && hi - lo > (lo >= 12 ? 4 : 3)) return; // the frets are narrower up there
        const int c = hi * 10 + (last - first + 1 - static_cast<int>(notes.size())) * 7;
        if (c < cost) { cost = c; std::copy(now, now + 6, best.fret); best.found = true; }
        return;
    }
    for (int k = from; k < 6; ++k) { const int f = notes[i] - open[k]; if (f < 0 || f > 24) continue; now[k] = f; search(notes, open, i + 1, k + 1, now, best, cost); now[k] = -1; }
}
constexpr int kStandard[6] = {40, 45, 50, 55, 59, 64};
inline Shape shape(const std::vector<int>& notes, const int (&open)[6] = kStandard) { Shape s; int now[6], cost = 1 << 20; std::fill(now, now + 6, -1); std::fill(s.fret, s.fret + 6, -1); if (!notes.empty() && notes.size() <= 6) search(notes, open, 0, 0, now, s, cost); return s; }
}
