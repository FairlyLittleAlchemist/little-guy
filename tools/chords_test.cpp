#include "../app/chords.h"
#include "../app/fingers.h"
#include <cstdio>
int main() {
    struct T { std::vector<int> n; const wchar_t* want; const char* shape; } all[] = {
        {{40, 47, 52, 55, 59, 64}, L"Em", "022000"}, {{40, 47, 52, 56, 59, 64}, L"E", "022100"}, {{40, 47, 50, 55, 59, 64}, L"Em7", "020000"}, {{40, 47, 50, 56, 59, 64}, L"E7", "020100"}, {{45, 52, 57, 60, 64}, L"Am", "x02210"}, {{43, 47, 50, 55, 59, 67}, L"G", "320003"},
        {{48, 52, 55, 60, 64}, L"C", "x32010"}, {{50, 57, 62, 66}, L"D", "xx0232"}, {{41, 48, 53, 57, 60, 65}, L"F", "133211"}, {{45, 52, 57, 59, 64}, L"Asus2", "x02200"}, {{40, 45, 52, 57, 59, 64}, L"Esus4", "002200"}, {{40, 47, 52}, L"E5", "022xxx"}, {{47, 54, 59, 62, 66}, L"Bm", "x24432"},
        {{45, 52, 55, 61, 64}, L"A7", "x02020"}, {{48, 52, 55, 59, 64}, L"Cmaj7", "x32000"}, {{40, 48, 52, 55, 60, 64}, L"C/E", "032010"}, {{64}, L"E4", ""}, {{40, 52}, L"E", ""}, {{}, L"", ""}, {{45, 48, 51, 54}, L"Adim7", ""}, {{40, 41, 42}, L"E F F#", ""},
        {{50, 57, 60, 64}, L"Am(add4)/D", ""}, {{45, 50, 52, 57, 60, 64}, L"Am(add4)", ""}, {{45, 52, 55, 59, 60, 64}, L"Am9", ""}, {{40, 47, 50, 56, 61}, L"E7(13)", ""}, {{48, 52, 55, 57}, L"C6", ""}, {{45, 48, 51, 55}, L"Am7b5", ""}, {{45, 49, 53}, L"Aaug", ""}, {{40, 47, 50, 56, 67}, L"E7(#9)", ""}, {{45, 48, 52, 56}, L"Am(maj7)", ""},
        {{79}, L"G5", "xxxxx15"}, {{80}, L"G#5", "xxxxx16"}, {{88}, L"E6", "xxxxx24"}, {{69, 76, 81}, L"A5", "xxx141717"}, {{76, 80, 83}, L"E", "xxx212119"}, {{74, 78, 81}, L"D", "xxx191917"}, {{52, 59, 64, 68, 71, 76}, L"E", "121414131212"}};
    int bad = 0; const fingers::Hand fresh;
    for (auto& t : all) {
        const auto n = chords::name(t.n); auto hand = fresh; const auto s = hand.next(t.n, 0, false); std::string f; for (int v : s.fret) f += v < 0 ? "x" : std::to_string(v);
        const bool ok = n.title == t.want && (!*t.shape || f == t.shape); bad += !ok; std::printf("%s %-8ls %-28ls %s\n", ok ? "ok " : "BAD", n.title.c_str(), n.words.c_str(), f.c_str());
    }
    for (int n = 40; n <= 88; ++n) if (auto hand = fresh; !hand.next({n}, 0, false).found) { ++bad; std::printf("BAD note %d has no place on the neck\n", n); } // every note of a 24-fret guitar
    // one after the other: the hand stays where it is, and strings that fade out don't move the others
    struct S { std::vector<int> n; double at; bool ringing; const char* shape; };
    for (const std::vector<S>& play : {std::vector<S>{{{45, 52, 57, 60, 64}, 0, false, "x02210"}, {{45, 57, 64}, 1, true, "x0x2x0"}, {{45, 52, 57, 60, 64}, 5, true, "x02210"}},
                                       std::vector<S>{{{57, 64, 69, 72, 76}, 0, false, "x1214141312"}, {{71}, 0.5, false, "xxxx12x"}}, std::vector<S>{{{43, 50, 55}, 0, false, "355xxx"}, {{44, 51, 56}, 0.5, false, "466xxx"}},
                                       std::vector<S>{{{45, 52, 57, 60, 64, 69}, 0, false, "577555"}, {{62}, 0.5, false, "xxx7xx"}}}) {
        auto hand = fresh; for (const S& s : play) { std::string f; for (int v : hand.next(s.n, s.at, s.ringing).fret) f += v < 0 ? "x" : std::to_string(v); const bool ok = f == s.shape; bad += !ok; std::printf("%s then %s%s%s\n", ok ? "ok " : "BAD", f.c_str(), ok ? "" : ", wanted ", ok ? "" : s.shape); }
    }
    std::printf("%d wrong of %zu\n", bad, sizeof all / sizeof *all); return bad;
}
