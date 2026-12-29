#include "../app/chords.h"
#include <cstdio>
int main() {
    struct T { std::vector<int> n; const wchar_t* want; const char* shape; } all[] = {
        {{40, 47, 52, 55, 59, 64}, L"Em", "022000"}, {{40, 47, 52, 56, 59, 64}, L"E", "022100"}, {{40, 47, 50, 55, 59, 64}, L"Em7", "020000"}, {{40, 47, 50, 56, 59, 64}, L"E7", "020100"}, {{45, 52, 57, 60, 64}, L"Am", "x02210"}, {{43, 47, 50, 55, 59, 67}, L"G", "320003"},
        {{48, 52, 55, 60, 64}, L"C", "x32010"}, {{50, 57, 62, 66}, L"D", "xx0232"}, {{41, 48, 53, 57, 60, 65}, L"F", "133211"}, {{45, 52, 57, 59, 64}, L"Asus2", "x02200"}, {{40, 45, 52, 57, 59, 64}, L"Esus4", "002200"}, {{40, 47, 52}, L"E5", "022xxx"}, {{47, 54, 59, 62, 66}, L"Bm", "x24432"},
        {{45, 52, 55, 61, 64}, L"A7", "x02020"}, {{48, 52, 55, 59, 64}, L"Cmaj7", "x32000"}, {{40, 48, 52, 55, 60, 64}, L"C/E", "032010"}, {{64}, L"E4", ""}, {{40, 52}, L"E", ""}, {{}, L"", ""}, {{45, 48, 51, 54}, L"Adim7", ""}, {{40, 41, 42}, L"E F F#", ""},
        {{50, 57, 60, 64}, L"Am(add4)/D", ""}, {{45, 50, 52, 57, 60, 64}, L"Am(add4)", ""}, {{45, 52, 55, 59, 60, 64}, L"Am9", ""}, {{40, 47, 50, 56, 61}, L"E7(13)", ""}, {{48, 52, 55, 57}, L"C6", ""}, {{45, 48, 51, 55}, L"Am7b5", ""}, {{45, 49, 53}, L"Aaug", ""}, {{40, 47, 50, 56, 67}, L"E7(#9)", ""}, {{45, 48, 52, 56}, L"Am(maj7)", ""}};
    int bad = 0;
    for (auto& t : all) {
        const auto n = chords::name(t.n); const auto s = chords::shape(t.n); std::string f; for (int v : s.fret) f += v < 0 ? "x" : std::to_string(v);
        const bool ok = n.title == t.want && (!*t.shape || f == t.shape); bad += !ok; std::printf("%s %-8ls %-28ls %s\n", ok ? "ok " : "BAD", n.title.c_str(), n.words.c_str(), f.c_str());
    }
    std::printf("%d wrong of %zu\n", bad, sizeof all / sizeof *all); return bad;
}
