// Switches between all inputs of this PC, slowly and in a hurry, and checks that the sound follows and nothing old stays.
#include "../app/capture.h"
#include "../app/ears.h"
#include <cstdio>
#pragma comment(lib, "ole32")
#pragma comment(lib, "user32")
int main() {
    const auto list = Capture::list(); std::printf("%zu inputs\n", list.size()); int bad = 0; std::atomic<size_t> got{0};
    {
        Ears ears; Capture c([&](const float* x, size_t n) { got += n; ears.hear(x, n); }, [&] { ears.forget(); });
        for (int i = 0; i < 12; ++i) {
            const size_t k = i % (list.size() + 1); if (i >= 8) for (int j = 0; j < 5; ++j) { c.choose(list[j % list.size()].id); Sleep(15); } // someone clicking fast
            c.choose(k ? list[k - 1].id : L""); ears.forget(); const ULONGLONG t0 = GetTickCount64(); while ((c.name() == L"Opening") && GetTickCount64() - t0 < 3000) Sleep(5);
            const ULONGLONG opened = GetTickCount64() - t0; got = 0; Sleep(700); const bool right = !k || c.name() == list[k - 1].name, ok = right && c.trouble().empty() && got > 20000 && got < 40000; bad += !ok;
            std::printf("%s input %zu opened in %llu ms, %zu samples in 0.7 s, level %.0f dB, %zu notes ringing, right name %d, trouble %d\n", ok ? "ok " : "BAD", k, opened, got.load(), ears.level(), ears.notes().size(), right, !c.trouble().empty());
        }
        c.choose(L"no such input"); Sleep(300); const bool ok = !c.trouble().empty() && ears.notes().empty() && ears.level() < -80; bad += !ok; std::printf("%s an input that is gone: says so and shows no old notes\n", ok ? "ok " : "BAD");
    }
    std::printf("%d wrong\n", bad); return bad;
}
