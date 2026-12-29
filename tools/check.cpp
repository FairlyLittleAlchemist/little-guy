// check MODEL.bin SOUND.f32 OUT.f32: his answers for a whole recording (44.1 kHz, 32-bit floats), and how long he needs
#include "../engine/littleguy.h"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <memory>
static std::vector<char> read(const char* p) { std::ifstream f(p, std::ios::binary); return {std::istreambuf_iterator<char>(f), {}}; }
int main(int, char** a) {
    const auto model = read(a[1]), sound = read(a[2]); auto guy = std::make_unique<LittleGuy>(model.data(), model.size());
    const float* x = reinterpret_cast<const float*>(sound.data()); const size_t frames = sound.size() / 4 / LittleGuy::kHop; std::ofstream out(a[3], std::ios::binary); std::vector<double> ms;
    for (size_t i = 0; i < frames; ++i) {
        const auto t = std::chrono::steady_clock::now(); guy->hop(x + i * LittleGuy::kHop); ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
        float on[88]; for (int k = 0; k < 88; ++k) on[k] = guy->on[k]; out.write(reinterpret_cast<char*>(guy->sure), 352); out.write(reinterpret_cast<char*>(on), 352);
    }
    std::sort(ms.begin(), ms.end()); std::printf("%zu frames, middle %.2f ms, 99%% under %.2f ms, slowest %.2f ms (a frame lasts 20 ms)\n", frames, ms[frames / 2], ms[frames * 99 / 100], ms.back());
}
