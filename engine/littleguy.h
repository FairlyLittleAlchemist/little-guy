// Little guy: hears which guitar notes are ringing, live, on the processor alone. One header, no other libraries.
//   LittleGuy guy(bytes, size);  every 882 new samples at 44.1 kHz (20 ms):  guy.hop(samples)  ->  guy.on[0..87], MIDI 21 up
// The sound front end (three windows, 300 bands) and the harmonic positions follow JIT-MPE (Frieve-A/jit-mpe, MIT licence).
#pragma once
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

class LittleGuy {
public:
    static constexpr int kRate = 44100, kHop = 882, kNotes = 88, kLowest = 21;
    bool on[kNotes] = {};     // what is ringing now
    float sure[kNotes] = {};  // his answer for each note: above 0 is yes
    float quiet = -62.0f;     // dB: a quieter 20 ms counts as silence

    LittleGuy(const void* data, size_t bytes) {
        const char* d = static_cast<const char*>(data);
        if (bytes < 8 || memcmp(d, "LGUY0001", 8)) throw std::runtime_error("this is not a Little guy file");
        const float* p = reinterpret_cast<const float*>(d + 8);
        const float* end = p + (bytes - 8) / 4;
        auto take = [&](size_t n) { const float* at = p; p += n; if (p > end) throw std::runtime_error("the Little guy file is too short"); return at; };
        auto line = [&](int in, int out, bool bias = true) { Line l{take(size_t(in) * out), nullptr, in, out}; if (bias) l.b = take(out); return l; };
        auto norm = [&] { Norm n{take(D), nullptr}; n.b = take(D); return n; };
        auto attend = [&] { Attend a; a.norm = norm(); a.qkv = line(D, 3 * D, false); a.out = line(D, D); return a; };
        auto feed = [&] { Feed f; f.norm = norm(); f.up = line(D, 3 * D); f.down = line(3 * D, D); return f; };
        mean_ = take(900); std_ = take(900); embed_ = line(27, D); where_ = take(kTokens * D);
        for (auto& s : spectral_) { s.bias = take(4 * (2 * kTokens - 1)); s.attend = attend(); s.feed = feed(); }
        prefer_ = take(12 * 36); note_ = take(kNotes * D); hn_ = norm();
        const Line hq = line(D, 96); hkv_ = line(D, 192); hout_ = line(96, D); hint_ = take(3 * D);
        const float* lag = take(2 * 4 * kReach);
        for (int n = 0; n < 2; ++n) {
            Layer& l = layers_[n];
            l.lag = lag + n * 4 * kReach; l.time = attend(); l.first = feed(); l.bias = take(4 * (2 * kNotes - 1)); l.across = attend(); l.second = feed();
            l.keys.assign(size_t(kNotes) * D * kReach, 0.0f); l.values = l.keys;
        }
        end_ = norm(); out_ = line(D, 5); level_ = take(kNotes);
        if (p != end) throw std::runtime_error("the Little guy file is too long");
        for (int i = 0; i < kNotes; ++i) apply(hq, note_ + i * D, asks_[i]);
        places();
        const double ms[3] = {4096.0 / 48, 16384.0 / 48, 32}, fall[3] = {10, 20, 5};
        for (int i = 0; i < 3; ++i) ears_[i].build(ms[i], fall[i]);
        sound_.assign(ears_[1].n, 0.0f);
    }

    // The next 882 samples. Returns the loudness of these 20 ms in dB.
    float hop(const float* x) {
        std::memmove(sound_.data(), sound_.data() + kHop, (sound_.size() - kHop) * sizeof(float));
        std::memcpy(sound_.data() + sound_.size() - kHop, x, kHop * sizeof(float));
        double power = 0;
        for (int i = 0; i < kHop; ++i) power += double(x[i]) * x[i];
        const float db = static_cast<float>(10 * std::log10(power / kHop + 1e-20));
        think();
        hold(db >= quiet);
        return db;
    }

private:
    static constexpr int D = 32, kTokens = 100, kReach = 48, kHeads = 4, W = D / kHeads;
    struct Line { const float *w = nullptr, *b = nullptr; int in = 0, out = 0; };
    struct Norm { const float *a = nullptr, *b = nullptr; };
    struct Attend { Norm norm; Line qkv, out; };
    struct Feed { Norm norm; Line up, down; };
    struct Spectral { const float* bias; Attend attend; Feed feed; } spectral_[2];
    struct Layer { const float *lag, *bias; Attend time, across; Feed first, second; std::vector<float> keys, values; } layers_[2];

    // One window: weigh the newest n samples, Fourier transform, gather into 300 bands a third of a semitone apart.
    struct Ear {
        using C = std::complex<double>;
        int n = 0, size = 0;
        std::vector<double> window;
        std::vector<C> work, turn, unfold;
        std::vector<int> order, first;
        std::vector<std::vector<float>> weight;
        std::vector<float> size_of;
        void build(double ms, double fall) {
            const double pi = 3.14159265358979323846;
            n = static_cast<int>(std::lround(ms * kRate / 1000)); const int f = static_cast<int>(std::lround(fall * kRate / 1000)), r = n - f;
            for (size = 1; size < n;) size *= 2;
            window.resize(n); double sum = 0;
            for (int i = 0; i < r; ++i) window[i] = 0.5 * (1 - std::cos(pi * (i + 0.5) / r));
            for (int i = 0; i < f; ++i) window[r + i] = 0.5 * (1 + std::cos(pi * (i + 0.5) / f));
            for (double v : window) sum += v;
            for (double& v : window) v /= sum;
            const int h = size / 2;
            work.resize(h); order.resize(h); size_of.resize(h + 1);
            for (int i = 0; i < h / 2; ++i) turn.push_back(std::polar(1.0, -2 * pi * i / h));
            for (int i = 0; i <= h; ++i) unfold.push_back(std::polar(1.0, -2 * pi * i / size));
            for (int i = 0, j = 0; i < h; ++i) { order[i] = j; int bit = h >> 1; for (; j & bit; bit >>= 1) j ^= bit; j |= bit; }
            const double df = double(kRate) / size; auto hz = [](double m) { return 440 * std::pow(2.0, (m - 69) / 12); };
            for (int k = 0; k < 300; ++k) {
                const double c = 21 + (k - 1) / 3.0, fc = hz(c), fl = hz(c - 1 / 3.0), fh = hz(c + 1 / 3.0);
                std::vector<double> t; int at = -1; double all = 0;
                for (int j = 0; j <= h; ++j) {
                    const double b = j * df, v = std::max(0.0, std::min((b - fl) / (fc - fl), (fh - b) / (fh - fc)));
                    if (v > 0) { if (at < 0) at = j; t.resize(j - at + 1); t.back() = v; all += v; }
                }
                std::vector<float> w;
                if ((fh - fl) / 2 > df && all > 0) for (double v : t) w.push_back(static_cast<float>(v / all));
                else { at = static_cast<int>(std::floor(fc / df)); const double part = fc / df - at; w = {static_cast<float>(1 - part), static_cast<float>(part)}; }
                first.push_back(at); weight.push_back(w);
            }
        }
        void hear(const float* newest_end, float* bands) {
            const int h = size / 2; const float* x = newest_end - n;
            auto at = [&](int i) { return i < n ? x[i] * window[i] : 0.0; };
            for (int i = 0; i < h; ++i) work[order[i]] = C(at(2 * i), at(2 * i + 1));      // a real signal, two samples per complex number
            for (int len = 2, step = h / 2; len <= h; len *= 2, step /= 2)
                for (int i = 0; i < h; i += len)
                    for (int k = 0; k < len / 2; ++k) {
                        const C t = turn[size_t(k) * step], b = work[i + k + len / 2], a = work[i + k];
                        const C v(b.real() * t.real() - b.imag() * t.imag(), b.real() * t.imag() + b.imag() * t.real());
                        work[i + k] = a + v; work[i + k + len / 2] = a - v;
                    }
            for (int i = 0; i <= h; ++i) {
                const C a = work[i % h], b = std::conj(work[(h - i) % h]), even = 0.5 * (a + b), half = 0.5 * (a - b), odd(half.imag(), -half.real()), t = unfold[i];
                const double re = even.real() + odd.real() * t.real() - odd.imag() * t.imag(), im = even.imag() + odd.real() * t.imag() + odd.imag() * t.real();
                size_of[i] = static_cast<float>(std::sqrt(re * re + im * im));
            }
            for (int k = 0; k < 300; ++k) {
                double v = 0; const auto& w = weight[k];
                for (size_t j = 0; j < w.size(); ++j) v += w[j] * size_of[first[k] + j];
                bands[k] = static_cast<float>(std::log1p(1e4 * v));
            }
        }
    } ears_[3];

    static void apply(const Line& l, const float* x, float* y) {
        if (l.b) std::memcpy(y, l.b, l.out * sizeof(float)); else std::memset(y, 0, l.out * sizeof(float));
        for (int i = 0; i < l.in; ++i) { const float v = x[i]; const float* w = l.w + size_t(i) * l.out; for (int o = 0; o < l.out; ++o) y[o] += v * w[o]; }
    }
    static void apply(const Norm& n, const float* x, float* y) {
        float m = 0, s = 0;
        for (int i = 0; i < D; ++i) m += x[i];
        m /= D;
        for (int i = 0; i < D; ++i) s += (x[i] - m) * (x[i] - m);
        s = 1 / std::sqrt(s / D + 1e-5f);
        for (int i = 0; i < D; ++i) y[i] = (x[i] - m) * s * n.a[i] + n.b[i];
    }
    static void apply(const Feed& f, float* x) {
        float a[D], b[3 * D], c[D];
        apply(f.norm, x, a); apply(f.up, a, b);
        for (float& v : b) v = 0.5f * v * (1 + std::erf(v * 0.70710678f));
        apply(f.down, b, c);
        for (int i = 0; i < D; ++i) x[i] += c[i];
    }
    static void weigh(float* s, int n) { // softmax
        float top = s[0], sum = 0;
        for (int i = 1; i < n; ++i) top = std::max(top, s[i]);
        for (int i = 0; i < n; ++i) s[i] = std::exp(s[i] - top);
        for (int i = 0; i < n; ++i) sum += s[i];
        for (int i = 0; i < n; ++i) s[i] /= sum;
    }
    // Everyone in a row of L looks at everyone, with a learned liking for each distance.
    template <int L> static void look(const Attend& a, const float* bias, float* x) {
        static thread_local float q[L][D], k[D][L], v[D][L];
        for (int i = 0; i < L; ++i) {
            float y[D], t[3 * D]; apply(a.norm, x + i * D, y); apply(a.qkv, y, t); std::memcpy(q[i], t, sizeof q[i]);
            for (int d = 0; d < D; ++d) { k[d][i] = t[D + d]; v[d][i] = t[2 * D + d]; }
        }
        for (int i = 0; i < L; ++i) {
            float y[D], z[D];
            for (int h = 0; h < kHeads; ++h) {
                float s[L]; const float* away = bias + h * (2 * L - 1) + L - 1 - i;
                for (int j = 0; j < L; ++j) s[j] = away[j];
                for (int d = h * W; d < (h + 1) * W; ++d) { const float u = q[i][d] * 0.35355339f; for (int j = 0; j < L; ++j) s[j] += u * k[d][j]; }
                weigh(s, L);
                for (int d = h * W; d < (h + 1) * W; ++d) { float u = 0; for (int j = 0; j < L; ++j) u += s[j] * v[d][j]; y[d] = u; }
            }
            apply(a.out, y, z);
            for (int d = 0; d < D; ++d) x[i * D + d] += z[d];
        }
    }
    void places() { // where the harmonics of each note lie among the 100 semitones
        const double harmonic[18] = {0.5, 1, 1.5, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
        for (int p = 0; p < kNotes; ++p) {
            int at[kTokens]; std::fill(at, at + kTokens, -1);
            for (int k = 35; k >= 0; --k) { const int t = static_cast<int>(std::floor(p + 12 * std::log2(harmonic[k / 2]) + 0.01)) + k % 2; if (t >= 0 && t < kTokens) at[t] = k; }
            for (int t = 0; t < kTokens; ++t) if (at[t] >= 0) { token_[p].push_back(t); place_[p].push_back(at[t]); }
        }
    }
    void think() {
        float bands[3][300]; float h[kTokens][D]; static_assert(sizeof(float) == 4, "");
        for (int w = 0; w < 3; ++w) ears_[w].hear(sound_.data() + sound_.size(), bands[w]);
        std::memmove(recent_, recent_[1], sizeof recent_[0] * 2);
        for (int t = 0; t < kTokens; ++t) for (int w = 0; w < 3; ++w) for (int b = 0; b < 3; ++b) { const int i = w * 300 + t * 3 + b; recent_[2][t][w * 3 + b] = (bands[w][t * 3 + b] - mean_[i]) / std_[i]; }
        for (int t = 0; t < kTokens; ++t) {
            float x[27]; for (int r = 0; r < 3; ++r) std::memcpy(x + 9 * r, recent_[r][t], 9 * sizeof(float));
            apply(embed_, x, h[t]); for (int d = 0; d < D; ++d) h[t][d] += where_[t * D + d];
        }
        for (const auto& s : spectral_) { look<kTokens>(s.attend, s.bias, h[0]); for (auto& row : h) apply(s.feed, row); }

        static thread_local float key[kTokens][96], value[kTokens][96]; float z[kNotes][D]; // each note asks at its own harmonics
        for (int t = 0; t < kTokens; ++t) { float y[D], kv[192]; apply(hn_, h[t], y); apply(hkv_, y, kv); std::memcpy(key[t], kv, sizeof key[t]); std::memcpy(value[t], kv + 96, sizeof value[t]); }
        for (int p = 0; p < kNotes; ++p) {
            const int n = static_cast<int>(token_[p].size()); float y[96] = {};
            for (int a = 0; a < 12; ++a) {
                float s[kTokens]; const float* q = asks_[p] + 8 * a;
                for (int i = 0; i < n; ++i) { const float* k = key[token_[p][i]] + 8 * a; float u = 0; for (int d = 0; d < 8; ++d) u += q[d] * k[d]; s[i] = u * 0.35355339f + prefer_[a * 36 + place_[p][i]]; }
                weigh(s, n);
                for (int i = 0; i < n; ++i) { const float* v = value[token_[p][i]] + 8 * a; for (int d = 0; d < 8; ++d) y[8 * a + d] += s[i] * v[d]; }
            }
            apply(hout_, y, z[p]); for (int d = 0; d < D; ++d) z[p][d] += note_[p * D + d] + hint_[d];
        }

        const int now = static_cast<int>(frame_ % kReach), known = static_cast<int>(std::min<int64_t>(frame_ + 1, kReach)); ++frame_;
        for (auto& l : layers_) {
            float order[kHeads][kReach];      // the learned liking for each age, laid out like the memory
            for (int a = 0; a < kHeads; ++a) for (int back = 0; back < known; ++back) order[a][(now - back + kReach) % kReach] = l.lag[a * kReach + back];
            for (int p = 0; p < kNotes; ++p) {      // each note looks back at its own last second
                float x[D], t[3 * D], y[D], u[D]; apply(l.time.norm, z[p], x); apply(l.time.qkv, x, t);
                float *K = &l.keys[size_t(p) * D * kReach], *V = &l.values[size_t(p) * D * kReach];
                for (int d = 0; d < D; ++d) { K[d * kReach + now] = t[D + d]; V[d * kReach + now] = t[2 * D + d]; }
                for (int a = 0; a < kHeads; ++a) {
                    float s[kReach]; std::memcpy(s, order[a], sizeof s);
                    for (int d = a * W; d < (a + 1) * W; ++d) { const float q = t[d] * 0.35355339f; for (int j = 0; j < known; ++j) s[j] += q * K[d * kReach + j]; }
                    weigh(s, known);
                    for (int d = a * W; d < (a + 1) * W; ++d) { float w = 0; for (int j = 0; j < known; ++j) w += s[j] * V[d * kReach + j]; y[d] = w; }
                }
                apply(l.time.out, y, u); for (int d = 0; d < D; ++d) z[p][d] += u[d];
                apply(l.first, z[p]);
            }
            look<kNotes>(l.across, l.bias, z[0]); for (auto& row : z) apply(l.second, row);
        }
        for (int p = 0; p < kNotes; ++p) { float x[D], y[5]; apply(end_, z[p], x); apply(out_, x, y); sure[p] = y[2] + level_[p]; }
    }
    // Keeps a note until it is clearly gone or something new is played; otherwise long notes vanish early.
    void hold(bool loud) {
        bool fresh = false;
        for (int i = 0; i < kNotes; ++i) fresh |= sure[i] >= 0 && !on[i];
        since_ = fresh ? 0 : since_ + 1;
        for (int i = 0; i < kNotes; ++i) {
            const bool yes = sure[i] >= 0; low_[i] = yes ? 0 : low_[i] + 1;
            on[i] = loud && (yes || (on[i] && sure[i] >= -4 && !(since_ <= 15 && low_[i] >= 3)));
        }
    }

    const float *mean_, *std_, *where_, *prefer_, *note_, *hint_, *level_;
    Line embed_, hkv_, hout_, out_; Norm hn_, end_;
    float asks_[kNotes][96], recent_[3][kTokens][9] = {};
    std::vector<int> token_[kNotes], place_[kNotes];
    std::vector<float> sound_;
    int64_t frame_ = 0;
    int since_ = 99, low_[kNotes] = {};
};
