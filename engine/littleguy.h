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
#include <immintrin.h>
#include <intrin.h>

// Eight numbers at once on processors from about 2013 on, four on any other.
namespace wide {
struct V8 { static constexpr int N = 8; __m256 v; static V8 of(const float* p) { return {_mm256_loadu_ps(p)}; } static V8 all(float x) { return {_mm256_set1_ps(x)}; } void to(float* p) const { _mm256_storeu_ps(p, v); }
    static V8 add(V8 s, V8 a, V8 b) { return {_mm256_fmadd_ps(a.v, b.v, s.v)}; } static V8 top(V8 a, V8 b) { return {_mm256_max_ps(a.v, b.v)}; } static V8 round(V8 a) { return {_mm256_round_ps(a.v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)}; }
    static V8 one(V8 a) { return {_mm256_div_ps(_mm256_set1_ps(1), a.v)}; } static V8 power(V8 e) { return {_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(e.v), _mm256_set1_epi32(127)), 23))}; } friend V8 operator*(V8 a, V8 b) { return {_mm256_mul_ps(a.v, b.v)}; } friend V8 operator+(V8 a, V8 b) { return {_mm256_add_ps(a.v, b.v)}; } static void end() { _mm256_zeroupper(); } };
struct V4 { static constexpr int N = 4; __m128 v; static V4 of(const float* p) { return {_mm_loadu_ps(p)}; } static V4 all(float x) { return {_mm_set1_ps(x)}; } void to(float* p) const { _mm_storeu_ps(p, v); }
    static V4 add(V4 s, V4 a, V4 b) { return {_mm_add_ps(_mm_mul_ps(a.v, b.v), s.v)}; } static V4 top(V4 a, V4 b) { return {_mm_max_ps(a.v, b.v)}; } static V4 round(V4 a) { return {_mm_cvtepi32_ps(_mm_cvtps_epi32(a.v))}; }
    static V4 one(V4 a) { return {_mm_div_ps(_mm_set1_ps(1), a.v)}; } static V4 power(V4 e) { return {_mm_castsi128_ps(_mm_slli_epi32(_mm_add_epi32(_mm_cvtps_epi32(e.v), _mm_set1_epi32(127)), 23))}; } friend V4 operator*(V4 a, V4 b) { return {_mm_mul_ps(a.v, b.v)}; } friend V4 operator+(V4 a, V4 b) { return {_mm_add_ps(a.v, b.v)}; } static void end() {} };
inline bool eight() { int r[4]; __cpuid(r, 0); if (r[0] < 7) return false; __cpuidex(r, 1, 0); if ((r[2] & 0x18001000) != 0x18001000 || (_xgetbv(0) & 6) != 6) return false; __cpuidex(r, 7, 0); return (r[1] & 32) != 0; }
// y[0..out) += sum over i of x[i] * row(i)[0..out), a few registers at a time.
template <class V, int K, class Row> inline void strip(const float* x, int in, Row row, float* y, int o) {
    V s[K]; for (int k = 0; k < K; ++k) s[k] = V::of(y + o + k * V::N);
    for (int i = 0; i < in; ++i) { const V a = V::all(x[i]); const float* w = row(i) + o; for (int k = 0; k < K; ++k) s[k] = V::add(s[k], a, V::of(w + k * V::N)); }
    for (int k = 0; k < K; ++k) s[k].to(y + o + k * V::N);
}
template <class V, class Row> inline void sum(const float* x, int in, Row row, float* y, int out) {
    int o = 0;
    for (; o + 8 * V::N <= out; o += 8 * V::N) strip<V, 8>(x, in, row, y, o);
    for (; o + 4 * V::N <= out; o += 4 * V::N) strip<V, 4>(x, in, row, y, o);
    for (; o + V::N <= out; o += V::N) strip<V, 1>(x, in, row, y, o);
    if (o < out) for (int i = 0; i < in; ++i) { const float a = x[i]; const float* w = row(i); for (int q = o; q < out; ++q) y[q] += a * w[q]; }
}
template <class V> inline V exp(V x) {      // Cephes' expf
    x = V::top(x, V::all(-87.0f)); const V n = V::round(x * V::all(1.44269504f)); x = V::add(V::add(x, n, V::all(-0.693359375f)), n, V::all(2.12194440e-4f));
    V p = V::all(1.9875691500e-4f); for (float c : {1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f, 5.0000001201e-1f, 1.0f, 1.0f}) p = V::add(V::all(c), p, x);
    return p * V::power(n);
}
template <class V> inline void bend(float* x, int n) {      // gelu: x * (1 + erf(x / sqrt 2)) / 2, erf after Abramowitz and Stegun 7.1.26
    for (int i = 0; i < n; i += V::N) {
        const V v = V::of(x + i), a = V::top(v, v * V::all(-1.0f)) * V::all(0.70710678f), t = V::one(V::add(V::all(1.0f), a, V::all(0.3275911f)));
        V p = V::all(1.061405429f); for (float c : {-1.453152027f, 1.421413741f, -0.284496736f, 0.254829592f}) p = V::add(V::all(c), p, t);
        const V tail = p * t * exp(a * a * V::all(-1.0f)) * V::all(0.5f);      // the part beyond |x|
        (V::top(v, V::all(0.0f)) + a * tail * V::all(-1.41421356f)).to(x + i);
    }
}
template <class V> inline void weigh(float* s, int n) {      // softmax; s has room for a full register at the end
    float top = s[0], all = 0; for (int i = 1; i < n; ++i) top = std::max(top, s[i]);
    const V t = V::all(-top); for (int i = 0; i < n; i += V::N) exp(V::of(s + i) + t).to(s + i);
    for (int i = 0; i < n; ++i) all += s[i];
    const V u = V::all(1 / all); for (int i = 0; i < n; i += V::N) (V::of(s + i) * u).to(s + i);
}
}

class LittleGuy {
public:
    static constexpr int kRate = 44100, kHop = 882, kNotes = 88, kLowest = 21;
    bool on[kNotes] = {};     // what is ringing now
    float sure[kNotes] = {};  // his answer for each note: above 0 is yes
    float quiet = -62.0f;     // dB: a quieter 20 ms counts as silence
    static constexpr int kWaits = 5, kWait[kWaits] = {0, 20, 40, 80, 160};      // how long he may listen on before he answers, in ms
    int wait = 2;             // which of them

    const float* answers(int w) const { return every_[w]; }      // the same as sure, for each way of waiting

    // The notes somebody asks for, or none. He was taught with wrong requests too, so this is a hint and not an order. Copies of him are allowed.
    void tell(const bool* notes) { told_ = false; for (int n = 0; n < kNotes; ++n) { want_[n] = notes && notes[n]; told_ |= want_[n]; } }

    LittleGuy(const void* data, size_t bytes) {
        const char* d = static_cast<const char*>(data);
        if (bytes < 12 || memcmp(d, "LGUY0003", 8)) throw std::runtime_error("this is not a file for this Little guy");
        const float* p = reinterpret_cast<const float*>(d + 8);
        const float* end = p + (bytes - 8) / 4;
        auto take = [&](size_t n) { const float* at = p; p += n; if (p > end) throw std::runtime_error("the Little guy file is too short"); return at; };
        auto line = [&](int in, int out, bool bias = true) { Line l{take(size_t(in) * out), nullptr, in, out}; if (bias) l.b = take(out); return l; };
        auto norm = [&](int size = D) { Norm n{take(size), nullptr}; n.b = take(size); return n; };
        auto attend = [&] { Attend a; a.norm = norm(); a.qkv = line(D, 3 * D, false); a.out = line(D, D); return a; };
        auto feed = [&] { Feed f; f.norm = norm(); f.up = line(D, 3 * D); f.down = line(3 * D, D); return f; };
        fast_ = *take(1) > 0;
        mean_ = take(600); std_ = take(600); first_ = take(C * 2 * 21); first_b_ = take(C);
        for (auto& s : steps_) { s.wide = take(C * 21); s.wide_b = take(C); s.mix = line(C, C); s.past.assign(3 * C * kRow, 0.0f); }
        gather_ = take(18 * C * E); gather_b_ = take(E); each_ = take(kNotes * E);
        interval_ = take(15 * E * 16); interval_b_ = take(16); back_ = line(16, E); ear_norm_ = norm(E); join_ = line(E, D);
        note_ = take(kNotes * D); hint_ = take(3 * D); share_ = line(D, 12); left_ = line(36, D); page_in_ = line(6, D); page_out_ = line(D, D);
        const float* lag = take(2 * 4 * kReach);
        for (int n = 0; n < 2; ++n) {
            Layer& l = layers_[n];
            l.lag = lag + n * 4 * kReach; l.time = attend(); l.first = feed(); l.bias = take(4 * (2 * kNotes - 1)); l.across = attend(); l.second = feed();
            l.keys.assign(size_t(kNotes) * D * kReach, 0.0f); l.values = l.keys;
        }
        end_ = norm(); out_ = line(D, 5);
        if (fast_) { quick1_ = take(15 * Q); quick1_b_ = take(Q); quick2_ = take(15 * Q * Q); quick2_b_ = take(Q); quick_sum_ = line(kSlices * Q, 16); quick_read_ = take(8 * 16 * D); quick_floor_ = take(kNotes * D); quick_out_ = line(D, D); }
        level_ = take(kWaits * kNotes);
        if (p != end) throw std::runtime_error("the Little guy file is too long");
        for (int n = 0; n < kNotes; ++n) for (int h = 1; h <= 12; ++h) { const int at = 3 * n + 1 + static_cast<int>(std::floor(36 * std::log2(double(h)) + 0.5)); overtone_[n][h - 1] = at < kBands ? at : -1; }
        const double tap[18] = {0.5, 1, 1.5, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
        for (int k = 0; k < 18; ++k) tap_[k] = 1 + static_cast<int>(std::floor(36 * std::log2(tap[k]) + 0.5));
        ears_[0].build(4096.0 / 48, 10); ears_[1].build(16384.0 / 48, 20);
        for (auto& row : slices_) for (float& v : row) v = -1.5f;      // silence
        if (fast_) { const double ms[3] = {23.2, 11.6, 5.8}, fall[3] = {3, 2, 1.5}, from[4] = {0, 400, 1600, 1e9}; for (int i = 0; i < 3; ++i) slice_[i].build(ms[i], fall[i], 2048, from[i], from[i + 1]);
            for (int n = 0; n < kNotes; ++n) for (int h = 1; h <= 8; ++h) { const double at = std::nearbyint(6 * std::log2(440 * std::pow(2.0, (n - 48) / 12.0) * h / 80)); quick_at_[n][h - 1] = at >= 0 && at < kQuick ? static_cast<int>(at) : -1; } }
        for (auto& page : pages_) for (auto& row : page) { row[0] = row[2] = row[4] = row[5] = 0; row[1] = 1 / (1 + std::exp(20.0f)); row[3] = 1; }
        std::fill(gap_, gap_ + kNotes, 100.0f);
        sound_.assign(ears_[1].n, 0.0f);
    }

    // The next 882 samples. Returns the loudness of these 20 ms in dB.
    float hop(const float* x) {
        std::memmove(sound_.data(), sound_.data() + kHop, (sound_.size() - kHop) * sizeof(float));
        std::memcpy(sound_.data() + sound_.size() - kHop, x, kHop * sizeof(float));
        double power = 0;
        for (int i = 0; i < kHop; ++i) power += double(x[i]) * x[i];
        const float db = static_cast<float>(10 * std::log10(power / kHop + 1e-20));
        if (eight_) { think<wide::V8>(); wide::V8::end(); } else think<wide::V4>();
        hold(db >= quiet);
        return db;
    }

private:
    static constexpr int D = 32, kReach = 48, kHeads = 4, W = D / kHeads, kBands = 300, kPad = 192, kRow = kBands + 2 * kPad, C = 24, E = 64, kSlices = 7, kQuick = 48, Q = 12;
    struct Line { const float *w = nullptr, *b = nullptr; int in = 0, out = 0; };
    struct Norm { const float *a = nullptr, *b = nullptr; };
    struct Attend { Norm norm; Line qkv, out; };
    struct Feed { Norm norm; Line up, down; };
    struct Step { const float *wide, *wide_b; Line mix; std::vector<float> past; int turn = 0; } steps_[7];
    struct Layer { const float *lag, *bias; Attend time, across; Feed first, second; std::vector<float> keys, values; } layers_[2];

    // One window: weigh the newest n samples, Fourier transform, gather into 300 bands a third of a semitone apart, or (for the fast ears) into 48 bands two semitones apart.
    struct Ear {
        using Z = std::complex<double>;
        int n = 0, size = 0;
        std::vector<double> window;
        std::vector<Z> work, turn, unfold;
        std::vector<int> order, first;
        std::vector<std::vector<float>> weight;
        std::vector<float> size_of;
        void build(double ms, double fall, int least = 1, double from = -1, double to = 0) { // from, to: the part of the 48 fast bands this window listens to
            const double pi = 3.14159265358979323846;
            n = static_cast<int>(std::lround(ms * kRate / 1000)); const int f = static_cast<int>(std::lround(fall * kRate / 1000)), r = n - f;
            for (size = least; size < n;) size *= 2;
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
            if (from >= 0) {
                for (int k = 0; k < kQuick; ++k) {
                    const double fc = 80 * std::pow(2.0, k / 6.0), wide = std::max(fc * (std::pow(2.0, 1 / 6.0) - 1), df); int at = 0; std::vector<float> w; double all = 0;
                    if (fc >= from && fc < to) for (int j = 0; j <= h; ++j) { const double v = 1 - std::fabs(j * df - fc) / wide; if (v > 0) { if (w.empty()) at = j; w.push_back(static_cast<float>(v)); all += v; } }
                    for (float& v : w) v = static_cast<float>(v / all);
                    first.push_back(at); weight.push_back(w);
                }
                return;
            }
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
        void listen(const float* newest_end) {
            const int h = size / 2; const float* x = newest_end - n;
            auto at = [&](int i) { return i < n ? x[i] * window[i] : 0.0; };
            for (int i = 0; i < h; ++i) work[order[i]] = Z(at(2 * i), at(2 * i + 1));      // a real signal, two samples per complex number
            for (int len = 2, step = h / 2; len <= h; len *= 2, step /= 2)
                for (int i = 0; i < h; i += len)
                    for (int k = 0; k < len / 2; ++k) {
                        const Z t = turn[size_t(k) * step], b = work[i + k + len / 2], a = work[i + k];
                        const Z v(b.real() * t.real() - b.imag() * t.imag(), b.real() * t.imag() + b.imag() * t.real());
                        work[i + k] = a + v; work[i + k + len / 2] = a - v;
                    }
            for (int i = 0; i <= h; ++i) {
                const Z a = work[i % h], b = std::conj(work[(h - i) % h]), even = 0.5 * (a + b), half = 0.5 * (a - b), odd(half.imag(), -half.real()), t = unfold[i];
                const double re = even.real() + odd.real() * t.real() - odd.imag() * t.imag(), im = even.imag() + odd.real() * t.imag() + odd.imag() * t.real();
                size_of[i] = static_cast<float>(std::sqrt(re * re + im * im));
            }
        }
        void hear(const float* newest_end, float* bands) { gather(newest_end, bands, true); }
        void gather(const float* newest_end, float* bands, bool level = false) {
            listen(newest_end);
            for (size_t k = 0; k < weight.size(); ++k) {
                const auto& w = weight[k]; if (w.empty()) continue;
                double v = 0; for (size_t j = 0; j < w.size(); ++j) v += w[j] * size_of[first[k] + j];
                bands[k] = static_cast<float>(level ? std::log1p(1e4 * v) : v);
            }
        }
    } ears_[2], slice_[3];

    template <class V> static void apply(const Line& l, const float* x, float* y) {
        if (l.b) std::memcpy(y, l.b, l.out * sizeof(float)); else std::memset(y, 0, l.out * sizeof(float));
        const float* w = l.w; const int n = l.out; wide::sum<V>(x, l.in, [=](int i) { return w + size_t(i) * n; }, y, n);
    }
    template <int N = D> static void apply(const Norm& n, const float* x, float* y) {
        float m = 0, s = 0;
        for (int i = 0; i < N; ++i) m += x[i];
        m /= N;
        for (int i = 0; i < N; ++i) s += (x[i] - m) * (x[i] - m);
        s = 1 / std::sqrt(s / N + 1e-5f);
        for (int i = 0; i < N; ++i) y[i] = (x[i] - m) * s * n.a[i] + n.b[i];
    }
    template <class V> static void apply(const Feed& f, float* x) {
        float a[D], b[3 * D], c[D];
        apply(f.norm, x, a); apply<V>(f.up, a, b);
        wide::bend<V>(b, 3 * D);
        apply<V>(f.down, b, c);
        for (int i = 0; i < D; ++i) x[i] += c[i];
    }
    // Everyone in a row of L looks at everyone, with a learned liking for each distance.
    template <class V, int L> static void look(const Attend& a, const float* bias, float* x) {
        static thread_local float q[L][D], k[D][L], v[L][D];
        for (int i = 0; i < L; ++i) {
            float y[D], t[3 * D]; apply(a.norm, x + i * D, y); apply<V>(a.qkv, y, t); for (int d = 0; d < D; ++d) q[i][d] = t[d] * 0.35355339f; std::memcpy(v[i], t + 2 * D, sizeof v[i]);
            for (int d = 0; d < D; ++d) k[d][i] = t[D + d];
        }
        for (int i = 0; i < L; ++i) {
            float y[D] = {}, z[D];
            for (int h = 0; h < kHeads; ++h) {
                float s[L + 8]; std::memcpy(s, bias + h * (2 * L - 1) + L - 1 - i, L * sizeof(float));
                const float *key = k[h * W], *value = v[0] + h * W;
                wide::sum<V>(q[i] + h * W, W, [=](int d) { return key + d * L; }, s, L); wide::weigh<V>(s, L); wide::sum<V>(s, L, [=](int j) { return value + j * D; }, y + h * W, W);
            }
            apply<V>(a.out, y, z);
            for (int d = 0; d < D; ++d) x[i * D + d] += z[d];
        }
    }
    // JIT-MPE's ears: convolutions over three steps, then every note gathers its overtones and compares itself with fixed intervals.
    template <class V> void ears(const float (*bands)[kBands], float (*z)[D]) {
        static thread_local float h[C][kRow], y[C][kBands], v[kNotes][E]; const float* at[42];
        std::memcpy(heard_[0], heard_[1], sizeof heard_[0]); std::memcpy(heard_[1], heard_[2], sizeof heard_[0]);
        for (int w = 0; w < 2; ++w) for (int f = 0; f < kBands; ++f) heard_[2][w][kPad + f] = (bands[w][f] - mean_[w * kBands + f]) / std_[w * kBands + f];
        for (int w = 0; w < 2; ++w) for (int r = 0; r < 3; ++r) for (int k = 0; k < 7; ++k) at[w * 21 + r * 7 + k] = heard_[r][w] + kPad + k - 3;
        for (int c = 0; c < C; ++c) { std::fill(y[c], y[c] + kBands, first_b_[c]); wide::sum<V>(first_ + c * 42, 42, [&](int i) { return at[i]; }, y[c], kBands); std::memset(h[c], 0, sizeof h[c]); for (int f = 0; f < kBands; ++f) h[c][kPad + f] = std::max(0.0f, y[c][f]); }
        for (int n = 0; n < 7; ++n) {
            Step& s = steps_[n]; float* now = s.past.data() + size_t((s.turn + 2) % 3) * C * kRow; std::memcpy(now, h, sizeof h);
            for (int c = 0; c < C; ++c) {
                for (int r = 0; r < 3; ++r) for (int k = 0; k < 7; ++k) at[r * 7 + k] = s.past.data() + (size_t((s.turn + r) % 3) * C + c) * kRow + kPad + (k - 3) * kGap[n];
                std::fill(y[c], y[c] + kBands, s.wide_b[c]); wide::sum<V>(s.wide + c * 21, 21, [&](int i) { return at[i]; }, y[c], kBands);
            }
            s.turn = (s.turn + 1) % 3;
            for (int c = 0; c < C; ++c) { float w[C], m[kBands]; for (int i = 0; i < C; ++i) w[i] = s.mix.w[i * C + c]; std::fill(m, m + kBands, s.mix.b[c]); wide::sum<V>(w, C, [&](int i) { return y[i]; }, m, kBands); for (int f = 0; f < kBands; ++f) h[c][kPad + f] += std::max(0.0f, m[f]); }
        }
        for (int p = 0; p < kNotes; ++p) {
            float x[18 * C]; for (int k = 0; k < 18; ++k) { const int f = tap_[k] + 3 * p; for (int c = 0; c < C; ++c) x[k * C + c] = f < 0 || f >= kBands ? 0.0f : h[c][kPad + f]; }
            for (int e = 0; e < E; ++e) v[p][e] = gather_b_[e] + each_[p * E + e];
            int some[18 * C], n = 0; for (int i = 0; i < 18 * C; ++i) { some[n] = i; x[n] = x[i]; n += x[i] != 0; }      // many are silent
            const float* w = gather_; wide::sum<V>(x, n, [&some, w](int i) { return w + size_t(some[i]) * E; }, v[p], E); for (float& a : v[p]) a = std::max(0.0f, a);
        }
        static thread_local float few[kNotes][E]; static thread_local int which[kNotes][E]; int many[kNotes];
        for (int p = 0; p < kNotes; ++p) { int n = 0; for (int e = 0; e < E; ++e) { which[p][n] = e; few[p][n] = v[p][e]; n += v[p][e] != 0; } many[p] = n; }
        static const int offset[15] = {0, 1, -1, 2, -2, 5, -5, 7, -7, 12, -12, 19, -19, 24, -24};
        for (int p = 0; p < kNotes; ++p) {
            float r[16], a[E], b[E]; std::memcpy(r, interval_b_, sizeof r);
            for (int k = 0; k < 15; ++k) { const int q = p + offset[k]; if (q < 0 || q >= kNotes) continue; const float* w = interval_ + size_t(k) * E * 16; wide::sum<V>(few[q], many[q], [w, s = which[q]](int e) { return w + s[e] * 16; }, r, 16); }
            for (float& x : r) x = std::max(0.0f, x);
            apply<V>(back_, r, a); for (int e = 0; e < E; ++e) a[e] += v[p][e];
            apply<E>(ear_norm_, a, b); apply<V>(join_, b, z[p]); for (int d = 0; d < D; ++d) z[p][d] += note_[p * D + d];
        }
    }
    // Fast ears: seven slices inside these 20 ms, and the fourteen before them.
    template <class V> void quick(float (*z)[D]) {
        std::memmove(slices_, slices_[kSlices], sizeof slices_[0] * 2 * kSlices);
        for (int s = 0; s < kSlices; ++s) { float* row = slices_[2 * kSlices + s]; std::fill(row, row + kQuick, 0.0f); for (auto& e : slice_) e.gather(sound_.data() + sound_.size() - (kSlices - 1 - s) * (kHop / kSlices), row); for (int b = 0; b < kQuick; ++b) row[b] = (static_cast<float>(std::log1p(1e4 * row[b])) - 3) / 2; }
        static thread_local float a[Q][17][kQuick], b[Q][kSlices][kQuick]; float g[kQuick][16];
        for (int c = 0; c < Q; ++c) for (int t = 0; t < 17; ++t) { float* y = a[c][t]; std::fill(y, y + kQuick, quick1_b_[c]); for (int r = 0; r < 5; ++r) for (int k = 0; k < 3; ++k) { const float w = quick1_[(c * 5 + r) * 3 + k]; const float* x = slices_[t + r]; for (int f = std::max(0, 1 - k); f < std::min(kQuick, kQuick + 1 - k); ++f) y[f] += w * x[f + k - 1]; } for (int f = 0; f < kQuick; ++f) y[f] = std::max(0.0f, y[f]); }
        for (int c = 0; c < Q; ++c) for (int t = 0; t < kSlices; ++t) { const int from = t + 2; float* y = b[c][t]; std::fill(y, y + kQuick, quick2_b_[c]); for (int i = 0; i < Q; ++i) for (int r = 0; r < 5; ++r) for (int k = 0; k < 3; ++k) { const float w = quick2_[((c * Q + i) * 5 + r) * 3 + k]; const float* x = a[i][from + 2 * r]; for (int f = std::max(0, 1 - k); f < std::min(kQuick, kQuick + 1 - k); ++f) y[f] += w * x[f + k - 1]; } for (int f = 0; f < kQuick; ++f) y[f] = std::max(0.0f, y[f]) + a[c][from + 8][f]; }
        for (int f = 0; f < kQuick; ++f) { float x[kSlices * Q]; for (int t = 0; t < kSlices; ++t) for (int c = 0; c < Q; ++c) x[t * Q + c] = b[c][t][f]; apply<V>(quick_sum_, x, g[f]); for (float& v : g[f]) v = std::max(0.0f, v); }
        for (int p = 0; p < kNotes; ++p) {
            float x[D], y[D]; std::memcpy(x, quick_floor_ + p * D, sizeof x);
            for (int h = 0; h < 8; ++h) if (quick_at_[p][h] >= 0) for (int e = 0; e < 16; ++e) { const float v = g[quick_at_[p][h]][e]; const float* w = quick_read_ + (h * 16 + e) * D; for (int d = 0; d < D; ++d) x[d] += v * w[d]; }
            for (float& v : x) v = std::max(0.0f, v);
            apply<V>(quick_out_, x, y); for (int d = 0; d < D; ++d) z[p][d] += y[d];
        }
    }
    // Explain it away: every note claims a share of the sound at its overtones and sees what the others left there.
    template <class V> void explain(const float (*bands)[kBands], float (*z)[D]) {
        float mine[kNotes][12], all[kBands] = {}, gone[kNotes][D];
        for (int p = 0; p < kNotes; ++p) { apply<V>(share_, z[p], mine[p]); for (int h = 0; h < 12; ++h) { const int f = overtone_[p][h]; mine[p][h] = f < 0 ? 0.0f : 1 / (1 + std::exp(-mine[p][h])); if (f >= 0) all[f] += mine[p][h]; } }
        for (int p = 0; p < kNotes; ++p) {
            float x[36] = {}; for (int h = 0; h < 12; ++h) { const int f = overtone_[p][h]; if (f < 0) continue; const float keep = std::exp(-std::max(0.0f, all[f] - mine[p][h])); for (int w = 0; w < 2; ++w) x[w * 12 + h] = std::log1p(std::expm1(bands[w][f]) * keep) / 5; x[24 + h] = mine[p][h]; }
            apply<V>(left_, x, gone[p]);
        }
        for (int p = 0; p < kNotes; ++p) for (int d = 0; d < D; ++d) z[p][d] += gone[p][d];
    }
    // The diary: what he himself answered 80 ms ago. Read the oldest of four pages, then write the newest.
    template <class V> void read(float (*z)[D]) {
        for (int p = 0; p < kNotes; ++p) { float x[D], y[D]; apply<V>(page_in_, pages_[page_][p], x); wide::bend<V>(x, D); apply<V>(page_out_, x, y); for (int d = 0; d < D; ++d) z[p][d] += y[d]; }
    }
    void write(int p, float answer, float loud) {
        const bool yes = answer > 0; const float last = -1 - gap_[p]; float begun = last - age_[p] + 1;
        if (yes && gap_[p] >= 15) { begun = 0; start_[p] = loud; } else if (yes && -begun < 5) start_[p] = std::max(start_[p], loud);
        age_[p] = std::min(150.0f, (yes ? 0 : last) - begun + 1); gap_[p] = std::min(100.0f, yes ? 0 : -last);
        const float known = gap_[p] < 100 ? 1.0f : 0.0f; float* x = pages_[page_][p];
        x[0] = yes; x[1] = 1 / (1 + std::exp(-answer)); x[2] = std::log1p(age_[p]) / std::log(151.0f) * known; x[3] = std::log1p(gap_[p]) / std::log(101.0f); x[4] = start_[p] * known; x[5] = (start_[p] - loud) * known;
    }
    template <class V> void think() {
        static_assert(sizeof(float) == 4, ""); float bands[2][kBands]; float z[kNotes][D];
        for (int w = 0; w < 2; ++w) ears_[w].hear(sound_.data() + sound_.size(), bands[w]);
        ears<V>(bands, z); if (fast_) quick<V>(z); explain<V>(bands, z); read<V>(z);
        for (int p = 0; p < kNotes; ++p) { const float* h = hint_ + (told_ ? want_[p] ? 2 * D : D : 0); for (int d = 0; d < D; ++d) z[p][d] += h[d]; }

        const int now = static_cast<int>(frame_ % kReach), known = static_cast<int>(std::min<int64_t>(frame_ + 1, kReach)); ++frame_;
        for (auto& l : layers_) {
            float order[kHeads][kReach];      // the learned liking for each age, laid out like the memory
            for (int a = 0; a < kHeads; ++a) for (int back = 0; back < known; ++back) order[a][(now - back + kReach) % kReach] = l.lag[a * kReach + back];
            for (int p = 0; p < kNotes; ++p) {      // each note looks back at its own last second
                float x[D], t[3 * D], y[D] = {}, u[D]; apply(l.time.norm, z[p], x); apply<V>(l.time.qkv, x, t);
                float *K = &l.keys[size_t(p) * D * kReach], *U = &l.values[size_t(p) * D * kReach];
                for (int d = 0; d < D; ++d) { K[d * kReach + now] = t[D + d]; U[now * D + d] = t[2 * D + d]; t[d] *= 0.35355339f; }
                for (int a = 0; a < kHeads; ++a) {
                    float s[kReach + 8]; std::memcpy(s, order[a], sizeof order[a]); const float *key = K + size_t(a) * W * kReach, *value = U + a * W;
                    wide::sum<V>(t + a * W, W, [=](int d) { return key + d * kReach; }, s, known); wide::weigh<V>(s, known); wide::sum<V>(s, known, [=](int j) { return value + j * D; }, y + a * W, W);
                }
                apply<V>(l.time.out, y, u); for (int d = 0; d < D; ++d) z[p][d] += u[d];
                apply<V>(l.first, z[p]);
            }
            look<V, kNotes>(l.across, l.bias, z[0]); for (auto& row : z) apply<V>(l.second, row);
        }
        float y[kNotes][5]; for (int p = 0; p < kNotes; ++p) { float x[D]; apply(end_, z[p], x); std::memcpy(z[p], x, sizeof x); apply<V>(out_, x, y[p]); write(p, y[p][4], bands[1][3 * p + 1] / 5); }
        for (int j = 0; j < kWaits; ++j) for (int p = 0; p < kNotes; ++p) every_[j][p] = y[p][j] + level_[j * kNotes + p];
        std::memcpy(sure, every_[wait], sizeof sure);
        page_ = (page_ + 1) % 4;
    }
    // Keeps a note until it is clearly gone or something new is played; otherwise long notes vanish early.
    void hold(bool loud) {
        bool fresh = false;
        for (int i = 0; i < kNotes; ++i) fresh |= sure[i] >= 0 && !on[i];
        since_ = fresh ? 0 : since_ + 1;
        for (int i = 0; i < kNotes; ++i) {
            const bool yes = sure[i] >= 0; low_[i] = yes ? 0 : low_[i] + 1;
            on[i] = loud && (yes || (on[i] && sure[i] >= -2 && !(since_ <= 15 && low_[i] >= 3)));
        }
    }

    static constexpr int kGap[7] = {1, 2, 4, 8, 16, 32, 64};
    const float *mean_, *std_, *first_, *first_b_, *gather_, *gather_b_, *each_, *interval_, *interval_b_, *note_, *hint_, *level_;
    const float *quick1_ = nullptr, *quick1_b_ = nullptr, *quick2_ = nullptr, *quick2_b_ = nullptr, *quick_read_ = nullptr, *quick_floor_ = nullptr;
    Line back_, join_, share_, left_, page_in_, page_out_, out_, quick_sum_, quick_out_; Norm ear_norm_, end_;
    bool fast_ = false, told_ = false, want_[kNotes] = {}; int tap_[18], overtone_[kNotes][12], quick_at_[kNotes][8], page_ = 0;
    float heard_[3][2][kRow] = {}, slices_[3 * kSlices][kQuick] = {}, pages_[4][kNotes][6], age_[kNotes] = {}, gap_[kNotes], start_[kNotes] = {};
    std::vector<float> sound_; bool eight_ = wide::eight();
    float every_[kWaits][kNotes] = {}; int64_t frame_ = 0;
    int since_ = 99, low_[kNotes] = {};
};
