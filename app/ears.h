// Little guy on a thread of his own: sound goes in, the ringing notes come out.
#pragma once
#include <windows.h>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#include "../engine/littleguy.h"

inline std::unique_ptr<LittleGuy> wake() {
    const HRSRC r = FindResourceW(nullptr, MAKEINTRESOURCEW(1), RT_RCDATA);
    return std::make_unique<LittleGuy>(LockResource(LoadResource(nullptr, r)), SizeofResource(nullptr, r));
}

class Ears {
public:
    Ears() { thread_ = std::thread([this] { run(); }); }
    ~Ears() { { std::lock_guard<std::mutex> l(mutex_); stop_ = true; } ready_.notify_one(); thread_.join(); }
    void hear(const float* x, size_t n) { { std::lock_guard<std::mutex> l(mutex_); sound_.insert(sound_.end(), x, x + n); } ready_.notify_one(); }
    void forget() { { std::lock_guard<std::mutex> l(mutex_); sound_.clear(); fresh_ = true; } ready_.notify_one(); } // another input: nothing from the old one may stay
    std::vector<int> notes() { std::lock_guard<std::mutex> l(out_); return notes_; }
    float level() const { return level_; }

private:
    void run() {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
        auto guy = wake(); std::vector<float> mine;
        while (true) {
            {
                std::unique_lock<std::mutex> l(mutex_); ready_.wait(l, [&] { return stop_ || fresh_ || sound_.size() + mine.size() >= LittleGuy::kHop; });
                if (stop_) return;
                if (fresh_) { fresh_ = false; mine.clear(); guy = wake(); level_ = -90.0f; std::lock_guard<std::mutex> o(out_); notes_.clear(); }
                mine.insert(mine.end(), sound_.begin(), sound_.end()); sound_.clear();
            }
            size_t at = mine.size() > LittleGuy::kRate / 2 ? mine.size() - LittleGuy::kHop * 5 : 0; // hopelessly late: skip to now
            for (; mine.size() - at >= LittleGuy::kHop; at += LittleGuy::kHop) {
                const float db = guy->hop(mine.data() + at); level_ = std::max(db, level_ - 1.5f);
                std::vector<int> n; for (int i = 0; i < LittleGuy::kNotes; ++i) if (guy->on[i]) n.push_back(LittleGuy::kLowest + i);
                std::lock_guard<std::mutex> l(out_); notes_ = n;
            }
            mine.erase(mine.begin(), mine.begin() + at);
        }
    }
    std::thread thread_; std::mutex mutex_, out_; std::condition_variable ready_; std::vector<float> sound_; std::vector<int> notes_; std::atomic<float> level_{-90.0f}; bool stop_ = false, fresh_ = false;
};

