#include "parallel.hpp"
#include <algorithm>
#include <charconv>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <future>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

namespace slie::cpu {
std::size_t thread_count() {
    static const unsigned count = [] {
        if (auto* env = std::getenv("SLIE_THREADS")) {
            std::string_view s(env);
            unsigned value{};
            auto end = s.data()+s.size();
            auto [p,ec] = std::from_chars(s.data(),end,value);
            if (p!=end || ec!=std::errc{} || !value || value>128)
                throw std::invalid_argument("SLIE_THREADS must be between 1 and 128");
            return value;
        }
        return std::clamp(std::thread::hardware_concurrency(),1u,6u);
    }();
    return count;
}

namespace {
class Pool {
    std::mutex mutex_;
    std::condition_variable ready_;
    bool stopping_ = false;
    std::deque<std::packaged_task<void()>> queue_;
    std::vector<std::thread> workers_;

    void run() {
        for (;;) {
            std::unique_lock lock(mutex_);
            ready_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
            if (queue_.empty()) return;
            auto work = std::move(queue_.front());
            queue_.pop_front();
            lock.unlock();
            work();
        }
    }

    void shutdown() noexcept {
        {
            std::lock_guard lock(mutex_);
            stopping_ = true;
        }
        ready_.notify_all();
        for (auto& worker : workers_) worker.join();
    }

public:
    Pool() {
        const auto count = thread_count() - 1;
        workers_.reserve(count);
        try {
            for (std::size_t i = 0; i < count; ++i)
                workers_.emplace_back(&Pool::run, this);
        } catch (...) {
            // A partially constructed pool has no destructor to join its threads.
            shutdown();
            throw;
        }
    }
    ~Pool() { shutdown(); }

    std::future<void> submit(std::packaged_task<void()> work) {
        auto done=work.get_future();
        {
            std::lock_guard lock(mutex_);
            queue_.push_back(std::move(work));
        }
        ready_.notify_one();
        return done;
    }
};
}

void parallel_rows(std::size_t rows, const std::function<void(std::size_t,std::size_t)>& task) {
    auto count=std::min(thread_count(),rows);
    if (count<=1) { task(0,rows); return; }
    static Pool pool;
    std::vector<std::future<void>> pending;
    pending.reserve(count-1);
    std::exception_ptr error;
    try {
        for (std::size_t i=1; i<count; ++i) {
            pending.push_back(pool.submit(std::packaged_task<void()>([&,i]{
                task(rows*i/count,rows*(i+1)/count);
            })));
        }
        task(0,rows/count);
    } catch (...) { error=std::current_exception(); }
    // Captured spans remain valid until every worker has finished, even on error.
    for (auto& work : pending) {
        try { work.get(); }
        catch (...) { if (!error) error=std::current_exception(); }
    }
    if (error) std::rethrow_exception(error);
}
}
