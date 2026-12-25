#include "parallel.hpp"
#include <algorithm>
#include <charconv>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <future>
#include <string_view>
#include <thread>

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
    std::condition_variable_any ready_;
    std::deque<std::packaged_task<void()>> queue_;
    std::vector<std::jthread> workers_;
public:
    Pool() {
        for (std::size_t i=1; i<thread_count(); ++i) {
            workers_.emplace_back([this](std::stop_token stop) {
                for (;;) {
                    std::unique_lock lock(mutex_);
                    if (!ready_.wait(lock,stop,[&]{return !queue_.empty();})) return;
                    auto work=std::move(queue_.front());
                    queue_.pop_front();
                    lock.unlock();
                    work();
                }
            });
        }
    }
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
