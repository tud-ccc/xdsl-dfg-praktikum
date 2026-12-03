// Boost.Fiber implementation of the C ABI

#include "kpn_runtime.h"

#include <algorithm>
#include <atomic>
#include <boost/fiber/all.hpp>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#    include <sched.h>
#endif

namespace fb = boost::fibers;

// Channel
struct kpn_chan {
    fb::buffered_channel<void*> q;
    std::atomic<std::int64_t> pushed{0};
    std::atomic<std::int64_t> pulled{0};

    explicit kpn_chan(std::size_t capacity) : q(capacity) {}
};

namespace {

// Boost.Fiber's buffered_channel requires a power-of-two capacity >= 2.
std::size_t round_up_pow2(std::int64_t depth)
{
    std::uint64_t v = depth < 2 ? 2u : static_cast<std::uint64_t>(depth);
    --v;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    v |= v >> 32;
    return static_cast<std::size_t>(v + 1);
}

struct task {
    void (*body)(void*);
    void* ctx;
    const char* name;
};
// Pending tasks registered by kpn_spawn or kpn_spawn_named and drained by kpn_run.
std::vector<task> g_tasks;

// Keeps worker threads alive while fibers are still running
fb::mutex g_mtx;
fb::condition_variable_any g_cnd;
bool g_done = false;

bool g_trace = false;

// Times are in nanoseconds since kpn_run started.
struct firing {
    std::int64_t begin, end;
};

// Only its own fiber writes a node, and kpn_run reads it after the joins.
struct node {
    std::string name;
    std::int64_t start = 0, finish = 0;
    std::int64_t busy = 0, wait_in = 0, wait_out = 0;
    std::int64_t firings = 0;
    bool in_firing = false;
    std::int64_t begin = 0;
    std::vector<firing> log;
};

struct fiber_state {
    int pid;
    node* n;
};

std::vector<std::unique_ptr<node>> g_nodes;
std::chrono::steady_clock::time_point g_epoch;
const char* g_profile = nullptr;

std::int64_t now()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now() - g_epoch)
        .count();
}

// Keep state with the fiber as work stealing moves it between threads.
fb::fiber_specific_ptr<fiber_state> &state_slot()
{
    static fb::fiber_specific_ptr<fiber_state> slot;
    return slot;
}

node* current_node()
{
    fiber_state* fs = state_slot().get();
    return fs != nullptr ? fs->n : nullptr;
}

int current_cpu()
{
#if defined(__linux__)
    return sched_getcpu();
#else
    return -1;
#endif
}

void trace(const char* what, const void* chan)
{
    if (!g_trace) return;
    const fiber_state* fs = state_slot().get();
    std::fprintf(
        stderr,
        "[kpn] p%-2d %-5s chan=%p thread=%zu cpu=%d\n",
        fs != nullptr ? fs->pid : -1,
        what,
        chan,
        std::hash<std::thread::id>{}(std::this_thread::get_id()) % 1000,
        current_cpu());
}

std::size_t stack_size_from_env()
{
    const char* s = std::getenv("KPN_STACK_SIZE");
    if (s == nullptr) return 0;
    char* end = nullptr;
    long long v = std::strtoll(s, &end, 10);
    return (end != s && v > 0) ? static_cast<std::size_t>(v) : 0;
}

bool flag_from_env(const char* name)
{
    const char* s = std::getenv(name);
    return s != nullptr && s[0] != '\0' && s[0] != '0';
}

double ms(std::int64_t ns) { return static_cast<double>(ns) / 1e6; }
double us(std::int64_t ns) { return static_cast<double>(ns) / 1e3; }

void print_summary(std::int64_t wall)
{
    std::fprintf(
        stderr,
        "[kpn] %-24s %8s %10s %10s %10s %10s %10s\n",
        "node",
        "firings",
        "start(ms)",
        "end(ms)",
        "busy(ms)",
        "in(ms)",
        "out(ms)");
    for (const auto &n : g_nodes) {
        std::fprintf(
            stderr,
            "[kpn] %-24s %8lld %10.3f %10.3f %10.3f %10.3f %10.3f\n",
            n->name.c_str(),
            static_cast<long long>(n->firings),
            ms(n->start),
            ms(n->finish),
            ms(n->busy - n->wait_out),
            ms(n->wait_in),
            ms(n->wait_out));
    }
    std::fprintf(stderr, "[kpn] wall %.3f ms\n", ms(wall));
}

std::string json_string(const std::string &s)
{
    std::string out = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') out += '\\';
        out += c;
    }
    return out + "\"";
}

// Write a Chrome trace with one track per node and one slice per firing.
// Open it in ui.perfetto.dev or chrome://tracing.
void write_trace(const char* path)
{
    std::FILE* f = std::fopen(path, "w");
    if (f == nullptr) {
        std::fprintf(stderr, "[kpn] cannot write profile to %s\n", path);
        return;
    }
    std::fprintf(f, "{\"traceEvents\":[\n");
    std::fprintf(
        f,
        "{\"ph\":\"M\",\"pid\":1,\"name\":\"process_name\","
        "\"args\":{\"name\":\"kpn\"}}");
    for (std::size_t tid = 0; tid < g_nodes.size(); ++tid) {
        const node &n = *g_nodes[tid];
        const std::string name = json_string(n.name);
        std::fprintf(
            f,
            ",\n{\"ph\":\"M\",\"pid\":1,\"tid\":%zu,\"name\":\"thread_name\","
            "\"args\":{\"name\":%s}}",
            tid,
            name.c_str());
        for (std::size_t k = 0; k < n.log.size(); ++k) {
            const firing &e = n.log[k];
            std::fprintf(
                f,
                ",\n{\"ph\":\"X\",\"pid\":1,\"tid\":%zu,\"name\":%s,"
                "\"ts\":%.3f,\"dur\":%.3f,\"args\":{\"firing\":%zu}}",
                tid,
                name.c_str(),
                us(e.begin),
                us(e.end - e.begin),
                k);
        }
    }
    std::fprintf(f, "\n]}\n");
    std::fclose(f);
}

} // namespace

// C ABI
extern "C" {

kpn_chan* kpn_chan_create(std::int64_t depth)
{
    return new kpn_chan(round_up_pow2(depth));
}

std::int32_t kpn_pull(kpn_chan* ch, void** dst)
{
    node* n = current_node();
    const std::int64_t waited = n != nullptr ? now() : 0;
    void* token = nullptr;
    const fb::channel_op_status status = ch->q.pop(token);
    if (n != nullptr) n->wait_in += now() - waited;
    if (status != fb::channel_op_status::success) return KPN_CLOSED;
    ch->pulled.fetch_add(1, std::memory_order_relaxed);
    trace("pull", ch);
    *dst = token;
    return KPN_OK;
}

void kpn_push(kpn_chan* ch, void* token)
{
    node* n = current_node();
    const std::int64_t waited = n != nullptr ? now() : 0;
    const fb::channel_op_status status = ch->q.push(token);
    if (n != nullptr) n->wait_out += now() - waited;
    if (status == fb::channel_op_status::success) {
        ch->pushed.fetch_add(1, std::memory_order_relaxed);
        trace("push", ch);
    }
}

void kpn_fire_begin(void)
{
    // TODO (Part 2, Task 3.5): Use `current_node()` to get the calling process's node.
    // Return if it is `nullptr`. Store `now()` in `begin` and set `in_firing`.
}

void kpn_fire_end(void)
{
    // TODO (Part 2, Task 3.5): Return if there is no current node or `in_firing` is false.
    // Add the elapsed time since `begin` to `busy`, increment `firings`, and
    // clear `in_firing`. If `g_profile` is set, append the start and end times
    // to `log`.
    // Rebuild the runtime with `pip install -e .` afterwards.
}

void kpn_close(kpn_chan* ch) { ch->q.close(); }

void kpn_chan_stats(kpn_chan* ch, std::int64_t* pushed, std::int64_t* pulled)
{
    if (pushed != nullptr) *pushed = ch->pushed.load(std::memory_order_relaxed);
    if (pulled != nullptr) *pulled = ch->pulled.load(std::memory_order_relaxed);
}

void* kpn_token_alloc(std::int64_t size)
{
    return std::malloc(static_cast<std::size_t>(size));
}

void kpn_token_free(void* token) { std::free(token); }

std::int32_t kpn_probe_marker() { return 4242; }

void kpn_spawn(void (*body)(void*), void* ctx)
{
    g_tasks.push_back(task{body, ctx, nullptr});
}

void kpn_spawn_named(void (*body)(void*), void* ctx, const char* name)
{
    g_tasks.push_back(task{body, ctx, name});
}

void kpn_run(std::int32_t num_threads)
{
    std::vector<task> tasks;
    tasks.swap(g_tasks);
    if (tasks.empty()) return;

    if (num_threads < 1) {
        unsigned cores = std::thread::hardware_concurrency();
        if (cores == 0) cores = 1;
        num_threads = static_cast<std::int32_t>(
            std::min<std::size_t>(tasks.size(), cores));
    }
    const std::uint32_t n = static_cast<std::uint32_t>(num_threads);

    g_done = false;
    g_trace = flag_from_env("KPN_TRACE");
    g_profile = std::getenv("KPN_PROFILE");
    if (g_profile != nullptr && g_profile[0] == '\0') g_profile = nullptr;
    g_epoch = std::chrono::steady_clock::now();

    g_nodes.clear();
    std::vector<node*> nodes(tasks.size(), nullptr);
    for (std::size_t idx = 0; idx < tasks.size(); ++idx) {
        if (tasks[idx].name == nullptr) continue;
        g_nodes.push_back(std::make_unique<node>());
        g_nodes.back()->name = tasks[idx].name;
        nodes[idx] = g_nodes.back().get();
    }

    // Each worker installs the algorithm, then parks its main fiber
    std::vector<std::thread> workers;
    workers.reserve(n - 1);
    for (std::uint32_t i = 1; i < n; ++i) {
        workers.emplace_back([n]() {
            fb::use_scheduling_algorithm<fb::algo::work_stealing>(n);
            std::unique_lock<fb::mutex> lk(g_mtx);
            g_cnd.wait(lk, []() { return g_done; });
        });
    }

    fb::use_scheduling_algorithm<fb::algo::work_stealing>(n);

    const std::size_t stack_bytes = stack_size_from_env();

    std::vector<fb::fiber> fibers;
    fibers.reserve(tasks.size());
    for (std::size_t idx = 0; idx < tasks.size(); ++idx) {
        const task t = tasks[idx];
        const int pid = static_cast<int>(idx);
        node* n = nodes[idx];
        auto fn = [t, pid, n]() {
            state_slot().reset(new fiber_state{pid, n});
            if (n != nullptr) n->start = now();
            t.body(t.ctx);
            if (n != nullptr) n->finish = now();
        };
        if (stack_bytes != 0) {
            fibers.emplace_back(
                std::allocator_arg,
                fb::fixedsize_stack(stack_bytes),
                fn);
        } else {
            fibers.emplace_back(fn);
        }
    }

    // join() also suspends the calling fiber, so this thread keeps scheduling.
    for (fb::fiber &f : fibers) f.join();

    {
        std::unique_lock<fb::mutex> lk(g_mtx);
        g_done = true;
    }
    g_cnd.notify_all();

    for (std::thread &t : workers) t.join();

    if (!g_nodes.empty()) {
        print_summary(now());
        if (g_profile != nullptr) write_trace(g_profile);
    }
}

} // extern "C"
