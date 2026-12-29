// daemon.cpp - duet-daemon: one OpenAI-compatible endpoint for several models on the two GPUs.
//
// The daemon owns the API port and a request queue; each model runs in a worker process (duet-server) on an internal
// port, started on demand. Only one LLM worker fits the GPUs, so switching models stops the running worker (which saves
// its prompt cache - checkpoints and parked conversations - to <cache_dir>/<model>/) and starts the other (which
// picks up its own directory), so returning to a model keeps its cached prefixes.
//
// Scheduling: requests are served one at a time, always the loaded model's queue first (oldest first). Requests for
// other models wait until that queue is empty and the loaded model has been idle `switch_idle` seconds (an agent's
// pause between tool calls does not trigger a swap); then the oldest waiting request picks the next model.
// Forced switches: type `load MODEL` (or `unload`, `status`, `help`) in the daemon's terminal, or POST
// /v1/daemon/load {"model": ...}; the switch happens after the running request, ahead of the queue.
//
//   duet-daemon --config models.json [--host H] [--port P] [--default MODEL]
//
// models.json:
//   { "host": "0.0.0.0", "port": 8080, "server": "build/duet-server", "cache_dir": "cache", "worker_port": 18080,
//     "default": "qwen3.8-27b", "switch_idle": 20, "load_timeout": 900,
//     "models": [ { "name": "qwen3.8-27b", "aliases": ["qwen"], "cwd": ".", "args": ["--model", "x.gguf", "--ctx", "49152"] } ] }
//
// Endpoints: the worker endpoints (/v1/chat/completions, /v1/completions, /v1/responses) routed by the body's "model";
// GET /v1/models (every configured model), GET /health, GET /v1/daemon/status, POST /v1/daemon/load {"model": ...}.
//
// Media: models of kind image / video / stt / tts ("kind", "exec" = the worker program, "args" with {port} and {cache},
// optional "env", "health", "resident") serve /v1/images/*, /v1/videos (OpenAI's async video API over sd-server jobs),
// /v1/audio/transcriptions and /v1/audio/speech; kind embedding (llama-server --embeddings) serves /v1/embeddings. GPU
// media models take turns with the LLMs; resident ones (CPU speech, embeddings) run beside them on their own ports. The daemon converts audio: Ogg Opus uploads -> WAV, WAV speech -> MP3 / Opus.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <ctime>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "audio.h"

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_ONLY_GIF
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#include "third_party/stb_image.h"
#include "http.h"
#include "jsonv.h"

using namespace duet;

namespace {

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
void logf(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
void logf(const char* fmt, ...) {
    va_list ap; va_start(ap, fmt);
    std::fprintf(stderr, "[duet-daemon] ");
    std::vfprintf(stderr, fmt, ap);
    std::fputc('\n', stderr);
    va_end(ap);
}

// kinds: llm (duet-server), image / video (sd-server), stt / embedding (llama-server), tts (tts-server). A resident model runs all
// the time on its own port (CPU workers next to the GPU one); the others take turns on the GPUs (worker_port).
struct Model {
    std::string name, cwd, kind = "llm", exec, health = "/health";
    std::vector<std::string> aliases, args;
    std::vector<std::string> co_resident;                    // other GPU models that can stay loaded alongside this one
    std::vector<std::string> formats = {"wav", "pcm"};       // tts: response formats the worker writes itself
    std::vector<std::pair<std::string, std::string>> env;
    bool resident = false;
    bool edits = false;                                      // image: takes reference images (/v1/images/edits)
    std::string prompt, instruction;                         // embedding: input template ({instruction}, {input})
    int min_dims = 1;                                        // embedding: smallest "dimensions" it is trained for
    int ctx = 0, port = 0;
    JV defaults;                                             // video: request defaults (size, fps, steps, cfg, ...)
};

// a chat model's variant: another name for the same worker (no reload) whose requests get default fields, e.g.
// { "name": "qwen4-35b-a3b-abliterated", "variant_of": "qwen4-35b-a3b", "request": { "steer": 1.0 } }
struct Variant {
    std::string name, base;
    std::vector<std::string> aliases;
    JV request;                                              // fields set on each request that does not set them
};

struct Config {
    std::string host = "0.0.0.0", server = "build/duet-server", cache_dir = "cache", def;
    std::vector<Variant> variants;
    int port = 8080, worker_port = 18080;
    double switch_idle = 20, load_timeout = 900;
    std::vector<Model> models;
    std::map<std::string, std::string> defaults;            // kind -> model used when a request names none of its kind
};

// ---------------------------------------------------------------- worker process
struct Worker {
    int model = -1;
    pid_t pid = 0;
    int port = 0;          // the port it listens on (GPU workers rotate through kGpuPorts ports from worker_port)
    bool alive() {
        if (pid <= 0) return false;
        int st = 0;
        if (::waitpid(pid, &st, WNOHANG) == pid) { pid = 0; return false; }
        return true;
    }
};

constexpr int kGpuPorts = 16;   // a new GPU worker takes a port the last one did not use: closed connections keep a
                                 // port in TIME_WAIT for a minute, and not every worker binds with SO_REUSEADDR
bool port_bindable(int port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return false;
    sockaddr_in a{};
    a.sin_family = AF_INET; a.sin_port = htons((uint16_t) port);
    inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    const bool ok = ::bind(fd, (sockaddr*) &a, sizeof a) == 0;
    ::close(fd);
    return ok;
}
int connect_local(int port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    sockaddr_in a{};
    a.sin_family = AF_INET; a.sin_port = htons((uint16_t) port);
    inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    if (::connect(fd, (sockaddr*) &a, sizeof a) != 0) { ::close(fd); return -1; }
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    return fd;
}
bool worker_healthy(int port, const std::string& path = "/health") {
    const int fd = connect_local(port);
    if (fd < 0) return false;
    send_all(fd, "GET " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    timeval tv{2, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    std::string r; char b[1024];
    for (;;) { const ssize_t n = ::recv(fd, b, sizeof b, 0); if (n <= 0) break; r.append(b, (size_t) n); }
    ::close(fd);
    return r.size() > 12 && r.compare(0, 7, "HTTP/1.") == 0 && r.compare(8, 4, " 200") == 0;
}

bool worker_get_json(int port, const std::string& path, JV& out) {
    const int fd = connect_local(port);
    if (fd < 0) return false;
    timeval tv{0, 500000};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
    if (!send_all(fd, "GET " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")) { ::close(fd); return false; }
    std::string r; char b[4096];
    for (;;) { const ssize_t n = ::recv(fd, b, sizeof b, 0); if (n <= 0) break; r.append(b, (size_t) n); }
    ::close(fd);
    if (r.size() <= 12 || r.compare(0, 7, "HTTP/1.") != 0 || r.compare(8, 4, " 200") != 0) return false;
    const size_t sep = r.find("\r\n\r\n");
    if (sep == std::string::npos) return false;
    try { out = JV::parse(r.substr(sep + 4)); return true; } catch (...) { return false; }
}

// start a model's worker process on `port` (llm without custom exec: duet-server with its cache directory)
pid_t spawn_worker(const Config& cfg, const Model& M, int port, const std::string& cache_dir, std::string& err) {
    std::vector<std::string> argv;
    if (M.kind == "llm" && M.exec.empty()) {
        argv = {cfg.server};
        argv.insert(argv.end(), M.args.begin(), M.args.end());
        for (const char* x : {"--host", "127.0.0.1"}) argv.push_back(x);
        argv.push_back("--port"); argv.push_back(std::to_string(port));
        argv.push_back("--name"); argv.push_back(M.name);
        argv.push_back("--cache-dir"); argv.push_back(cache_dir);
    } else {
        ::mkdir(cfg.cache_dir.c_str(), 0755);
        ::mkdir(cache_dir.c_str(), 0755);
        argv = {M.exec};
        for (std::string a : M.args) {
            for (size_t q; (q = a.find("{port}")) != std::string::npos;) a.replace(q, 6, std::to_string(port));
            for (size_t q; (q = a.find("{cache}")) != std::string::npos;) a.replace(q, 7, cache_dir);
            argv.push_back(a);
        }
    }
    const pid_t pid = ::fork();
    if (pid < 0) { err = "fork failed"; return -1; }
    if (pid == 0) {
        ::prctl(PR_SET_PDEATHSIG, SIGTERM);   // the daemon dying stops (and saves) the worker
        sigset_t ss; sigemptyset(&ss); pthread_sigmask(SIG_SETMASK, &ss, nullptr);
        ::close_range(3, ~0u, 0);   // the daemon's sockets: a worker outliving the daemon must not hold its port
        if (!M.cwd.empty() && ::chdir(M.cwd.c_str()) != 0) _exit(127);
        for (const auto& kv : M.env) ::setenv(kv.first.c_str(), kv.second.c_str(), 1);
        std::vector<char*> av;
        for (auto& a : argv) av.push_back(const_cast<char*>(a.c_str()));
        av.push_back(nullptr);
        ::execv(av[0], av.data());
        std::perror("execv");
        _exit(127);
    }
    return pid;
}

// ---------------------------------------------------------------- scheduler
struct Job {
    int model;
    int port = 0;
    int cfd = -1;            // client socket for disconnect detection while queued (-1 for background jobs)
    double t;
    bool granted = false, failed = false, aborted = false, done = false;
    std::string error;
};

class Daemon {
public:
    Config cfg;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::shared_ptr<Job>> queue;
    std::shared_ptr<Job> active;
    std::vector<Worker> workers;   // currently loaded GPU workers (usually 1, or >1 when co_resident)
    int loading = -1;
    std::atomic<bool> stopping{false};

    bool can_coexist(int a, int b) const {
        if (a == b) return true;
        if (a < 0 || b < 0) return false;
        const auto& ca = cfg.models[a].co_resident;
        if (std::find(ca.begin(), ca.end(), cfg.models[b].name) != ca.end()) return true;
        const auto& cb = cfg.models[b].co_resident;
        return std::find(cb.begin(), cb.end(), cfg.models[a].name) != cb.end();
    }
    void prune_dead() {   // mu held
        workers.erase(std::remove_if(workers.begin(), workers.end(), [](Worker& wk) { return !wk.alive(); }), workers.end());
    }
    Worker* find_worker(int m) {   // mu held (caller pruned or checks alive)
        for (Worker& wk : workers) if (wk.model == m && wk.alive()) return &wk;
        return nullptr;
    }
    bool can_coexist_with_all(int m) const {   // mu held (after prune_dead)
        for (const Worker& wk : workers) if (!can_coexist(wk.model, m)) return false;
        return true;
    }

    int resolve(const std::string& name) const {   // a variant's name: its base model
        for (size_t i = 0; i < cfg.models.size(); ++i) {
            if (cfg.models[i].name == name) return (int) i;
            for (const auto& a : cfg.models[i].aliases) if (a == name) return (int) i;
        }
        if (const Variant* v = variant(name)) return resolve(v->base);
        return -1;
    }
    const Variant* variant(const std::string& name) const {
        for (const Variant& v : cfg.variants) {
            if (v.name == name) return &v;
            for (const auto& a : v.aliases) if (a == name) return &v;
        }
        return nullptr;
    }
    int default_model() const {   // for chat requests naming no known model: a loaded LLM (most recent), else default
        for (auto it = workers.rbegin(); it != workers.rend(); ++it)
            if (it->model >= 0 && cfg.models[it->model].kind == "llm") return it->model;
        const int d = resolve(cfg.def);
        if (d >= 0 && cfg.models[d].kind == "llm") return d;
        for (size_t i = 0; i < cfg.models.size(); ++i) if (cfg.models[i].kind == "llm") return (int) i;
        return 0;
    }
    // the model of `kind` a request means: the one it names, else the configured default of the kind, else the first
    int resolve_kind(const std::string& name, const std::string& kind) const {
        const int m = name.empty() ? -1 : resolve(name);
        if (m >= 0 && cfg.models[m].kind == kind) return m;
        auto it = cfg.defaults.find(kind);
        if (it != cfg.defaults.end()) { const int d = resolve(it->second); if (d >= 0 && cfg.models[d].kind == kind) return d; }
        for (size_t i = 0; i < cfg.models.size(); ++i) if (cfg.models[i].kind == kind) return (int) i;
        return -1;
    }

    // ------------------------------------------------ resident workers (CPU models running next to the GPU worker)
    struct Resident { int model; pid_t pid = 0; bool ready = false; double next_try = 0; };
    std::mutex res_mu;
    std::vector<Resident> res;
    void residents_start() {
        for (size_t i = 0; i < cfg.models.size(); ++i) if (cfg.models[i].resident) res.push_back(Resident{(int) i});
        if (!res.empty()) std::thread([this] { residents_loop(); }).detach();
    }
    void residents_loop() {   // start, check, restart
        for (;;) {
            {
                std::lock_guard<std::mutex> lk(res_mu);
                if (stopping) return;
                for (Resident& r : res) {
                    const Model& M = cfg.models[r.model];
                    if (r.pid > 0) {
                        int st = 0;
                        if (::waitpid(r.pid, &st, WNOHANG) == r.pid) { logf("%s (resident) exited; restarting", M.name.c_str()); r.pid = 0; r.ready = false; r.next_try = now_s() + 5; }
                        else if (!r.ready && worker_healthy(M.port, M.health)) { r.ready = true; logf("%s ready on port %d (resident)", M.name.c_str(), M.port); }
                    }
                    if (r.pid <= 0 && now_s() >= r.next_try) {
                        std::string err;
                        logf("starting %s (resident, port %d)", M.name.c_str(), M.port);
                        r.pid = spawn_worker(cfg, M, M.port, cache_path(r.model), err);
                        if (r.pid < 0) { logf("%s: %s", M.name.c_str(), err.c_str()); r.pid = 0; r.next_try = now_s() + 30; }
                    }
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
    }
    bool resident_ready(int m) {
        std::lock_guard<std::mutex> lk(res_mu);
        for (const Resident& r : res) if (r.model == m) return r.ready;
        return false;
    }
    void residents_stop() {
        std::lock_guard<std::mutex> lk(res_mu);
        for (Resident& r : res) if (r.pid > 0) ::kill(r.pid, SIGTERM);
        for (Resident& r : res) if (r.pid > 0) { int st = 0; ::waitpid(r.pid, &st, 0); r.pid = 0; }
    }
    std::string cache_path(int m) const { return cfg.cache_dir + "/" + cfg.models[m].name; }

    // ------------------------------------------------ worker lifecycle (dispatcher thread, mu not held)
    void stop_workers(std::vector<Worker>& list) {
        std::vector<Worker> live;
        for (Worker& wk : list) {
            if (!wk.alive()) continue;
            const Model& M = cfg.models[wk.model];
            logf("stopping %s%s", M.name.c_str(), (M.kind == "llm" && M.exec.empty()) ? " (saving its prompt cache)" : "");
            ::kill(wk.pid, SIGTERM);
            live.push_back(wk);
        }
        list.clear();
        if (live.empty()) return;
        const double t0 = now_s();
        while (!live.empty() && now_s() - t0 < 300) {
            for (auto it = live.begin(); it != live.end();) {
                int st = 0;
                if (::waitpid(it->pid, &st, WNOHANG) == it->pid) {
                    logf("stopped %s in %.1f s", cfg.models[it->model].name.c_str(), now_s() - t0);
                    it = live.erase(it);
                } else ++it;
            }
            if (!live.empty()) std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        for (Worker& wk : live) {
            logf("worker %s did not exit; killing it", cfg.models[wk.model].name.c_str());
            ::kill(wk.pid, SIGKILL);
            int st = 0;
            ::waitpid(wk.pid, &st, 0);
        }
    }
    bool start_worker(int m, const std::vector<int>& own_ports, Worker& out, std::string& err) {
        const Model& M = cfg.models[m];
        auto is_own = [&](int p) { return std::find(own_ports.begin(), own_ports.end(), p) != own_ports.end(); };
        // a worker left by an earlier daemon (killed: the worker saves its cache, then exits) still holds the GPUs
        const double tw = now_s();
        bool said = false;
        for (;;) {
            int busy = -1;
            for (int k = 0; k < kGpuPorts && busy < 0; ++k) {
                const int p = cfg.worker_port + k;
                if (is_own(p)) continue;
                const int fd = connect_local(p);
                if (fd >= 0) { ::close(fd); busy = p; }
            }
            if (busy < 0) break;
            if (!said) { logf("waiting for the previous worker on port %d to exit (saving its cache)", busy); said = true; }
            if (now_s() - tw > cfg.load_timeout) { err = "port " + std::to_string(busy) + " is still in use"; return false; }
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
        if (said) std::this_thread::sleep_for(std::chrono::seconds(1));   // its GPU memory is released as it exits
        logf("starting %s%s", M.name.c_str(), own_ports.empty() ? "" : " (co-resident)");
        const double t0 = now_s();
        int port = -1;
        for (int k = 1; k <= kGpuPorts && port < 0; ++k) {
            const int cand = cfg.worker_port + (last_port_k + k) % kGpuPorts;
            if (!is_own(cand) && port_bindable(cand)) { port = cand; last_port_k = cand - cfg.worker_port; }
        }
        if (port < 0) { err = "no free worker port"; return false; }
        const pid_t pid = spawn_worker(cfg, M, port, cache_path(m), err);
        if (pid < 0) return false;
        Worker wk{m, pid, port};
        while (now_s() - t0 < cfg.load_timeout) {
            if (!wk.alive()) { err = M.name + ": worker exited during load"; return false; }
            if (worker_healthy(port, M.health)) {
                logf("%s ready (%.1f s, port %d)", M.name.c_str(), now_s() - t0, port);
                out = wk;
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
        err = M.name + ": load timed out";
        std::vector<Worker> tmp = {wk};
        stop_workers(tmp);
        return false;
    }

    // ------------------------------------------------ dispatcher
    int last_port_k = kGpuPorts - 1;   // rotation of the GPU worker ports
    int force = -1;              // forced switch: model index, FORCE_UNLOAD, or -1
    static constexpr int FORCE_UNLOAD = -2;
    double last_active = 0;      // end of the loaded model's last request (or its load)
    // ensure model m is loaded (or unload all if m < 0); incompatible workers are stopped, co-resident ones stay up.
    // mu held on entry and exit; released while workers stop / start.
    bool switch_to(std::unique_lock<std::mutex>& lk, int m, std::string& err) {
        prune_dead();
        if (m >= 0 && find_worker(m)) return true;
        std::vector<Worker> to_stop;
        std::vector<int> kept_ports;
        if (m < 0) {
            to_stop = std::move(workers);
            workers.clear();
        } else {
            std::vector<Worker> kept;
            for (Worker& wk : workers) {
                if (can_coexist(wk.model, m)) { kept.push_back(wk); kept_ports.push_back(wk.port); }
                else to_stop.push_back(wk);
            }
            workers = std::move(kept);
        }
        loading = m;
        lk.unlock();
        stop_workers(to_stop);
        Worker started;
        const bool ok = m < 0 || start_worker(m, kept_ports, started, err);
        lk.lock();
        if (ok && m >= 0) workers.push_back(started);
        loading = -1;
        last_active = now_s();
        return ok;
    }
    void fail_queued(int m, const std::string& err) {   // mu held
        for (auto it = queue.begin(); it != queue.end();) {
            if ((*it)->model == m) { (*it)->failed = true; (*it)->error = err; (*it)->done = true; it = queue.erase(it); }
            else ++it;
        }
        cv.notify_all();
    }
    void prune_dead_jobs() {   // mu held: drop queued jobs whose client already disconnected (e.g. CLOSE-WAIT)
        bool any = false;
        for (auto it = queue.begin(); it != queue.end();) {
            if ((*it)->aborted || ((*it)->cfd >= 0 && !client_alive((*it)->cfd))) {
                logf("dropped disconnected queued request for %s (waited %.1f s)",
                     cfg.models[(*it)->model].name.c_str(), now_s() - (*it)->t);
                (*it)->aborted = true; (*it)->failed = true; (*it)->done = true;
                it = queue.erase(it);
                any = true;
            } else ++it;
        }
        if (any) cv.notify_all();
    }
    void dispatch_loop() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv.wait(lk, [&] { return stopping || (!active && (force != -1 || !queue.empty())); });
            if (stopping) return;
            prune_dead();
            if (force != -1) {
                const int m = force == FORCE_UNLOAD ? -1 : force;
                force = -1;
                if (m < 0 ? !workers.empty() : !find_worker(m)) {
                    std::string err;
                    if (!switch_to(lk, m, err)) { logf("%s", err.c_str()); fail_queued(m, err); }
                }
                continue;
            }
            prune_dead_jobs();
            if (queue.empty()) continue;
            // 1. Prefer a queued job whose model is already loaded (zero swap).
            auto it = std::find_if(queue.begin(), queue.end(), [&](const std::shared_ptr<Job>& j) { return find_worker(j->model) != nullptr; });
            if (it == queue.end()) {
                // 2. Next, a job that can co-reside with all currently loaded workers (no eviction -> start immediately).
                auto it_co = std::find_if(queue.begin(), queue.end(), [&](const std::shared_ptr<Job>& j) { return can_coexist_with_all(j->model); });
                if (it_co != queue.end()) {
                    it = it_co;
                } else {
                    // 3. Evicting a loaded worker: wait until idle for switch_idle seconds.
                    const double idle = now_s() - last_active;
                    if (!workers.empty() && idle < cfg.switch_idle) {
                        cv.wait_for(lk, std::chrono::duration<double>(cfg.switch_idle - idle));
                        continue;
                    }
                    it = queue.begin();
                }
            }
            auto j = *it;
            queue.erase(it);
            active = j;
            Worker* wk = find_worker(j->model);
            if (!wk) {
                std::string err;
                if (!switch_to(lk, j->model, err)) {
                    logf("%s", err.c_str());
                    j->failed = true; j->error = err; j->done = true; active.reset();
                    fail_queued(j->model, err);
                    continue;
                }
                wk = find_worker(j->model);
            }
            if (j->aborted || (j->cfd >= 0 && !client_alive(j->cfd))) {
                logf("dropped disconnected request for %s before dispatch (waited %.1f s)",
                     cfg.models[j->model].name.c_str(), now_s() - j->t);
                j->aborted = true; j->failed = true; j->done = true; active.reset();
                cv.notify_all();
                continue;
            }
            if (!wk) {
                j->failed = true; j->error = "worker exited unexpectedly"; j->done = true; active.reset();
                cv.notify_all();
                continue;
            }
            // keep the most recently used worker at the back (shown as `loaded` in status)
            const Worker used = *wk;
            if (workers.back().model != used.model) {
                workers.erase(workers.begin() + (wk - workers.data()));
                workers.push_back(used);
            }
            j->port = used.port;
            j->granted = true;
            cv.notify_all();
            cv.wait(lk, [&] { return stopping || !active; });
            last_active = now_s();
            if (stopping) return;
        }
    }
    // forced switch (terminal / HTTP): m = model index or FORCE_UNLOAD
    void request_switch(int m) {
        std::lock_guard<std::mutex> lk(mu);
        force = m;
        cv.notify_all();
    }
    // client side: wait for the job's turn (true) or failure / client disconnect (false, error/aborted set)
    bool acquire(const std::shared_ptr<Job>& j) {
        std::unique_lock<std::mutex> lk(mu);
        if (j->cfd >= 0 && !client_alive(j->cfd)) { j->aborted = true; return false; }
        queue.push_back(j);
        cv.notify_all();
        for (;;) {
            if (j->granted || j->failed || stopping) break;
            if (j->cfd >= 0 && !client_alive(j->cfd)) {
                auto it = std::find(queue.begin(), queue.end(), j);
                if (it != queue.end()) {
                    queue.erase(it);
                    logf("dropped disconnected queued request for %s (waited %.1f s)",
                         cfg.models[j->model].name.c_str(), now_s() - j->t);
                    j->aborted = true;
                    return false;
                }
                // dispatch_loop already popped j into `active` (e.g. during switch_to): mark aborted and wait for it to release
                j->aborted = true;
            }
            cv.wait_for(lk, std::chrono::milliseconds(250));
        }
        return j->granted;
    }
    void release(const std::shared_ptr<Job>& j) {
        std::lock_guard<std::mutex> lk(mu);
        j->done = true;
        if (active == j) active.reset();
        cv.notify_all();
    }
    void shutdown() {
        std::vector<Worker> to_stop;
        { std::lock_guard<std::mutex> lk(mu); stopping = true; to_stop = std::move(workers); workers.clear(); cv.notify_all(); }
        { std::lock_guard<std::mutex> lk(res_mu); }
        residents_stop();
        stop_workers(to_stop);
    }

    JV status() {
        JV o = JV::obj();
        int status_port = -1;
        {
            std::lock_guard<std::mutex> lk(mu);
            prune_dead();
            o.set("loaded", workers.empty() ? JV() : JV::str(cfg.models[workers.back().model].name));
            JV lm = JV::arr();
            for (const Worker& wk : workers) lm.push(JV::str(cfg.models[wk.model].name));
            o.set("loaded_models", lm);
            o.set("loading", loading >= 0 ? JV::str(cfg.models[loading].name) : JV());
            o.set("busy", JV::boolean((bool) active));
            o.set("queued", JV::num((long long) queue.size()));
            JV q = JV::obj();
            for (const auto& j : queue) {
                const std::string& n = cfg.models[j->model].name;
                const JV* c = q.get(n);
                q.set(n, JV::num(c ? c->i + 1 : 1));
            }
            o.set("queue", q);
            // query live prefill/decode progress from the active (or loaded) duet-server worker
            if (active && active->port > 0 && cfg.models[active->model].kind == "llm" && cfg.models[active->model].exec.empty()) {
                status_port = active->port;
            } else {
                for (auto it = workers.rbegin(); it != workers.rend(); ++it) {
                    if (cfg.models[it->model].kind == "llm" && cfg.models[it->model].exec.empty()) { status_port = it->port; break; }
                }
            }
        }
        if (status_port > 0) {
            JV prog;
            if (worker_get_json(status_port, "/status", prog)) o.set("progress", prog);
        }
        JV rs = JV::arr();
        {
            std::lock_guard<std::mutex> lk2(res_mu);
            for (const Resident& r : res) {
                JV e = JV::obj();
                e.set("model", JV::str(cfg.models[r.model].name)); e.set("ready", JV::boolean(r.ready)); e.set("port", JV::num(cfg.models[r.model].port));
                rs.push(e);
            }
        }
        o.set("resident", rs);
        return o;
    }
    // /v1/models: chat models, plus image / video ones typed so chat clients (Hermes' model picker) leave them out;
    // speech models are chosen by name in the clients' TTS / STT settings and listed only with all = true
    JV models_json(bool all = false) const {
        JV d = JV::arr();
        for (const Model& m : cfg.models) {
            if (!all && (m.kind == "stt" || m.kind == "tts")) continue;
            JV e = JV::obj();
            e.set("id", JV::str(m.name)); e.set("object", JV::str("model")); e.set("owned_by", JV::str("duet"));
            e.set("type", JV::str(m.kind));
            if (m.resident) e.set("resident", JV::boolean(true));
            if (!m.co_resident.empty()) {
                JV cr = JV::arr();
                for (const auto& s : m.co_resident) cr.push(JV::str(s));
                e.set("co_resident", cr);
            }
            if (m.kind == "image") e.set("edits", JV::boolean(m.edits));   // takes /v1/images/edits
            if (m.ctx > 0) { e.set("context_length", JV::num(m.ctx)); e.set("max_model_len", JV::num(m.ctx)); }
            d.push(e);
            for (const Variant& v : cfg.variants) {
                if (v.base != m.name) continue;
                JV x = e;
                x.set("id", JV::str(v.name)); x.set("variant_of", JV::str(m.name)); x.set("request", v.request);
                d.push(x);
            }
        }
        JV o = JV::obj();
        o.set("object", JV::str("list")); o.set("data", d);
        return o;
    }
};
Daemon* g_d = nullptr;

std::string base64_encode(const std::string& in) {
    static const char* A = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string o;
    o.reserve((in.size() + 2) / 3 * 4);
    size_t i = 0;
    for (; i + 2 < in.size(); i += 3) {
        const uint32_t v = ((uint8_t) in[i] << 16) | ((uint8_t) in[i + 1] << 8) | (uint8_t) in[i + 2];
        o += A[v >> 18]; o += A[(v >> 12) & 63]; o += A[(v >> 6) & 63]; o += A[v & 63];
    }
    if (i < in.size()) {
        uint32_t v = (uint8_t) in[i] << 16;
        if (i + 1 < in.size()) v |= (uint8_t) in[i + 1] << 8;
        o += A[v >> 18]; o += A[(v >> 12) & 63];
        o += i + 1 < in.size() ? A[(v >> 6) & 63] : '=';
        o += '=';
    }
    return o;
}
void base64_decode_into(const std::string& s, std::vector<uint8_t>& out) {
    out.clear();
    uint32_t acc = 0;
    int bits = 0;
    for (unsigned char c : s) {
        int v;
        if (c >= 'A' && c <= 'Z') v = c - 'A'; else if (c >= 'a' && c <= 'z') v = c - 'a' + 26;
        else if (c >= '0' && c <= '9') v = c - '0' + 52; else if (c == '+' || c == '-') v = 62; else if (c == '/' || c == '_') v = 63;
        else if (c == '=') break; else continue;
        acc = (acc << 6) | (uint32_t) v; bits += 6;
        if (bits >= 8) { bits -= 8; out.push_back((uint8_t) (acc >> bits)); }
    }
}

// forward one request to a worker and stream its response back
void forward(int cfd, int port, const std::string& method, const std::string& path, const std::string& ctype, const std::string& body) {
    if (!client_alive(cfd)) {
        logf("client disconnected before forwarding %s %s", method.c_str(), path.c_str());
        return;
    }
    const int wfd = connect_local(port);
    if (wfd < 0) { respond_error(cfd, 503, "model worker unavailable", "server_error"); return; }
    std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: " + ctype + "\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
    if (!send_all(wfd, req)) { ::close(wfd); respond_error(cfd, 503, "model worker unavailable", "server_error"); return; }
    const double t0 = now_s();
    short cev = POLLERR | POLLHUP;
#ifdef POLLRDHUP
    cev |= POLLRDHUP;
#endif
    char buf[65536];
    for (;;) {
        pollfd pf[2] = {{wfd, POLLIN, 0}, {cfd, cev, 0}};
        const int pr = ::poll(pf, 2, 1000);
        if (pr < 0) { if (errno == EINTR) continue; break; }
        if (!client_alive(cfd)) {
            logf("client disconnected during %s %s (%.1f s)", method.c_str(), path.c_str(), now_s() - t0);
            break;
        }
        if (pr == 0) continue;
        if (!(pf[0].revents & (POLLIN | POLLHUP | POLLERR))) continue;
        const ssize_t n = ::recv(wfd, buf, sizeof buf, 0);
        if (n <= 0) { if (n < 0 && errno == EINTR) continue; break; }
        if (!client_alive(cfd) || !send_all(cfd, std::string(buf, (size_t) n))) {
            logf("client write failed/timed out during %s %s (%.1f s)", method.c_str(), path.c_str(), now_s() - t0);
            break;   // client gone: closing the worker socket stops generation
        }
    }
    ::close(wfd);
}
void proxy(int cfd, int port, const HttpReq& r) { forward(cfd, port, r.method, r.path, "application/json", r.body); }
bool call_worker(int port, const std::string& method, const std::string& path, const std::string& ctype, const std::string& body, HttpResp& out, int watch_fd = -1) {
    const int fd = connect_local(port);
    if (fd < 0) return false;
    const bool ok = http_exchange(fd, method, path, ctype, body, out, watch_fd);
    ::close(fd);
    return ok;
}

// run fn(port) on model m: a resident worker directly, a GPU model in its turn (the GPU worker switched to it)
template <class F>
bool with_model(int fd, int m, F fn) {
    Daemon& D = *g_d;
    const Model& M = D.cfg.models[m];
    if (M.resident) {
        if (!D.resident_ready(m)) { respond_error(fd, 503, M.name + " is starting", "server_error"); return false; }
        fn(M.port);
        return true;
    }
    auto j = std::make_shared<Job>();
    j->model = m; j->cfd = fd; j->t = now_s();
    if (!D.acquire(j)) { if (!j->aborted) respond_error(fd, 503, j->error.empty() ? "daemon stopping" : j->error, "server_error"); return false; }
    fn(j->port);
    D.release(j);
    return true;
}
const std::string& hdr(const HttpReq& r, const char* k) {
    static const std::string none;
    auto it = r.headers.find(k);
    return it == r.headers.end() ? none : it->second;
}
std::string rand_hex(int n) {
    static std::mt19937_64 rng(std::random_device{}());
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    std::string s;
    for (int i = 0; i < n; ++i) s += "0123456789abcdef"[rng() & 15];
    return s;
}

// ---------------------------------------------------------------- images: OpenAI images API (sd-server)
// Generation settings beyond OpenAI's fields, the same for images and videos (JSON values, or form text in a multipart
// upload): negative_prompt, seed (-1 random), steps, cfg_scale, sampler, scheduler, strength, and sd_cpp_extra_args
// (an object, or its JSON text, in sd-server's own per-request schema: hires, vae_tiling_params, cache_mode, skip-layer
// guidance, custom_sigmas, ...). Collected into one object in sd-server's schema; a named field wins over the same key
// in sd_cpp_extra_args.
void merge_into(JV& dst, const JV& src) {   // deep: objects merge key by key, anything else replaces
    for (const auto& kv : src.o) {
        const JV* d = dst.get(kv.first);
        if (d && d->is_obj() && kv.second.is_obj()) { JV m = *d; merge_into(m, kv.second); dst.set(kv.first, m); }
        else dst.set(kv.first, kv.second);
    }
}
bool gen_overrides(const JV& rq, JV& out, std::string& err) {
    out = JV::obj();
    const JV& xa = rq["sd_cpp_extra_args"];
    if (xa.is_str() && !xa.s.empty()) {
        try { out = JV::parse(xa.s); } catch (const std::exception& e) { err = std::string("sd_cpp_extra_args: bad JSON: ") + e.what(); return false; }
        if (!out.is_obj()) { err = "sd_cpp_extra_args must be an object"; return false; }
    } else if (xa.is_obj()) out = xa;
    else if (!xa.is_null() && !xa.is_str()) { err = "sd_cpp_extra_args must be an object"; return false; }
    struct NumField { const char* key; double lo, hi; bool integer; };
    static const NumField nums[] = {{"seed", -1, 9007199254740991.0, true}, {"steps", 2, 1000, true},
                                    {"cfg_scale", 0, 100, false}, {"strength", 0, 1, false}};
    JV named = JV::obj(), sp = JV::obj(), g = JV::obj();
    for (const NumField& nf : nums) {
        const JV& x = rq[nf.key];
        if (x.is_null() || (x.is_str() && x.s.empty())) continue;
        double v = NAN;
        if (x.is_num()) v = x.as_num();
        else if (x.is_str()) { char* e = nullptr; v = std::strtod(x.s.c_str(), &e); if (*e) v = NAN; }
        if (!std::isfinite(v) || v < nf.lo || v > nf.hi || (nf.integer && v != std::floor(v))) {
            char b[160];
            std::snprintf(b, sizeof b, "%s must be %s in [%.17g, %.17g]", nf.key, nf.integer ? "an integer" : "a number", nf.lo, nf.hi);
            err = b;
            return false;
        }
        const std::string k = nf.key;
        if (k == "seed") named.set("seed", JV::num((long long) v));
        else if (k == "strength") named.set("strength", JV::real(v));
        else if (k == "steps") sp.set("sample_steps", JV::num((long long) v));
        else g.set("txt_cfg", JV::real(v));
    }
    for (const char* k : {"negative_prompt", "sampler", "scheduler"}) {
        const JV& x = rq[k];
        if (x.is_null()) continue;
        if (!x.is_str()) { err = std::string(k) + " must be a string"; return false; }
        if (std::string(k) == "negative_prompt") named.set(k, x);
        else if (!x.s.empty()) sp.set(std::string(k) == "sampler" ? "sample_method" : "scheduler", x);
    }
    if (!g.o.empty()) sp.set("guidance", g);
    if (!sp.o.empty()) named.set("sample_params", sp);
    merge_into(out, named);
    return true;
}
// sd-server's OpenAI image routes read only OpenAI's fields; anything else reaches them as a JSON object in the prompt,
// <sd_cpp_extra_args>{...}</sd_cpp_extra_args>. The overrides are merged into the one the client put there, if any.
bool prompt_with_extra_args(std::string& prompt, const JV& over, std::string& err) {
    static const std::string open = "<sd_cpp_extra_args>", close = "</sd_cpp_extra_args>";
    JV ex = JV::obj();
    const size_t i = prompt.find(open), k = i == std::string::npos ? std::string::npos : prompt.find(close, i);
    if (k != std::string::npos) {
        try { ex = JV::parse(prompt.substr(i + open.size(), k - i - open.size())); } catch (...) { ex = JV(); }
        if (!ex.is_obj()) { err = "the prompt's <sd_cpp_extra_args> is not a JSON object"; return false; }
        prompt.erase(i, k + close.size() - i);
    }
    merge_into(ex, over);
    prompt += open + ex.dump() + close;
    return true;
}
// ---------------------------------------------------------------- masked edits (inpainting)
// An 8-bit grayscale PNG (stored deflate blocks): the mask as sd-server reads it.
uint32_t png_crc(const uint8_t* p, size_t n, uint32_t c) {
    static const std::vector<uint32_t> t = [] {
        std::vector<uint32_t> v(256);
        for (uint32_t i = 0; i < 256; ++i) { uint32_t x = i; for (int k = 0; k < 8; ++k) x = x & 1 ? 0xedb88320u ^ (x >> 1) : x >> 1; v[i] = x; }
        return v;
    }();
    for (size_t i = 0; i < n; ++i) c = t[(c ^ p[i]) & 255] ^ (c >> 8);
    return c;
}
std::string png_gray(const std::vector<uint8_t>& px, int w, int h) {
    auto be32 = [](std::string& o, uint32_t v) { for (int s = 24; s >= 0; s -= 8) o += (char) ((v >> s) & 255); };
    auto chunk = [&](std::string& o, const char* type, const std::string& data) {
        be32(o, (uint32_t) data.size());
        const std::string td = std::string(type, 4) + data;
        o += td;
        be32(o, png_crc((const uint8_t*) td.data(), td.size(), 0xffffffffu) ^ 0xffffffffu);
    };
    std::string raw;
    raw.reserve((size_t) h * (w + 1));
    for (int y = 0; y < h; ++y) { raw += '\0'; raw.append((const char*) px.data() + (size_t) y * w, (size_t) w); }
    std::string z = "\x78\x01";
    uint32_t a = 1, b = 0;
    for (unsigned char c : raw) { a = (a + c) % 65521; b = (b + a) % 65521; }
    for (size_t i = 0; i < raw.size() || i == 0; i += 65535) {
        const size_t n = std::min<size_t>(65535, raw.size() - i);
        z += (char) (i + n >= raw.size() ? 1 : 0);
        z += (char) (n & 255); z += (char) (n >> 8); z += (char) (~n & 255); z += (char) ((~n >> 8) & 255);
        z.append(raw, i, n);
        if (raw.empty()) break;
    }
    be32(z, (b << 16) | a);
    std::string ihdr;
    be32(ihdr, (uint32_t) w); be32(ihdr, (uint32_t) h);
    ihdr += std::string("\x08\x00\x00\x00\x00", 5);   // 8-bit grayscale
    std::string o = "\x89PNG\r\n\x1a\n";
    chunk(o, "IHDR", ihdr); chunk(o, "IDAT", z); chunk(o, "IEND", "");
    return o;
}
// The edit mask, either convention, to sd-server's (white = repaint, black = keep; alpha ignored there): a mask with
// transparency is OpenAI's (fully transparent = edit), one without is black and white (white = edit).
bool mask_to_gray_png(const std::string& in, std::string& png, std::string& err) {
    int w = 0, h = 0, c = 0;
    unsigned char* p = stbi_load_from_memory((const stbi_uc*) in.data(), (int) in.size(), &w, &h, &c, 4);
    if (!p) { err = std::string("cannot decode the mask (PNG, JPEG, BMP, GIF): ") + stbi_failure_reason(); return false; }
    const size_t n = (size_t) w * h;
    bool alpha = false;
    for (size_t i = 0; i < n && !alpha; ++i) alpha = p[i * 4 + 3] != 255;
    std::vector<uint8_t> g(n);
    for (size_t i = 0; i < n; ++i) {
        const unsigned char* q = p + i * 4;
        g[i] = alpha ? (q[3] == 0 ? 255 : 0) : (uint8_t) ((q[0] * 77 + q[1] * 150 + q[2] * 29) >> 8);
    }
    stbi_image_free(p);
    png = png_gray(g, w, h);
    return true;
}
// A masked edit: the first image repainted where the mask says, through sd-server's native job API (init_image +
// mask_image; its OpenAI edits route takes the images as references only and refuses a mask). Works on any image
// model: the masked area is regenerated from the prompt (strength 1 unless the request sets it), the rest kept.
void inpaint(int fd, int port, const std::string& image, const std::string& mask_png, const std::map<std::string, std::string>& f, const JV& over) {
    JV q = JV::obj();
    q.set("prompt", JV::str(f.count("prompt") ? f.at("prompt") : ""));
    q.set("init_image", JV::str(base64_encode(image)));
    q.set("mask_image", JV::str(base64_encode(mask_png)));
    q.set("strength", JV::real(1.0));
    int w = 0, h = 0, c = 0;
    const std::string size = f.count("size") ? f.at("size") : "";
    if (size.empty() || size == "auto" || std::sscanf(size.c_str(), "%dx%d", &w, &h) != 2) {
        if (!stbi_info_from_memory((const stbi_uc*) image.data(), (int) image.size(), &w, &h, &c)) w = h = 0;
        w = w / 32 * 32; h = h / 32 * 32;   // the image's own size, as OpenAI's edits keep it
    }
    if (w >= 64 && h >= 64) { q.set("width", JV::num(w)); q.set("height", JV::num(h)); }
    if (f.count("n")) q.set("batch_count", JV::num(std::max(1, std::min(8, std::atoi(f.at("n").c_str())))));
    const std::string fmt = f.count("output_format") ? f.at("output_format") : "png";
    q.set("output_format", JV::str(fmt));
    if (f.count("output_compression")) q.set("output_compression", JV::num(std::atoi(f.at("output_compression").c_str())));
    merge_into(q, over);
    HttpResp resp;
    if (!call_worker(port, "POST", "/sdcpp/v1/img_gen", "application/json", q.dump(), resp) || resp.status / 100 != 2) {
        respond_error(fd, resp.status >= 400 ? resp.status : 503, "image worker: " + (resp.body.empty() ? std::string("unavailable") : resp.body.substr(0, 400)), "server_error");
        return;
    }
    std::string job;
    try { job = JV::parse(resp.body)["id"].str_or(""); } catch (...) {}
    if (job.empty()) { respond_error(fd, 502, "image worker: no job id", "server_error"); return; }
    for (const double t0 = now_s(); now_s() - t0 < 3600;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        HttpResp st;
        if (!call_worker(port, "GET", "/sdcpp/v1/jobs/" + job, "", "", st)) { respond_error(fd, 502, "the image worker exited", "server_error"); return; }
        JV js;
        try { js = JV::parse(st.body); } catch (...) { continue; }
        const std::string s = js["status"].str_or("");
        if (s == "completed") {
            JV data = JV::arr();
            for (const JV& im : js["result"]["images"].a) { JV e = JV::obj(); e.set("b64_json", JV::str(im["b64_json"].str_or(""))); data.push(e); }
            JV o = JV::obj();
            o.set("created", JV::num((long long) std::time(nullptr)));
            o.set("data", data);
            o.set("output_format", JV::str(fmt));
            respond(fd, 200, o.dump());
            return;
        }
        if (s == "failed" || s == "cancelled") { respond_error(fd, 500, js["error"]["message"].str_or(s), "server_error"); return; }
    }
    respond_error(fd, 504, "the image job timed out", "server_error");
}
void handle_images(int fd, const HttpReq& r) {
    Daemon& D = *g_d;
    const std::string& ct = hdr(r, "content-type");
    std::string name, ctype = ct.empty() ? "application/json" : ct, body = r.body, err;
    JV over;
    if (ct.find("multipart/") != std::string::npos) {
        std::vector<FormPart> parts;
        if (!parse_form(ct, r.body, parts)) { respond_error(fd, 400, "bad multipart body"); return; }
        JV rq = JV::obj();
        FormPart* prompt = nullptr;
        const FormPart *image = nullptr, *mask = nullptr;
        std::map<std::string, std::string> f;
        for (FormPart& fp : parts) {
            if (fp.name == "model") name = fp.data;
            if (fp.name == "prompt") prompt = &fp;
            if ((fp.name == "image[]" || fp.name == "image") && !image) image = &fp;
            if (fp.name == "mask") mask = &fp;
            else if (fp.filename.empty() && fp.name != "image[]" && fp.name != "image") { rq.set(fp.name, JV::str(fp.data)); f[fp.name] = fp.data; }
        }
        if (!gen_overrides(rq, over, err)) { respond_error(fd, 400, err); return; }
        if (mask && r.path == "/v1/images/edits") {
            if (!image) { respond_error(fd, 400, "a mask needs an image to edit (image[])"); return; }
            if (f["prompt"].empty()) { respond_error(fd, 400, "\"prompt\" is required"); return; }
            std::string mpng;
            if (!mask_to_gray_png(mask->data, mpng, err)) { respond_error(fd, 400, err); return; }
            const int m = D.resolve_kind(name, "image");   // any image model: inpainting needs no reference support
            if (m < 0) { respond_error(fd, 404, "no image model is configured"); return; }
            const std::string img = image->data;
            with_model(fd, m, [&](int port) { inpaint(fd, port, img, mpng, f, over); });
            return;
        }
        if (!over.o.empty() && prompt) {
            if (!prompt_with_extra_args(prompt->data, over, err)) { respond_error(fd, 400, err); return; }
            const std::string bnd = "duet" + rand_hex(24);
            body = build_form(bnd, parts);
            ctype = "multipart/form-data; boundary=" + bnd;
        }
    } else {
        JV j;
        try { j = JV::parse(r.body); } catch (const std::exception& e) { respond_error(fd, 400, std::string("bad JSON: ") + e.what()); return; }
        name = j["model"].str_or("");
        if (!gen_overrides(j, over, err)) { respond_error(fd, 400, err); return; }
        if (!over.o.empty() && j["prompt"].is_str()) {
            std::string p = j["prompt"].s;
            if (!prompt_with_extra_args(p, over, err)) { respond_error(fd, 400, err); return; }
            j.set("prompt", JV::str(p));
            body = j.dump();
        }
    }
    int m = D.resolve_kind(name, "image");
    if (m < 0) { respond_error(fd, 404, "no image model is configured"); return; }
    // edits need a model that takes reference images: a text-to-image model given one fails (Qwen-Image 2.1 without
    // its encoder's vision tower) or takes the worker down (Z-Image asserts). A request naming such a model is refused;
    // one naming no image model (gpt-image-1, ...) goes to the first that can edit.
    if (r.path == "/v1/images/edits" && !D.cfg.models[m].edits) {
        std::string can;
        int first = -1;
        for (size_t i = 0; i < D.cfg.models.size(); ++i)
            if (D.cfg.models[i].kind == "image" && D.cfg.models[i].edits) { if (first < 0) first = (int) i; can += (can.empty() ? "" : ", ") + D.cfg.models[i].name; }
        const int named = name.empty() ? -1 : D.resolve(name);
        if (first < 0) { respond_error(fd, 400, "no configured image model can edit images"); return; }
        if (named == m) { respond_error(fd, 400, D.cfg.models[m].name + " cannot edit images (models that can: " + can + ")"); return; }
        m = first;
    }
    with_model(fd, m, [&](int port) { forward(fd, port, "POST", r.path, ctype, body); });
}

// ---------------------------------------------------------------- speech to text: OpenAI transcriptions (llama-server)
// voice notes arrive as Ogg Opus, which the workers do not read: decoded here to 16 kHz mono WAV
void handle_stt(int fd, const HttpReq& r) {
    Daemon& D = *g_d;
    const std::string& ct = hdr(r, "content-type");
    std::vector<FormPart> parts;
    if (!parse_form(ct, r.body, parts)) { respond_error(fd, 400, "expected a multipart/form-data upload with a \"file\""); return; }
    std::string name;
    FormPart* file = nullptr;
    for (FormPart& fp : parts) { if (fp.name == "model") name = fp.data; if (fp.name == "file") file = &fp; }
    if (!file) { respond_error(fd, 400, "no \"file\" in the upload"); return; }
    const int m = D.resolve_kind(name, "stt");
    if (m < 0) { respond_error(fd, 404, "no speech-to-text model is configured"); return; }
    const uint8_t* d = (const uint8_t*) file->data.data();
    if (audio::is_ogg(d, file->data.size())) {
        audio::Pcm pcm;
        std::string err;
        if (!audio::decode_ogg_opus(d, file->data.size(), pcm, err)) { respond_error(fd, 400, err); return; }
        file->data = audio::encode_wav(audio::resample(audio::to_mono(pcm), 16000));
        file->filename = "audio.wav";
        file->ctype = "audio/wav";
    }
    // the worker answers JSON only: text / verbose_json / srt / vtt are made from its text here
    std::string want = "json";
    for (FormPart& fp : parts) if (fp.name == "response_format") { want = fp.data; fp.data = "json"; }
    const std::string bnd = "duet" + rand_hex(24);
    const std::string body = build_form(bnd, parts);
    const std::string ctype = "multipart/form-data; boundary=" + bnd;
    if (want == "json" || want.empty()) {
        with_model(fd, m, [&](int port) { forward(fd, port, "POST", r.path, ctype, body); });
        return;
    }
    if (want != "text" && want != "verbose_json" && want != "srt" && want != "vtt") { respond_error(fd, 400, "response_format must be json, text, verbose_json, srt or vtt"); return; }
    HttpResp resp;
    bool called = false;
    if (!with_model(fd, m, [&](int port) { called = call_worker(port, "POST", r.path, ctype, body, resp); })) return;
    if (!called) { respond_error(fd, 503, "speech worker unavailable", "server_error"); return; }
    if (resp.status != 200) { respond(fd, resp.status, resp.body, "application/json"); return; }
    std::string text;
    try { text = JV::parse(resp.body)["text"].str_or(""); } catch (...) { respond_error(fd, 500, "speech worker: bad response", "server_error"); return; }
    // duration of the audio (for verbose_json / subtitles): from the WAV we may have made, else unknown
    double dur = 0;
    for (const FormPart& fp : parts)
        if (fp.name == "file" && audio::is_wav((const uint8_t*) fp.data.data(), fp.data.size())) {
            audio::Pcm p; std::string e;
            if (audio::decode_wav((const uint8_t*) fp.data.data(), fp.data.size(), p, e) && p.rate > 0) dur = (double) p.frames() / p.rate;
        }
    auto ts = [](double t, char sep) {
        char b[32];
        const int ms = (int) std::lround(t * 1000);
        std::snprintf(b, sizeof b, "%02d:%02d:%02d%c%03d", ms / 3600000, ms / 60000 % 60, ms / 1000 % 60, sep, ms % 1000);
        return std::string(b);
    };
    if (want == "text") { respond(fd, 200, text + "\n", "text/plain; charset=utf-8"); return; }
    if (want == "srt") { respond(fd, 200, "1\n" + ts(0, ',') + " --> " + ts(dur, ',') + "\n" + text + "\n", "text/plain; charset=utf-8"); return; }
    if (want == "vtt") { respond(fd, 200, "WEBVTT\n\n" + ts(0, '.') + " --> " + ts(dur, '.') + "\n" + text + "\n", "text/vtt; charset=utf-8"); return; }
    JV o = JV::obj(), segs = JV::arr(), sg = JV::obj();
    o.set("task", JV::str("transcribe")); o.set("duration", JV::real(dur)); o.set("text", JV::str(text));
    sg.set("id", JV::num(0)); sg.set("start", JV::real(0)); sg.set("end", JV::real(dur)); sg.set("text", JV::str(text));
    segs.push(sg);
    o.set("segments", segs);
    respond(fd, 200, o.dump());
}

// ---------------------------------------------------------------- text to speech: OpenAI speech (tts-server)
// the workers write PCM / WAV; Opus (Ogg) and MP3 are encoded here
void handle_tts(int fd, const HttpReq& r) {
    Daemon& D = *g_d;
    JV j;
    try { j = JV::parse(r.body); } catch (const std::exception& e) { respond_error(fd, 400, std::string("bad JSON: ") + e.what()); return; }
    const int m = D.resolve_kind(j["model"].str_or(""), "tts");
    if (m < 0) { respond_error(fd, 404, "no text-to-speech model is configured"); return; }
    const Model& M = D.cfg.models[m];
    const std::string fmt = j["response_format"].str_or("mp3");
    if (std::find(M.formats.begin(), M.formats.end(), fmt) != M.formats.end()) {
        with_model(fd, m, [&](int port) { forward(fd, port, "POST", r.path, "application/json", r.body); });
        return;
    }
    if (fmt != "opus" && fmt != "mp3") { respond_error(fd, 400, "response_format must be mp3, opus, wav or pcm"); return; }
    j.set("response_format", JV::str("wav"));
    j.set("stream", JV::boolean(false));
    HttpResp resp;
    bool called = false;
    if (!with_model(fd, m, [&](int port) { called = call_worker(port, "POST", r.path, "application/json", j.dump(), resp); })) return;
    if (!called) { respond_error(fd, 503, "speech worker unavailable", "server_error"); return; }
    if (resp.status != 200) { respond(fd, resp.status, resp.body, "application/json"); return; }
    audio::Pcm pcm;
    std::string err, out;
    if (!audio::decode_wav((const uint8_t*) resp.body.data(), resp.body.size(), pcm, err)) { respond_error(fd, 500, "speech worker: " + err, "server_error"); return; }
    const bool ok = fmt == "opus" ? audio::encode_ogg_opus(pcm, out, err) : audio::encode_mp3(pcm, out, err);
    if (!ok) { respond_error(fd, 500, err, "server_error"); return; }
    respond(fd, 200, out, fmt == "opus" ? "audio/ogg" : "audio/mpeg");
}
// voice registry of a TTS worker (list / add / delete), for the model named in the body or the default one
void handle_voices(int fd, const HttpReq& r) {
    Daemon& D = *g_d;
    std::string name;
    if (r.method == "POST") { try { name = JV::parse(r.body)["model"].str_or(""); } catch (...) {} }
    const int m = D.resolve_kind(name, "tts");
    if (m < 0) { respond_error(fd, 404, "no text-to-speech model is configured"); return; }
    with_model(fd, m, [&](int port) { forward(fd, port, r.method, r.path, "application/json", r.body); });
}

// ---------------------------------------------------------------- embeddings: OpenAI embeddings (llama-server)
// An instruction-aware embedder (Qwen3-VL-Embedding) reads each input inside a chat prompt - the model's "prompt" with
// {instruction} and {input} - and the worker (--embeddings --pooling last) returns the last token's state, L2-normalized.
// Beyond OpenAI's fields: "instruction" (the task, e.g. "Retrieve passages that answer the question."; default the
// model's), and inputs that are objects {"text": ..., "image": data URL or base64 (or a list of them)} for a worker
// with --mmproj. "dimensions" keeps the first n values (Matryoshka-trained) and renormalizes. Token-id inputs (what
// some clients send after counting with OpenAI's tokenizer) mean nothing to another model's vocabulary: refused.
bool ends_in_punct(const std::string& s) {   // the reference appends '.' to an instruction ending in a letter
    if (s.empty()) return true;
    const unsigned char c = (unsigned char) s.back();
    if (c < 0x80) return std::ispunct(c) != 0;
    size_t i = s.size() - 1;
    while (i > 0 && ((unsigned char) s[i] & 0xC0) == 0x80) --i;
    const std::string cp = s.substr(i);
    for (const char* p : {"。", "！", "？", "，", "；", "：", "、", "…", "」", "』", "）", "】", "》", "”", "’", "¿", "¡", "—", "．"})
        if (cp == p) return true;
    return false;
}
void handle_embeddings(int fd, const HttpReq& r) {
    Daemon& D = *g_d;
    JV j;
    try { j = JV::parse(r.body); } catch (const std::exception& e) { respond_error(fd, 400, std::string("bad JSON: ") + e.what()); return; }
    const int m = D.resolve_kind(j["model"].str_or(""), "embedding");
    if (m < 0) { respond_error(fd, 404, "no embedding model is configured"); return; }
    const Model& M = D.cfg.models[m];
    const std::string enc = j["encoding_format"].str_or("float");
    if (enc != "float" && enc != "base64") { respond_error(fd, 400, "encoding_format must be float or base64"); return; }
    long long dims = 0;
    if (!j["dimensions"].is_null()) {
        if (j["dimensions"].kind != JV::Int || j["dimensions"].i < M.min_dims) { respond_error(fd, 400, "dimensions must be an integer >= " + std::to_string(M.min_dims)); return; }
        dims = j["dimensions"].i;
    }
    std::string instr = M.instruction;
    if (!j["instruction"].is_null()) {
        if (!j["instruction"].is_str()) { respond_error(fd, 400, "instruction must be a string"); return; }
        instr = j["instruction"].s;
    }
    while (!instr.empty() && std::isspace((unsigned char) instr.back())) instr.pop_back();
    while (!instr.empty() && std::isspace((unsigned char) instr.front())) instr.erase(0, 1);
    if (instr.empty()) instr = M.instruction;
    else if (!ends_in_punct(instr)) instr += '.';

    const JV& in = j["input"];
    std::vector<const JV*> items;
    if (in.is_str() || in.is_obj()) items.push_back(&in);
    else if (in.is_arr()) for (const JV& x : in.a) items.push_back(&x);
    if (items.empty()) { respond_error(fd, 400, "\"input\" must be a string, an {\"text\", \"image\"} object, or a non-empty list of them"); return; }
    if (items.size() > 2048) { respond_error(fd, 400, "at most 2048 inputs per request"); return; }
    // the template around {input}, with the instruction in (text the user sent is not searched for placeholders)
    auto with_instr = [&](std::string p) {
        for (size_t q = 0; (q = p.find("{instruction}", q)) != std::string::npos; q += instr.size()) p.replace(q, 13, instr);
        return p;
    };
    const size_t at = M.prompt.find("{input}");
    const std::string pre = with_instr(M.prompt.substr(0, at)), post = with_instr(M.prompt.substr(at + 7));
    auto fill = [&](const std::string& input) { return pre + input + post; };
    JV wi = JV::arr();
    for (const JV* x : items) {
        if (x->is_num() || x->is_arr()) { respond_error(fd, 400, "token-id inputs are not supported: send text (OpenAI tokenizer ids mean nothing to " + M.name + ")"); return; }
        if (x->is_str()) { wi.push(JV::str(fill(x->s.empty() ? "NULL" : x->s))); continue; }
        if (!x->is_obj()) { respond_error(fd, 400, "each input must be a string or an {\"text\", \"image\"} object"); return; }
        const JV& t = (*x)["text"];
        const JV& im = (*x)["image"];
        if (!t.is_null() && !t.is_str()) { respond_error(fd, 400, "input \"text\" must be a string"); return; }
        std::vector<std::string> imgs;
        for (const JV* e : im.is_arr() ? [&] { std::vector<const JV*> v; for (const JV& y : im.a) v.push_back(&y); return v; }()
                                       : std::vector<const JV*>{im.is_null() ? nullptr : &im}) {
            if (!e) continue;
            if (!e->is_str() || e->s.empty()) { respond_error(fd, 400, "input \"image\" must be a data URL or base64 (or a list of them)"); return; }
            // always a data: URL to the worker, which would fetch an http(s) URL itself
            std::string s = e->s;
            if (s.compare(0, 5, "data:") == 0) {
                if (s.compare(0, 11, "data:image/") != 0 || s.find(";base64,") == std::string::npos) { respond_error(fd, 400, "image data URLs must be data:image/...;base64,"); return; }
            } else {
                const bool b64 = s.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=\r\n") == std::string::npos;
                if (!b64) { respond_error(fd, 400, "input \"image\" must be a data URL or base64 (image URLs are not fetched)"); return; }
                s = "data:image/png;base64," + s;   // the type is not read: the worker sniffs the bytes
            }
            imgs.push_back(std::move(s));
        }
        const std::string text = t.str_or("");
        if (imgs.empty()) { wi.push(JV::str(fill(text.empty() ? "NULL" : text))); continue; }
        // the worker's OpenAI content form: it puts its own media marker where each image part is
        JV parts = JV::arr();
        auto part = [&](const std::string& s) { JV p = JV::obj(); p.set("type", JV::str("text")); p.set("text", JV::str(s)); parts.push(p); };
        part(pre);
        for (auto& s : imgs) {
            JV u = JV::obj(), p = JV::obj();
            u.set("url", JV::str(std::move(s)));
            p.set("type", JV::str("image_url")); p.set("image_url", u);
            parts.push(p);
        }
        part(text + post);
        JV o = JV::obj();
        o.set("content", parts);
        wi.push(o);
    }
    JV wreq = JV::obj();
    wreq.set("input", wi);
    wreq.set("encoding_format", JV::str("float"));
    HttpResp resp;
    bool called = false;
    const double t0 = now_s();
    if (!with_model(fd, m, [&](int port) { called = call_worker(port, "POST", "/v1/embeddings", "application/json", wreq.dump(), resp, fd); })) return;
    if (!called) {
        logf("embed: %zu input%s aborted/unavailable after %.1f s", items.size(), items.size() == 1 ? "" : "s", now_s() - t0);
        respond_error(fd, 503, "embedding worker unavailable", "server_error");
        return;
    }
    if (resp.status != 200) {
        logf("embed: %zu input%s -> HTTP %d in %.1f s: %s", items.size(), items.size() == 1 ? "" : "s", resp.status, now_s() - t0, resp.body.substr(0, 160).c_str());
        respond(fd, resp.status, resp.body, "application/json");
        return;
    }
    JV wr;
    try { wr = JV::parse(resp.body); } catch (...) { respond_error(fd, 500, "embedding worker: bad response", "server_error"); return; }
    if (wr["data"].a.size() != items.size()) { respond_error(fd, 500, "embedding worker: wrong number of embeddings", "server_error"); return; }
    std::string out = "{\"object\":\"list\",\"model\":" + JV::str(M.name).dump() + ",\"data\":[";
    std::vector<float> v;
    for (size_t i = 0; i < items.size(); ++i) {
        const JV& d = wr["data"].a[i];
        const JV& e = d["embedding"];
        v.clear();
        for (const JV& x : e.a) v.push_back((float) x.as_num());
        if (v.empty()) { respond_error(fd, 500, "embedding worker: empty embedding", "server_error"); return; }
        if (dims > 0) {
            if (dims > (long long) v.size()) { respond_error(fd, 400, "dimensions must be at most " + std::to_string(v.size())); return; }
            v.resize((size_t) dims);
            double ss = 0;
            for (float x : v) ss += (double) x * x;
            const float k = ss > 0 ? (float) (1.0 / std::sqrt(ss)) : 0.f;
            for (float& x : v) x *= k;
        }
        const long long idx = d["index"].kind == JV::Int ? d["index"].i : (long long) i;
        out += (i ? ",{" : "{");
        out += "\"object\":\"embedding\",\"index\":" + std::to_string(idx) + ",\"embedding\":";
        if (enc == "base64") {
            out += "\"" + base64_encode(std::string((const char*) v.data(), v.size() * sizeof(float))) + "\"";
        } else {
            out += "[";
            char b[32];
            for (size_t k = 0; k < v.size(); ++k) { std::snprintf(b, sizeof b, k ? ",%.9g" : "%.9g", v[k]); out += b; }
            out += "]";
        }
        out += "}";
    }
    const long long pt = wr["usage"]["prompt_tokens"].as_int(0);
    out += "],\"usage\":{\"prompt_tokens\":" + std::to_string(pt) + ",\"total_tokens\":" + std::to_string(pt) + "}}";
    logf("embed: %zu input%s, %lld tok in %.2f s (%.1f t/s)", items.size(), items.size() == 1 ? "" : "s", pt, now_s() - t0,
         pt / std::max(1e-6, now_s() - t0));
    respond(fd, 200, out);
}

// ---------------------------------------------------------------- video: OpenAI videos API over sd-server's async jobs
struct Video {
    std::string id, model, prompt, size, status = "queued", error, file, mime;
    int seconds = 4, progress = 0;
    long long created = 0, completed = 0;
    JV req;                     // the sd-server vid_gen request
};
std::mutex g_vmu;
std::map<std::string, std::shared_ptr<Video>> g_videos;
JV video_json(const Video& v) {
    JV o = JV::obj();
    o.set("id", JV::str(v.id)); o.set("object", JV::str("video")); o.set("model", JV::str(v.model));
    o.set("status", JV::str(v.status)); o.set("progress", JV::num(v.progress));
    o.set("created_at", JV::num(v.created)); o.set("size", JV::str(v.size)); o.set("seconds", JV::str(std::to_string(v.seconds)));
    o.set("prompt", JV::str(v.prompt));
    if (v.completed) o.set("completed_at", JV::num(v.completed));
    if (!v.error.empty()) { JV e = JV::obj(); e.set("message", JV::str(v.error)); o.set("error", e); }
    return o;
}
// a fragmented MP4 (what sd-server writes into memory) -> a standard one with its index first (+faststart), which
// every player and phone takes; stream copy with the system ffmpeg, the file kept as is when that fails
void mp4_faststart(const std::string& f) {
    const std::string tmp = f + ".tmp.mp4";
    const char* argv[] = {"ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", f.c_str(), "-c", "copy", "-movflags", "+faststart", tmp.c_str(), nullptr};
    pid_t pid = 0;
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_addopen(&fa, 0, "/dev/null", O_RDONLY, 0);
    const int rc = posix_spawnp(&pid, "ffmpeg", &fa, nullptr, const_cast<char* const*>(argv), environ);
    posix_spawn_file_actions_destroy(&fa);
    int st = 0;
    if (rc == 0 && ::waitpid(pid, &st, 0) == pid && WIFEXITED(st) && WEXITSTATUS(st) == 0) std::rename(tmp.c_str(), f.c_str());
    else { std::remove(tmp.c_str()); logf("video: ffmpeg remux of %s failed; kept the fragmented MP4", f.c_str()); }
}
void video_run(std::shared_ptr<Video> v, int m) {
    Daemon& D = *g_d;
    auto set = [&](const char* st, const std::string& err = "") { std::lock_guard<std::mutex> lk(g_vmu); v->status = st; v->error = err; };
    auto j = std::make_shared<Job>();
    j->model = m; j->t = now_s();
    if (!D.acquire(j)) { set("failed", j->error.empty() ? "daemon stopping" : j->error); return; }
    set("in_progress");
    const int port = j->port;
    HttpResp resp;
    std::string job;
    if (!call_worker(port, "POST", "/sdcpp/v1/vid_gen", "application/json", v->req.dump(), resp) || resp.status / 100 != 2) {
        set("failed", "video worker: " + (resp.body.empty() ? std::string("unavailable") : resp.body.substr(0, 400)));
        D.release(j);
        return;
    }
    try { job = JV::parse(resp.body)["id"].str_or(""); } catch (...) {}
    for (;;) {
        std::this_thread::sleep_for(std::chrono::seconds(2));
        HttpResp st;
        if (!call_worker(port, "GET", "/sdcpp/v1/jobs/" + job, "", "", st)) { set("failed", "video worker exited"); break; }
        JV js;
        try { js = JV::parse(st.body); } catch (...) { continue; }
        const std::string s = js["status"].str_or("");
        const JV& pr = js["progress"];
        if (pr["total"].kind == JV::Int && pr["total"].i > 0 && pr["completed"].kind == JV::Int) {
            std::lock_guard<std::mutex> lk(g_vmu);
            v->progress = (int) std::min<long long>(99, pr["completed"].i * 100 / pr["total"].i);
        }
        if (s == "completed") {
            std::vector<uint8_t> bytes;
            const JV& res = js["result"];
            base64_decode_into(res["b64_json"].str_or(""), bytes);
            const std::string ext = res["output_format"].str_or("webm");
            const std::string dir = D.cfg.cache_dir + "/videos";
            ::mkdir(dir.c_str(), 0755);
            const std::string f = dir + "/" + v->id + "." + ext;
            std::ofstream(f, std::ios::binary).write((const char*) bytes.data(), (std::streamsize) bytes.size());
            if (ext == "mp4" && !bytes.empty()) mp4_faststart(f);
            std::lock_guard<std::mutex> lk(g_vmu);
            v->file = f; v->mime = res["mime_type"].str_or("video/" + ext); v->progress = 100;
            v->status = bytes.empty() ? "failed" : "completed";
            if (bytes.empty()) v->error = "the worker returned no video";
            v->completed = (long long) std::time(nullptr);
            break;
        }
        if (s == "failed" || s == "cancelled") { set("failed", js["error"]["message"].str_or(s)); break; }
    }
    D.release(j);
}
void handle_video_create(int fd, const HttpReq& r) {
    Daemon& D = *g_d;
    const std::string& ct = hdr(r, "content-type");
    std::map<std::string, std::string> f;   // prompt, model, seconds, size, input_reference (data URL / base64)
    JV rq = JV::obj();                      // the generation settings (gen_overrides)
    if (ct.find("multipart/") != std::string::npos) {
        std::vector<FormPart> parts;
        if (!parse_form(ct, r.body, parts)) { respond_error(fd, 400, "bad multipart body"); return; }
        for (const FormPart& fp : parts) {
            if (fp.name == "input_reference") f[fp.name] = "data:" + (fp.ctype.empty() ? std::string("image/png") : fp.ctype) + ";base64," + base64_encode(fp.data);
            else { f[fp.name] = fp.data; rq.set(fp.name, JV::str(fp.data)); }
        }
    } else {
        try {
            JV j = JV::parse(r.body);
            for (const char* k : {"prompt", "model", "size", "input_reference"}) if (j[k].is_str()) f[k] = j[k].s;
            if (j["seconds"].is_str()) f["seconds"] = j["seconds"].s;
            else if (j["seconds"].kind == JV::Int) f["seconds"] = std::to_string(j["seconds"].i);
            if (j["input_reference"].is_obj() && j["input_reference"]["image_url"].is_str()) f["input_reference"] = j["input_reference"]["image_url"].s;
            rq = j;
        } catch (const std::exception& e) { respond_error(fd, 400, std::string("bad JSON: ") + e.what()); return; }
    }
    if (f["prompt"].empty()) { respond_error(fd, 400, "\"prompt\" is required"); return; }
    JV over;
    {
        std::string err;
        if (!gen_overrides(rq, over, err)) { respond_error(fd, 400, err); return; }
    }
    const int m = D.resolve_kind(f["model"], "video");
    if (m < 0) { respond_error(fd, 404, "no video model is configured"); return; }
    const Model& M = D.cfg.models[m];
    const JV& df = M.defaults;
    auto dint = [&](const char* k, long long d) { return df[k].kind == JV::Int ? df[k].i : d; };
    auto dnum = [&](const char* k, double d) { return df[k].kind == JV::Int ? (double) df[k].i : df[k].kind == JV::Float ? df[k].f : d; };
    auto v = std::make_shared<Video>();
    v->id = "video_" + rand_hex(24);
    v->model = M.name; v->prompt = f["prompt"]; v->created = (long long) std::time(nullptr);
    v->size = f["size"].empty() ? df["size"].str_or("832x480") : f["size"];
    int w = 0, h = 0;
    if (std::sscanf(v->size.c_str(), "%dx%d", &w, &h) != 2 || w < 64 || h < 64 || w > 1920 || h > 1920) { respond_error(fd, 400, "size must be WIDTHxHEIGHT"); return; }
    w = w / 32 * 32; h = h / 32 * 32;
    v->size = std::to_string(w) + "x" + std::to_string(h);
    v->seconds = f["seconds"].empty() ? (int) dint("seconds", 4) : std::max(1, std::min(20, std::atoi(f["seconds"].c_str())));
    const int fps = (int) dint("fps", 16);
    // frame counts the video VAE takes: offset + k * step (Wan: 1 + 4k, MiniMax-H3: 5 + 17k), rounded up
    const int fstep = (int) std::max<long long>(1, dint("frame_step", 4)), foff = (int) dint("frame_offset", 1);
    const int want = v->seconds * fps;
    const int frames = foff + (std::max(0, want - foff) + fstep - 1) / fstep * fstep;
    JV q = JV::obj();
    q.set("prompt", JV::str(v->prompt));
    q.set("negative_prompt", JV::str(df["negative_prompt"].str_or("")));
    q.set("width", JV::num(w)); q.set("height", JV::num(h));
    q.set("video_frames", JV::num(frames)); q.set("fps", JV::num(fps));
    q.set("seed", JV::num(-1));
    // sampling: what the model's defaults set; the rest is the worker's own default
    JV sp = JV::obj(), g = JV::obj();
    if (df["steps"].kind == JV::Int) sp.set("sample_steps", JV::num(df["steps"].i));
    if (df["flow_shift"].kind != JV::Null) sp.set("flow_shift", JV::real(dnum("flow_shift", 0)));
    if (df["sample_method"].is_str()) sp.set("sample_method", JV::str(df["sample_method"].s));
    if (df["cfg"].kind != JV::Null) { g.set("txt_cfg", JV::real(dnum("cfg", 1.0))); sp.set("guidance", g); }
    q.set("sample_params", sp);
    if (!f["input_reference"].empty()) q.set("init_image", JV::str(f["input_reference"]));
    q.set("output_format", JV::str(df["output_format"].str_or("webm")));
    merge_into(q, over);   // the request's settings over the model's defaults (and the worker's)
    v->req = q;
    {
        std::lock_guard<std::mutex> lk(g_vmu);
        g_videos[v->id] = v;
    }
    std::thread(video_run, v, m).detach();
    std::lock_guard<std::mutex> lk(g_vmu);
    respond(fd, 200, video_json(*v).dump());
}
void handle_video_get(int fd, const HttpReq& r) {
    // /v1/videos/{id}[/content]
    std::string rest = r.path.substr(std::strlen("/v1/videos/"));
    const bool content = rest.size() > 8 && rest.compare(rest.size() - 8, 8, "/content") == 0;
    if (content) rest.resize(rest.size() - 8);
    std::shared_ptr<Video> v;
    {
        std::lock_guard<std::mutex> lk(g_vmu);
        auto it = g_videos.find(rest);
        if (it != g_videos.end()) v = it->second;
    }
    if (!v) { respond_error(fd, 404, "no such video: " + rest); return; }
    if (!content) { std::lock_guard<std::mutex> lk(g_vmu); respond(fd, 200, video_json(*v).dump()); return; }
    std::string file, mime, status;
    { std::lock_guard<std::mutex> lk(g_vmu); file = v->file; mime = v->mime; status = v->status; }
    if (status != "completed") { respond_error(fd, 400, "the video is " + status); return; }
    std::ifstream in(file, std::ios::binary);
    std::stringstream ss; ss << in.rdbuf();
    respond(fd, 200, ss.str(), mime.c_str());
}

void handle_conn(int fd) {
    HttpReq r;
    if (!read_request(fd, r)) { ::close(fd); return; }
    Daemon& D = *g_d;
    if (r.method == "OPTIONS") {
        send_all(fd, std::string("HTTP/1.1 204 No Content\r\n") + kCors + "Content-Length: 0\r\nConnection: close\r\n\r\n");
    } else if (r.method == "GET" && (r.path == "/health" || r.path == "/v1/health")) {
        respond(fd, 200, "{\"status\":\"ok\"}");
    } else if (r.method == "GET" && r.path == "/v1/models") {
        respond(fd, 200, D.models_json().dump());
    } else if (r.method == "GET" && r.path == "/v1/daemon/models") {
        respond(fd, 200, D.models_json(true).dump());
    } else if (r.method == "GET" && r.path == "/v1/daemon/status") {
        respond(fd, 200, D.status().dump());
    } else if (r.method == "POST" && (r.path == "/v1/chat/completions" || r.path == "/v1/completions" || r.path == "/v1/responses" ||
                                      r.path == "/v1/daemon/load")) {
        std::string name;
        try { name = JV::parse(r.body)["model"].str_or(""); } catch (const std::exception& e) { respond_error(fd, 400, std::string("bad JSON: ") + e.what()); ::close(fd); return; }
        int m = name.empty() ? -1 : D.resolve(name);
        if (r.path == "/v1/daemon/load" && m >= 0 && D.cfg.models[m].resident) { respond_error(fd, 400, name + " is resident (always loaded)"); ::close(fd); return; }
        if (r.path != "/v1/daemon/load" && m >= 0 && D.cfg.models[m].kind != "llm") { respond_error(fd, 400, name + " is not a chat model"); ::close(fd); return; }
        if (m < 0) {
            if (r.path == "/v1/daemon/load") { respond_error(fd, 404, "unknown model: " + name); ::close(fd); return; }
            std::lock_guard<std::mutex> lk(D.mu);
            m = D.default_model();   // unknown names go to the loaded (or default) chat model
        }
        if (r.path == "/v1/daemon/load") {
            D.request_switch(m);
            respond(fd, 200, D.status().dump());
        } else {
            HttpReq rv;   // a variant's request: its default fields added
            const Variant* v = name.empty() ? nullptr : D.variant(name);
            if (v) {
                JV b = JV::parse(r.body);
                for (const auto& kv : v->request.o) if (!b.get(kv.first)) b.set(kv.first, kv.second);
                rv = r; rv.body = b.dump();
            }
            auto j = std::make_shared<Job>();
            j->model = m; j->cfd = fd; j->t = now_s();
            if (!D.acquire(j)) { if (!j->aborted) respond_error(fd, 503, j->error.empty() ? "daemon stopping" : j->error, "server_error"); }
            else { proxy(fd, j->port, v ? rv : r); D.release(j); }
        }
    } else if (r.method == "POST" && (r.path == "/v1/images/generations" || r.path == "/v1/images/edits")) {
        handle_images(fd, r);
    } else if (r.method == "POST" && (r.path == "/v1/audio/transcriptions" || r.path == "/v1/audio/translations")) {
        handle_stt(fd, r);
    } else if (r.method == "POST" && r.path == "/v1/audio/speech") {
        handle_tts(fd, r);
    } else if (r.method == "POST" && (r.path == "/v1/embeddings" || r.path == "/embeddings")) {
        handle_embeddings(fd, r);
    } else if (r.path == "/v1/audio/voices" || r.path.compare(0, 17, "/v1/audio/voices/") == 0) {
        handle_voices(fd, r);
    } else if (r.method == "POST" && r.path == "/v1/videos") {
        handle_video_create(fd, r);
    } else if (r.method == "GET" && r.path.compare(0, 11, "/v1/videos/") == 0) {
        handle_video_get(fd, r);
    } else {
        respond_error(fd, 404, "not found: " + r.method + " " + r.path);
    }
    ::close(fd);
}

// ---------------------------------------------------------------- terminal media commands
// image / video / say / transcribe typed in the daemon's terminal: requests to the daemon's own API (so they queue and
// switch models like any client's), results saved under <cache_dir>/out/
bool self_call(const std::string& method, const std::string& path, const std::string& ctype, const std::string& body, HttpResp& out) {
    const Config& c = g_d->cfg;
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return false;
    sockaddr_in a{};
    a.sin_family = AF_INET; a.sin_port = htons((uint16_t) c.port);
    if (c.host == "0.0.0.0" || inet_pton(AF_INET, c.host.c_str(), &a.sin_addr) != 1) inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    if (::connect(fd, (sockaddr*) &a, sizeof a) != 0) { ::close(fd); return false; }
    const bool ok = http_exchange(fd, method, path, ctype, body, out);
    ::close(fd);
    return ok;
}
std::string out_path(const char* stem, const char* ext) {
    const std::string dir = g_d->cfg.cache_dir + "/out";
    ::mkdir(g_d->cfg.cache_dir.c_str(), 0755);
    ::mkdir(dir.c_str(), 0755);
    char ts[32];
    const std::time_t t = std::time(nullptr);
    std::strftime(ts, sizeof ts, "%Y%m%d-%H%M%S", std::localtime(&t));
    return dir + "/" + stem + "-" + ts + "-" + rand_hex(4) + "." + ext;
}
bool save_file(const std::string& f, const void* d, size_t n) {
    std::ofstream o(f, std::ios::binary);
    o.write((const char*) d, (std::streamsize) n);
    return (bool) o;
}
std::string err_text(const HttpResp& r) {
    try { const JV j = JV::parse(r.body); if (j["error"]["message"].is_str()) return j["error"]["message"].s; if (j["error"].is_str()) return j["error"].s; } catch (...) {}
    return "HTTP " + std::to_string(r.status) + " " + r.body.substr(0, 200);
}
// split "words key=value ...": leading model name of `kind`, key=value options, the rest is the text
struct TermArgs { std::string model, text; std::map<std::string, std::string> opt; };
TermArgs term_args(const std::string& rest, const char* kind, const std::vector<std::string>& keys) {
    TermArgs t;
    std::istringstream is(rest);
    std::string w;
    bool first = true;
    while (is >> w) {
        const size_t eq = w.find('=');
        if (eq != std::string::npos && std::find(keys.begin(), keys.end(), w.substr(0, eq)) != keys.end()) { t.opt[w.substr(0, eq)] = w.substr(eq + 1); continue; }
        if (first && t.text.empty()) {
            first = false;
            const int m = g_d->resolve(w);
            if (m >= 0 && g_d->cfg.models[m].kind == kind) { t.model = g_d->cfg.models[m].name; continue; }
        }
        t.text += (t.text.empty() ? "" : " ") + w;
    }
    return t;
}
void term_media(const std::string& cmd, const std::string& rest) {
    const double t0 = now_s();
    if (cmd == "image") {
        TermArgs a = term_args(rest, "image", {"size", "n"});
        if (a.text.empty()) { logf("usage: image [MODEL] [size=WxH] PROMPT"); return; }
        JV j = JV::obj();
        j.set("model", JV::str(a.model)); j.set("prompt", JV::str(a.text));
        j.set("size", JV::str(a.opt.count("size") ? a.opt["size"] : "1024x1024"));
        j.set("n", JV::num(a.opt.count("n") ? std::atoi(a.opt["n"].c_str()) : 1));
        logf("image: queued (%s)", a.model.empty() ? "default model" : a.model.c_str());
        HttpResp r;
        if (!self_call("POST", "/v1/images/generations", "application/json", j.dump(), r) || r.status != 200) { logf("image: failed: %s", err_text(r).c_str()); return; }
        try {
            const JV o = JV::parse(r.body);
            const std::string ext = o["output_format"].str_or("png");
            for (const JV& d : o["data"].a) {
                std::vector<uint8_t> b;
                base64_decode_into(d["b64_json"].str_or(""), b);
                const std::string f = out_path("image", ext.c_str());
                if (save_file(f, b.data(), b.size())) logf("image: %s (%.0f s)", f.c_str(), now_s() - t0);
            }
        } catch (const std::exception& e) { logf("image: bad response: %s", e.what()); }
    } else if (cmd == "video") {
        TermArgs a = term_args(rest, "video", {"size", "seconds"});
        if (a.text.empty()) { logf("usage: video [MODEL] [seconds=N] [size=WxH] PROMPT"); return; }
        JV j = JV::obj();
        j.set("model", JV::str(a.model)); j.set("prompt", JV::str(a.text));
        if (a.opt.count("size")) j.set("size", JV::str(a.opt["size"]));
        if (a.opt.count("seconds")) j.set("seconds", JV::str(a.opt["seconds"]));
        HttpResp r;
        if (!self_call("POST", "/v1/videos", "application/json", j.dump(), r) || r.status != 200) { logf("video: failed: %s", err_text(r).c_str()); return; }
        std::string id;
        try { const JV o = JV::parse(r.body); id = o["id"].str_or(""); logf("video: %s queued (%s, %s s)", id.c_str(), o["size"].str_or("").c_str(), o["seconds"].str_or("").c_str()); } catch (...) {}
        if (id.empty()) { logf("video: bad response"); return; }
        int last = -1;
        std::string st;
        for (;;) {
            std::this_thread::sleep_for(std::chrono::seconds(5));
            HttpResp q;
            if (!self_call("GET", "/v1/videos/" + id, "", "", q) || q.status != 200) { logf("video: %s lost", id.c_str()); return; }
            JV o;
            try { o = JV::parse(q.body); } catch (...) { continue; }
            st = o["status"].str_or("");
            const int pr = (int) o["progress"].i;
            if (st == "in_progress" && pr / 25 != last / 25) { logf("video: %s %d%%", id.c_str(), pr); last = pr; }
            if (st == "failed") { logf("video: %s failed: %s", id.c_str(), o["error"]["message"].str_or("").c_str()); return; }
            if (st == "completed") break;
        }
        HttpResp c;
        if (!self_call("GET", "/v1/videos/" + id + "/content", "", "", c) || c.status != 200) { logf("video: download failed: %s", err_text(c).c_str()); return; }
        const std::string ct = c.headers.count("content-type") ? c.headers["content-type"] : "video/webm";
        const std::string f = out_path("video", ct.find("mp4") != std::string::npos ? "mp4" : (ct.find("avi") != std::string::npos || ct.find("msvideo") != std::string::npos) ? "avi" : ct.find("webp") != std::string::npos ? "webp" : "webm");
        if (save_file(f, c.body.data(), c.body.size())) logf("video: %s (%.0f s)", f.c_str(), now_s() - t0);
    } else if (cmd == "say") {
        TermArgs a = term_args(rest, "tts", {"voice", "format"});
        if (a.text.empty()) { logf("usage: say [MODEL] [voice=NAME] [format=mp3|opus|wav] TEXT"); return; }
        const std::string fmt = a.opt.count("format") ? a.opt["format"] : "mp3";
        JV j = JV::obj();
        j.set("model", JV::str(a.model)); j.set("input", JV::str(a.text)); j.set("response_format", JV::str(fmt));
        if (a.opt.count("voice")) j.set("voice", JV::str(a.opt["voice"]));
        HttpResp r;
        if (!self_call("POST", "/v1/audio/speech", "application/json", j.dump(), r) || r.status != 200) { logf("say: failed: %s", err_text(r).c_str()); return; }
        const std::string f = out_path("speech", fmt == "opus" ? "ogg" : fmt.c_str());
        if (save_file(f, r.body.data(), r.body.size())) logf("say: %s (%.1f s)", f.c_str(), now_s() - t0);
    } else if (cmd == "transcribe") {
        TermArgs a = term_args(rest, "stt", {});
        if (a.text.empty()) { logf("usage: transcribe [MODEL] FILE"); return; }
        std::ifstream in(a.text, std::ios::binary);
        if (!in) { logf("transcribe: cannot read %s", a.text.c_str()); return; }
        std::stringstream ss; ss << in.rdbuf();
        std::vector<FormPart> parts;
        parts.push_back({"model", "", "", a.model});
        parts.push_back({"file", a.text.substr(a.text.find_last_of('/') + 1), "application/octet-stream", ss.str()});
        const std::string bnd = "duet" + rand_hex(24);
        HttpResp r;
        if (!self_call("POST", "/v1/audio/transcriptions", "multipart/form-data; boundary=" + bnd, build_form(bnd, parts), r) || r.status != 200) { logf("transcribe: failed: %s", err_text(r).c_str()); return; }
        try { logf("transcribe (%.1f s): %s", now_s() - t0, JV::parse(r.body)["text"].str_or("").c_str()); } catch (...) { logf("transcribe: %s", r.body.c_str()); }
    }
}

bool load_config(const std::string& path, Config& c, std::string& err) {
    std::ifstream f(path);
    if (!f) { err = "cannot read " + path; return false; }
    std::stringstream ss; ss << f.rdbuf();
    JV j;
    try { j = JV::parse(ss.str()); } catch (const std::exception& e) { err = path + ": " + e.what(); return false; }
    c.host = j["host"].str_or(c.host);
    if (j["port"].kind == JV::Int) c.port = (int) j["port"].i;
    c.server = j["server"].str_or(c.server);
    c.cache_dir = j["cache_dir"].str_or(c.cache_dir);
    if (j["worker_port"].kind == JV::Int) c.worker_port = (int) j["worker_port"].i;
    c.def = j["default"].str_or("");
    for (const char* k : {"switch_idle", "load_timeout"}) {
        const JV& v = j[k];
        double x = v.kind == JV::Int ? (double) v.i : v.kind == JV::Float ? v.f : -1;
        if (x >= 0) (std::string(k) == "switch_idle" ? c.switch_idle : c.load_timeout) = x;
    }
    if (j["defaults"].is_obj()) for (const auto& kv : j["defaults"].o) c.defaults[kv.first] = kv.second.str_or("");
    int next_port = c.worker_port + kGpuPorts;   // resident workers after the GPU worker's ports
    for (const JV& m : j["models"].a) {
        if (m.get("variant_of")) {
            Variant V;
            V.name = m["name"].str_or(""); V.base = m["variant_of"].str_or(""); V.request = m["request"];
            for (const JV& a : m["aliases"].a) V.aliases.push_back(a.str_or(""));
            if (V.name.empty() || V.base.empty()) { err = "variant entries need \"name\" and \"variant_of\""; return false; }
            if (!V.request.is_obj()) { err = V.name + ": a variant needs \"request\" (an object of request fields)"; return false; }
            c.variants.push_back(V);
            continue;
        }
        Model M;
        M.name = m["name"].str_or("");
        M.cwd = m["cwd"].str_or("");
        M.kind = m["kind"].str_or("llm");
        M.exec = m["exec"].str_or("");
        M.health = m["health"].str_or(M.health);
        M.resident = m["resident"].truthy();
        M.edits = m["edits"].truthy();
        M.prompt = m["prompt"].str_or("{input}");
        M.instruction = m["instruction"].str_or("");
        if (m["min_dimensions"].kind == JV::Int) M.min_dims = (int) std::max(1LL, m["min_dimensions"].i);
        for (const JV& a : m["aliases"].a) M.aliases.push_back(a.str_or(""));
        for (const JV& a : m["co_resident"].a) M.co_resident.push_back(a.str_or(""));
        for (const JV& a : m["args"].a) M.args.push_back(a.kind == JV::Int ? std::to_string(a.i) : a.str_or(""));
        if (m["formats"].is_arr()) { M.formats.clear(); for (const JV& a : m["formats"].a) M.formats.push_back(a.str_or("")); }
        if (m["env"].is_obj()) for (const auto& kv : m["env"].o) M.env.push_back({kv.first, kv.second.str_or("")});
        M.defaults = m["defaults"];
        for (size_t i = 0; i + 1 < M.args.size(); ++i)
            if (M.args[i] == "--ctx" || M.args[i] == "-c" || M.args[i] == "--ctx-size") M.ctx = std::atoi(M.args[i + 1].c_str());
        if (M.name.empty() || M.args.empty()) { err = "model entries need \"name\" and \"args\""; return false; }
        if (M.kind != "llm" && M.exec.empty()) { err = M.name + ": a " + M.kind + " model needs \"exec\" (its worker program)"; return false; }
        if (M.kind != "llm" && M.kind != "image" && M.kind != "video" && M.kind != "stt" && M.kind != "tts" && M.kind != "embedding") { err = M.name + ": unknown kind " + M.kind; return false; }
        if (M.kind == "embedding" && M.prompt.find("{input}") == std::string::npos) { err = M.name + ": \"prompt\" needs {input}"; return false; }
        if (M.resident && M.kind == "llm") { err = M.name + ": LLM workers cannot be resident"; return false; }
        if (M.resident) M.port = next_port++;
        c.models.push_back(M);
    }
    if (c.models.empty()) { err = "no models configured"; return false; }
    for (const Model& M : c.models) {
        for (const std::string& cr : M.co_resident) {
            const Model* peer = nullptr;
            for (const Model& O : c.models) if (O.name == cr) peer = &O;
            if (!peer) { err = M.name + ": co_resident references unknown model " + cr; return false; }
            if (peer->resident) { err = M.name + ": co_resident model " + cr + " is already resident"; return false; }
        }
    }
    for (const Variant& V : c.variants) {   // of a chat model named by its name (not an alias or another variant)
        const Model* b = nullptr;
        for (const Model& M : c.models) if (M.name == V.base) b = &M;
        if (!b || b->kind != "llm") { err = V.name + ": variant_of must name a chat model (" + V.base + ")"; return false; }
        for (const Model& M : c.models) {
            bool dup = M.name == V.name;
            for (const auto& a : M.aliases) dup = dup || a == V.name;
            if (dup) { err = V.name + ": a variant cannot share a model's name"; return false; }
        }
    }
    // the server path and cache dir are relative to the config file's directory
    std::string dir = path.find('/') == std::string::npos ? "." : path.substr(0, path.find_last_of('/'));
    if (char* rp = ::realpath(dir.c_str(), nullptr)) { dir = rp; std::free(rp); }   // workers chdir before exec: absolute paths
    auto abs = [&](std::string& p) { if (!p.empty() && p[0] != '/') p = dir + "/" + p; };
    abs(c.server); abs(c.cache_dir);
    for (Model& M : c.models) { if (M.cwd.empty()) M.cwd = dir; else abs(M.cwd); abs(M.exec); }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::string cfg_path;
    std::string host_override, def_override; int port_override = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--config" && i + 1 < argc) cfg_path = argv[++i];
        else if (a == "--host" && i + 1 < argc) host_override = argv[++i];
        else if (a == "--port" && i + 1 < argc) port_override = std::atoi(argv[++i]);
        else if (a == "--default" && i + 1 < argc) def_override = argv[++i];
        else { std::fprintf(stderr, "usage: duet-daemon --config models.json [--host H] [--port P] [--default MODEL]\n"); return 1; }
    }
    if (cfg_path.empty()) { std::fprintf(stderr, "usage: duet-daemon --config models.json [--host H] [--port P]\n"); return 1; }
    // signals (Ctrl-C, kill, the tmux pane closing): blocked everywhere, handled by one thread (stops the worker, which
    // ends its request and saves its cache)
    sigset_t ss; sigemptyset(&ss); sigaddset(&ss, SIGTERM); sigaddset(&ss, SIGINT); sigaddset(&ss, SIGHUP);
    pthread_sigmask(SIG_BLOCK, &ss, nullptr);
    signal(SIGPIPE, SIG_IGN);

    g_d = new Daemon();
    std::string err;
    if (!load_config(cfg_path, g_d->cfg, err)) { std::fprintf(stderr, "config: %s\n", err.c_str()); return 1; }
    Config& c = g_d->cfg;
    if (!host_override.empty()) c.host = host_override;
    if (port_override) c.port = port_override;
    if (!def_override.empty()) {
        if (g_d->resolve(def_override) < 0) { std::fprintf(stderr, "unknown model %s\n", def_override.c_str()); return 1; }
        c.def = def_override;
    }
    ::mkdir(c.cache_dir.c_str(), 0755);
    if (::access(c.server.c_str(), X_OK) != 0) { std::fprintf(stderr, "worker binary not executable: %s\n", c.server.c_str()); return 1; }

    std::thread([ss] {
        int sig = 0;
        sigwait(&ss, &sig);
        logf("signal %d: shutting down", sig);
        g_d->shutdown();
        std::fflush(stderr);
        _exit(0);
    }).detach();
    std::thread([] { g_d->dispatch_loop(); }).detach();
    g_d->residents_start();   // CPU workers (speech) run next to the GPU worker from the start

    const int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t) c.port);
    if (inet_pton(AF_INET, c.host.c_str(), &addr.sin_addr) != 1) { std::fprintf(stderr, "bad host %s\n", c.host.c_str()); return 1; }
    if (::bind(srv, (sockaddr*) &addr, sizeof addr) != 0 || ::listen(srv, 64) != 0) { std::perror("bind/listen"); return 1; }
    std::string names;
    for (const Model& m : c.models) names += (names.empty() ? "" : ", ") + m.name;
    logf("listening on http://%s:%d (models: %s; workers on port %d; caches in %s)", c.host.c_str(), c.port, names.c_str(), c.worker_port,
         c.cache_dir.c_str());
    const int d = g_d->resolve(c.def);
    if (d >= 0) g_d->request_switch(d);   // preload the default model
    // terminal commands (stdin): load MODEL | unload | status | models | help
    std::thread([] {
        std::string line;
        char buf[1024];
        while (std::fgets(buf, sizeof buf, stdin)) {
            std::istringstream is(buf);
            std::string cmd, arg;
            is >> cmd >> arg;
            if (cmd.empty()) continue;
            Daemon& D = *g_d;
            if (cmd == "load" || cmd == "switch" || cmd == "use") {
                const int m = D.resolve(arg);
                if (m < 0) { logf("unknown model '%s' (type `models`)", arg.c_str()); continue; }
                logf("switching to %s after the running request", D.cfg.models[m].name.c_str());
                D.request_switch(m);
            } else if (cmd == "unload") {
                logf("unloading after the running request (GPUs free until the next request)");
                D.request_switch(Daemon::FORCE_UNLOAD);
            } else if (cmd == "status") {
                logf("%s", D.status().dump().c_str());
            } else if (cmd == "models") {
                for (const Model& M : D.cfg.models) {
                    std::string al, cr;
                    for (const auto& a : M.aliases) al += " " + a;
                    for (const auto& c : M.co_resident) cr += (cr.empty() ? "" : ", ") + c;
                    logf("  %s [%s%s%s]%s%s", M.name.c_str(), M.kind.c_str(), M.resident ? ", resident" : "",
                         cr.empty() ? "" : (", co-resident: " + cr).c_str(), al.empty() ? "" : " | aliases:", al.c_str());
                }
                for (const Variant& V : D.cfg.variants) {
                    std::string al;
                    for (const auto& a : V.aliases) al += " " + a;
                    logf("  %s [variant of %s: %s]%s%s", V.name.c_str(), V.base.c_str(), V.request.dump().c_str(), al.empty() ? "" : " | aliases:", al.c_str());
                }
            } else if (cmd == "image" || cmd == "video" || cmd == "say" || cmd == "transcribe") {
                std::string line(buf);
                while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
                const size_t sp = line.find(cmd);
                std::thread(term_media, cmd, line.substr(sp + cmd.size())).detach();
            } else {
                logf("commands: load MODEL | unload | status | models");
                logf("  image [MODEL] [size=WxH] PROMPT          -> cache/out/image-*.png");
                logf("  video [MODEL] [seconds=N] [size=WxH] PROMPT -> cache/out/video-*.webm");
                logf("  say [MODEL] [voice=NAME] [format=mp3|opus|wav] TEXT -> cache/out/speech-*");
                logf("  transcribe [MODEL] FILE                  (wav, mp3, flac, ogg opus)");
            }
        }
    }).detach();
    for (;;) {
        const int fd = ::accept(srv, nullptr, nullptr);
        if (fd < 0) continue;
        set_client_timeouts(fd, 15);
        std::thread(handle_conn, fd).detach();
    }
}
