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
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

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

struct Model {
    std::string name, cwd;
    std::vector<std::string> aliases, args;
    int ctx = 0;
};

struct Config {
    std::string host = "0.0.0.0", server = "build/duet-server", cache_dir = "cache", def;
    int port = 8080, worker_port = 18080;
    double switch_idle = 20, load_timeout = 900;
    std::vector<Model> models;
};

// ---------------------------------------------------------------- worker process
struct Worker {
    int model = -1;
    pid_t pid = 0;
    bool alive() {
        if (pid <= 0) return false;
        int st = 0;
        if (::waitpid(pid, &st, WNOHANG) == pid) { pid = 0; return false; }
        return true;
    }
};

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
bool worker_healthy(int port) {
    const int fd = connect_local(port);
    if (fd < 0) return false;
    send_all(fd, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    timeval tv{2, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    std::string r; char b[1024];
    for (;;) { const ssize_t n = ::recv(fd, b, sizeof b, 0); if (n <= 0) break; r.append(b, (size_t) n); }
    ::close(fd);
    return r.size() > 12 && r.compare(0, 7, "HTTP/1.") == 0 && r.compare(8, 4, " 200") == 0;
}

// ---------------------------------------------------------------- scheduler
struct Job {
    int model;
    double t;
    bool granted = false, failed = false, done = false;
    std::string error;
};

class Daemon {
public:
    Config cfg;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::shared_ptr<Job>> queue;
    std::shared_ptr<Job> active;
    Worker w;
    int loading = -1;
    bool stopping = false;

    int resolve(const std::string& name) const {
        for (size_t i = 0; i < cfg.models.size(); ++i) {
            if (cfg.models[i].name == name) return (int) i;
            for (const auto& a : cfg.models[i].aliases) if (a == name) return (int) i;
        }
        return -1;
    }
    int default_model() const {
        if (w.model >= 0) return w.model;
        const int d = resolve(cfg.def);
        return d >= 0 ? d : 0;
    }
    std::string cache_path(int m) const { return cfg.cache_dir + "/" + cfg.models[m].name; }

    // ------------------------------------------------ worker lifecycle (dispatcher thread, mu not held)
    void stop_worker() {
        if (!w.alive()) { w = Worker{}; return; }
        logf("stopping %s (saving its prompt cache)", cfg.models[w.model].name.c_str());
        const double t0 = now_s();
        ::kill(w.pid, SIGTERM);
        int st = 0;
        while (now_s() - t0 < 300) {
            if (::waitpid(w.pid, &st, WNOHANG) == w.pid) { w = Worker{}; logf("stopped in %.1f s", now_s() - t0); return; }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        logf("worker did not exit; killing it");
        ::kill(w.pid, SIGKILL);
        ::waitpid(w.pid, &st, 0);
        w = Worker{};
    }
    bool start_worker(int m, std::string& err) {
        const Model& M = cfg.models[m];
        std::vector<std::string> argv = {cfg.server};
        argv.insert(argv.end(), M.args.begin(), M.args.end());
        for (const char* x : {"--host", "127.0.0.1"}) argv.push_back(x);
        argv.push_back("--port"); argv.push_back(std::to_string(cfg.worker_port));
        argv.push_back("--name"); argv.push_back(M.name);
        argv.push_back("--cache-dir"); argv.push_back(cache_path(m));
        // a worker left by an earlier daemon (killed: the worker saves its cache, then exits) still holds the GPUs
        const double tw = now_s();
        bool said = false;
        for (int fd; (fd = connect_local(cfg.worker_port)) >= 0;) {
            ::close(fd);
            if (!said) { logf("waiting for the previous worker on port %d to exit (saving its cache)", cfg.worker_port); said = true; }
            if (now_s() - tw > cfg.load_timeout) { err = "port " + std::to_string(cfg.worker_port) + " is still in use"; return false; }
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
        if (said) std::this_thread::sleep_for(std::chrono::seconds(1));   // its GPU memory is released as it exits
        logf("starting %s", M.name.c_str());
        const double t0 = now_s();
        const pid_t pid = ::fork();
        if (pid < 0) { err = "fork failed"; return false; }
        if (pid == 0) {
            ::prctl(PR_SET_PDEATHSIG, SIGTERM);   // the daemon dying stops (and saves) the worker
            sigset_t ss; sigemptyset(&ss); pthread_sigmask(SIG_SETMASK, &ss, nullptr);
            ::close_range(3, ~0u, 0);   // the daemon's sockets: a worker outliving the daemon must not hold its port
            if (!M.cwd.empty() && ::chdir(M.cwd.c_str()) != 0) _exit(127);
            std::vector<char*> av;
            for (auto& s : argv) av.push_back(const_cast<char*>(s.c_str()));
            av.push_back(nullptr);
            ::execv(av[0], av.data());
            std::perror("execv");
            _exit(127);
        }
        w.pid = pid; w.model = m;
        while (now_s() - t0 < cfg.load_timeout) {
            if (!w.alive()) { err = M.name + ": worker exited during load"; w = Worker{}; return false; }
            if (worker_healthy(cfg.worker_port)) { logf("%s ready (%.1f s)", M.name.c_str(), now_s() - t0); return true; }
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
        err = M.name + ": load timed out";
        stop_worker();
        return false;
    }

    // ------------------------------------------------ dispatcher
    int force = -1;              // forced switch: model index, FORCE_UNLOAD, or -1
    static constexpr int FORCE_UNLOAD = -2;
    double last_active = 0;      // end of the loaded model's last request (or its load)
    // switch to model m (mu held on entry and exit; released while the workers stop / start)
    bool switch_to(std::unique_lock<std::mutex>& lk, int m, std::string& err) {
        loading = m;
        lk.unlock();
        stop_worker();
        const bool ok = m < 0 || start_worker(m, err);
        lk.lock();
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
    void dispatch_loop() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv.wait(lk, [&] { return stopping || (!active && (force != -1 || !queue.empty())); });
            if (stopping) return;
            if (force != -1) {
                const int m = force == FORCE_UNLOAD ? -1 : force;
                force = -1;
                if (m != w.model || (m >= 0 && !w.alive())) {
                    std::string err;
                    if (!switch_to(lk, m, err)) { logf("%s", err.c_str()); fail_queued(m, err); }
                }
                continue;
            }
            const bool loaded = w.model >= 0 && w.alive();
            auto it = queue.end();
            if (loaded) it = std::find_if(queue.begin(), queue.end(), [&](const std::shared_ptr<Job>& j) { return j->model == w.model; });
            if (it == queue.end()) {
                // nothing for the loaded model: switch once it has been idle long enough
                const double idle = now_s() - last_active;
                if (loaded && idle < cfg.switch_idle) {
                    cv.wait_for(lk, std::chrono::duration<double>(cfg.switch_idle - idle));
                    continue;
                }
                it = queue.begin();
            }
            auto j = *it;
            queue.erase(it);
            active = j;
            if (j->model != w.model || !w.alive()) {
                std::string err;
                if (!switch_to(lk, j->model, err)) {
                    logf("%s", err.c_str());
                    j->failed = true; j->error = err; j->done = true; active.reset();
                    fail_queued(j->model, err);
                    continue;
                }
            }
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
    // client side: wait for the job's turn (true) or failure (false, error set)
    bool acquire(const std::shared_ptr<Job>& j) {
        std::unique_lock<std::mutex> lk(mu);
        queue.push_back(j);
        cv.notify_all();
        cv.wait(lk, [&] { return j->granted || j->failed || stopping; });
        return j->granted;
    }
    void release(const std::shared_ptr<Job>& j) {
        std::lock_guard<std::mutex> lk(mu);
        j->done = true;
        if (active == j) active.reset();
        cv.notify_all();
    }
    void shutdown() {
        { std::lock_guard<std::mutex> lk(mu); stopping = true; cv.notify_all(); }
        stop_worker();
    }

    JV status() {
        std::lock_guard<std::mutex> lk(mu);
        JV o = JV::obj();
        o.set("loaded", w.model >= 0 ? JV::str(cfg.models[w.model].name) : JV());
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
        return o;
    }
    JV models_json() const {
        JV d = JV::arr();
        for (const Model& m : cfg.models) {
            JV e = JV::obj();
            e.set("id", JV::str(m.name)); e.set("object", JV::str("model")); e.set("owned_by", JV::str("duet"));
            if (m.ctx > 0) { e.set("context_length", JV::num(m.ctx)); e.set("max_model_len", JV::num(m.ctx)); }
            d.push(e);
        }
        JV o = JV::obj();
        o.set("object", JV::str("list")); o.set("data", d);
        return o;
    }
};
Daemon* g_d = nullptr;

// forward one request to the worker and stream its response back
void proxy(int cfd, const HttpReq& r) {
    const int wfd = connect_local(g_d->cfg.worker_port);
    if (wfd < 0) { respond_error(cfd, 503, "model worker unavailable", "server_error"); return; }
    std::string req = r.method + " " + r.path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
                      std::to_string(r.body.size()) + "\r\nConnection: close\r\n\r\n" + r.body;
    if (!send_all(wfd, req)) { ::close(wfd); respond_error(cfd, 503, "model worker unavailable", "server_error"); return; }
    char buf[65536];
    for (;;) {
        const ssize_t n = ::recv(wfd, buf, sizeof buf, 0);
        if (n <= 0) break;
        if (!send_all(cfd, std::string(buf, (size_t) n))) break;   // client gone: closing the worker socket stops generation
    }
    ::close(wfd);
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
    } else if (r.method == "GET" && r.path == "/v1/daemon/status") {
        respond(fd, 200, D.status().dump());
    } else if (r.method == "POST" && (r.path == "/v1/chat/completions" || r.path == "/v1/completions" || r.path == "/v1/responses" ||
                                      r.path == "/v1/daemon/load")) {
        std::string name;
        try { name = JV::parse(r.body)["model"].str_or(""); } catch (const std::exception& e) { respond_error(fd, 400, std::string("bad JSON: ") + e.what()); ::close(fd); return; }
        int m = name.empty() ? -1 : D.resolve(name);
        if (m < 0) {
            if (r.path == "/v1/daemon/load") { respond_error(fd, 404, "unknown model: " + name); ::close(fd); return; }
            std::lock_guard<std::mutex> lk(D.mu);
            m = D.default_model();   // unknown names go to the loaded (or default) model
        }
        if (r.path == "/v1/daemon/load") {
            D.request_switch(m);
            respond(fd, 200, D.status().dump());
        } else {
            auto j = std::make_shared<Job>();
            j->model = m; j->t = now_s();
            if (!D.acquire(j)) respond_error(fd, 503, j->error.empty() ? "daemon stopping" : j->error, "server_error");
            else { proxy(fd, r); D.release(j); }
        }
    } else {
        respond_error(fd, 404, "not found: " + r.method + " " + r.path);
    }
    ::close(fd);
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
    for (const JV& m : j["models"].a) {
        Model M;
        M.name = m["name"].str_or("");
        M.cwd = m["cwd"].str_or("");
        for (const JV& a : m["aliases"].a) M.aliases.push_back(a.str_or(""));
        for (const JV& a : m["args"].a) M.args.push_back(a.kind == JV::Int ? std::to_string(a.i) : a.str_or(""));
        for (size_t i = 0; i + 1 < M.args.size(); ++i) if (M.args[i] == "--ctx") M.ctx = std::atoi(M.args[i + 1].c_str());
        if (M.name.empty() || M.args.empty()) { err = "model entries need \"name\" and \"args\""; return false; }
        c.models.push_back(M);
    }
    if (c.models.empty()) { err = "no models configured"; return false; }
    // the server path and cache dir are relative to the config file's directory
    const std::string dir = path.find('/') == std::string::npos ? "." : path.substr(0, path.find_last_of('/'));
    auto abs = [&](std::string& p) { if (!p.empty() && p[0] != '/') p = dir + "/" + p; };
    abs(c.server); abs(c.cache_dir);
    for (Model& M : c.models) { if (M.cwd.empty()) M.cwd = dir; else abs(M.cwd); }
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
                    std::string al;
                    for (const auto& a : M.aliases) al += " " + a;
                    logf("  %s%s%s (ctx %d)", M.name.c_str(), al.empty() ? "" : " | aliases:", al.c_str(), M.ctx);
                }
            } else {
                logf("commands: load MODEL | unload | status | models");
            }
        }
    }).detach();
    for (;;) {
        const int fd = ::accept(srv, nullptr, nullptr);
        if (fd < 0) continue;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        std::thread(handle_conn, fd).detach();
    }
}
