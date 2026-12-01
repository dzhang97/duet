// http.h - minimal HTTP/1.1 helpers (one request per connection, Connection: close) shared by duet-server and duet-daemon.
#pragma once
#include <sys/socket.h>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>

#include "jsonv.h"

namespace duet {

// ---------------------------------------------------------------- HTTP
struct HttpReq { std::string method, path; std::map<std::string, std::string> headers; std::string body; };

inline bool send_all(int fd, const std::string& s) {
    size_t off = 0;
    while (off < s.size()) {
        const ssize_t n = ::send(fd, s.data() + off, s.size() - off, MSG_NOSIGNAL);
        if (n <= 0) return false;
        off += (size_t) n;
    }
    return true;
}
inline bool read_request(int fd, HttpReq& r) {
    std::string buf;
    char tmp[8192];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        const ssize_t n = ::recv(fd, tmp, sizeof tmp, 0);
        if (n <= 0) return false;
        buf.append(tmp, (size_t) n);
        hdr_end = buf.find("\r\n\r\n");
        if (buf.size() > (1u << 20) && hdr_end == std::string::npos) return false;
    }
    const std::string head = buf.substr(0, hdr_end);
    size_t p = head.find("\r\n");
    const std::string line = head.substr(0, p);
    const size_t s1 = line.find(' '), s2 = line.find(' ', s1 + 1);
    if (s1 == std::string::npos || s2 == std::string::npos) return false;
    r.method = line.substr(0, s1);
    r.path = line.substr(s1 + 1, s2 - s1 - 1);
    const size_t q = r.path.find('?');
    if (q != std::string::npos) r.path.resize(q);
    while (p != std::string::npos && p < head.size()) {
        const size_t e = head.find("\r\n", p + 2);
        const std::string h = head.substr(p + 2, (e == std::string::npos ? head.size() : e) - p - 2);
        const size_t c = h.find(':');
        if (c != std::string::npos) {
            std::string k = h.substr(0, c), v = h.substr(c + 1);
            for (auto& ch : k) ch = (char) std::tolower((unsigned char) ch);
            v.erase(0, v.find_first_not_of(' '));
            r.headers[k] = v;
        }
        p = e;
    }
    size_t clen = 0;
    if (r.headers.count("content-length")) clen = (size_t) std::strtoull(r.headers["content-length"].c_str(), nullptr, 10);
    if (clen > (256u << 20)) return false;
    r.body = buf.substr(hdr_end + 4);
    while (r.body.size() < clen) {
        const ssize_t n = ::recv(fd, tmp, sizeof tmp, 0);
        if (n <= 0) return false;
        r.body.append(tmp, (size_t) n);
    }
    r.body.resize(std::min(r.body.size(), clen));
    return true;
}
inline const char* status_text(int code) {
    switch (code) {
        case 200: return "OK"; case 400: return "Bad Request"; case 404: return "Not Found";
        case 413: return "Payload Too Large"; case 503: return "Service Unavailable"; case 204: return "No Content"; case 500: return "Internal Server Error"; default: return "Error";
    }
}
inline const char* kCors = "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
inline void respond(int fd, int code, const std::string& body, const char* ctype = "application/json") {
    std::string h = "HTTP/1.1 " + std::to_string(code) + " " + status_text(code) + "\r\nContent-Type: " + ctype +
                    "\r\nContent-Length: " + std::to_string(body.size()) + "\r\n" + kCors + "Connection: close\r\n\r\n";
    send_all(fd, h + body);
}
inline void respond_error(int fd, int code, const std::string& msg, const char* type = "invalid_request_error") {
    JV e = JV::obj(), o = JV::obj();
    o.set("message", JV::str(msg)); o.set("type", JV::str(type));
    e.set("error", o);
    respond(fd, code, e.dump());
}
struct Sse {
    int fd;
    bool ok = true;
    void begin() {
        ok = send_all(fd, std::string("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n") + kCors +
                              "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n");
    }
    bool chunk(const std::string& data) {
        if (!ok) return false;
        char hex[16];
        std::snprintf(hex, sizeof hex, "%zx\r\n", data.size());
        ok = send_all(fd, std::string(hex) + data + "\r\n");
        return ok;
    }
    bool event(const std::string& json) { return chunk("data: " + json + "\n\n"); }
    void end() { if (ok) { chunk("data: [DONE]\n\n"); send_all(fd, "0\r\n\r\n"); } }
};


}  // namespace duet
