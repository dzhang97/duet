// http.h - minimal HTTP/1.1 helpers (one request per connection, Connection: close) shared by duet-server and duet-daemon.
#pragma once
#include <sys/socket.h>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>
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



// ---------------------------------------------------------------- client side (the daemon talking to its workers)
struct HttpResp { int status = 0; std::map<std::string, std::string> headers; std::string body; };
// one request to 127.0.0.1:port; reads the whole response (chunked bodies are joined). fd: a connected socket.
inline bool http_exchange(int fd, const std::string& method, const std::string& path, const std::string& ctype, const std::string& body,
                          HttpResp& out) {
    std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
    if (!ctype.empty()) req += "Content-Type: " + ctype + "\r\n";
    if (method != "GET" || !body.empty()) req += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    req += "\r\n" + body;
    if (!send_all(fd, req)) return false;
    std::string buf;
    char tmp[65536];
    for (;;) { const ssize_t n = ::recv(fd, tmp, sizeof tmp, 0); if (n <= 0) break; buf.append(tmp, (size_t) n); }
    const size_t he = buf.find("\r\n\r\n");
    if (he == std::string::npos || buf.compare(0, 5, "HTTP/") != 0) return false;
    out.status = std::atoi(buf.c_str() + buf.find(' ') + 1);
    const std::string head = buf.substr(0, he);
    for (size_t p = head.find("\r\n"); p != std::string::npos && p < head.size();) {
        const size_t e = head.find("\r\n", p + 2);
        const std::string h = head.substr(p + 2, (e == std::string::npos ? head.size() : e) - p - 2);
        const size_t c = h.find(':');
        if (c != std::string::npos) {
            std::string k = h.substr(0, c), v = h.substr(c + 1);
            for (auto& ch : k) ch = (char) std::tolower((unsigned char) ch);
            v.erase(0, v.find_first_not_of(' '));
            out.headers[k] = v;
        }
        p = e;
    }
    std::string b = buf.substr(he + 4);
    auto te = out.headers.find("transfer-encoding");
    if (te != out.headers.end() && te->second.find("chunked") != std::string::npos) {
        std::string d;
        size_t p = 0;
        while (p < b.size()) {
            const size_t le = b.find("\r\n", p);
            if (le == std::string::npos) break;
            const size_t n = std::strtoul(b.substr(p, le - p).c_str(), nullptr, 16);
            if (n == 0) break;
            d.append(b, le + 2, n);
            p = le + 2 + n + 2;
        }
        b.swap(d);
    }
    out.body.swap(b);
    return true;
}

// ---------------------------------------------------------------- multipart/form-data
struct FormPart { std::string name, filename, ctype, data; };
inline std::string form_boundary(const std::string& ctype) {
    const size_t b = ctype.find("boundary=");
    if (b == std::string::npos) return "";
    std::string v = ctype.substr(b + 9);
    const size_t sc = v.find(';');
    if (sc != std::string::npos) v.resize(sc);
    if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
    return v;
}
inline bool parse_form(const std::string& ctype, const std::string& body, std::vector<FormPart>& parts) {
    const std::string bnd = form_boundary(ctype);
    if (bnd.empty()) return false;
    const std::string delim = "--" + bnd;
    size_t p = body.find(delim);
    if (p == std::string::npos) return false;
    for (;;) {
        p += delim.size();
        if (body.compare(p, 2, "--") == 0) return true;   // closing delimiter
        if (body.compare(p, 2, "\r\n") != 0) return false;
        p += 2;
        const size_t he = body.find("\r\n\r\n", p);
        if (he == std::string::npos) return false;
        FormPart fp;
        const std::string head = body.substr(p, he - p);
        size_t q = 0;
        while (q < head.size()) {
            size_t e = head.find("\r\n", q);
            if (e == std::string::npos) e = head.size();
            std::string line = head.substr(q, e - q), low = line;
            for (auto& ch : low) ch = (char) std::tolower((unsigned char) ch);
            auto attr = [&](const char* key) {
                const std::string k = std::string(key) + "=\"";
                const size_t a = line.find(k);
                if (a == std::string::npos) return std::string();
                const size_t z = line.find('"', a + k.size());
                return line.substr(a + k.size(), z == std::string::npos ? std::string::npos : z - a - k.size());
            };
            if (low.compare(0, 20, "content-disposition:") == 0) { fp.name = attr("name"); fp.filename = attr("filename"); }
            else if (low.compare(0, 13, "content-type:") == 0) { fp.ctype = line.substr(13); fp.ctype.erase(0, fp.ctype.find_first_not_of(' ')); }
            q = e + 2;
        }
        const size_t next = body.find("\r\n" + delim, he + 4);
        if (next == std::string::npos) return false;
        fp.data = body.substr(he + 4, next - he - 4);
        parts.push_back(std::move(fp));
        p = next + 2;
    }
}
inline std::string build_form(const std::string& bnd, const std::vector<FormPart>& parts) {
    std::string o;
    for (const FormPart& fp : parts) {
        o += "--" + bnd + "\r\nContent-Disposition: form-data; name=\"" + fp.name + "\"";
        if (!fp.filename.empty()) o += "; filename=\"" + fp.filename + "\"";
        o += "\r\n";
        if (!fp.ctype.empty()) o += "Content-Type: " + fp.ctype + "\r\n";
        o += "\r\n" + fp.data + "\r\n";
    }
    return o + "--" + bnd + "--\r\n";
}

}  // namespace duet
