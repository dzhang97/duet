// qwen_chat.cpp - Qwen3.5 / 3.8 chat format (ChatML with <think> reasoning and XML tool calls) + the Inkling adapter.
#include <cstring>

#include "chat_format.h"

namespace duet {

namespace {

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace((unsigned char) s[a])) ++a;
    while (b > a && std::isspace((unsigned char) s[b - 1])) --b;
    return s.substr(a, b - a);
}
bool starts_with(const std::string& s, const std::string& p) { return s.compare(0, p.size(), p) == 0; }
bool ends_with(const std::string& s, const std::string& p) { return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0; }

// Prompt built from pieces: template text (every special token recognised) and message text (only the model's added
// non-control tokens such as <think> / <tool_call>, as HF tokenizers split them out of any text; control tokens such as
// <|im_end|> inside message text stay plain text).
// a picture inside message text (rendered as <|vision_start|><|image_pad|><|vision_end|>)
constexpr char kImageMark = '\xff';

struct Builder {
    const Tokenizer& tk;
    std::vector<int32_t>& out;
    std::string* text;
    std::string buf;                 // the whole rendered prompt
    std::vector<uint8_t> ctl;        // per byte: control tokens may start here (template text)
    Builder(const Tokenizer& t, std::vector<int32_t>& o, std::string* tx) : tk(t), out(o), text(tx) {}
    void lit(const std::string& s) { buf += s; ctl.insert(ctl.end(), s.size(), 1); }
    // message text; kImageMark bytes (never in UTF-8 text) are the pictures' placeholders
    void txt(const std::string& s) {
        size_t a = 0;
        for (size_t b; (b = s.find(kImageMark, a)) != std::string::npos; a = b + 1) {
            plain(s.substr(a, b - a));
            lit("<|vision_start|><|image_pad|><|vision_end|>");
        }
        plain(s.substr(a));
    }
    void plain(const std::string& s) { buf += s; ctl.insert(ctl.end(), s.size(), 0); }
    // tokenize like HF / llama.cpp: split out special tokens, encode each run of text between them as one piece
    void finish() {
        if (text) *text = buf;
        const std::string& s = buf;
        size_t run = 0, p = 0;
        auto flush = [&](size_t end) {
            if (end > run) { auto ids = tk.encode(s.substr(run, end - run)); out.insert(out.end(), ids.begin(), ids.end()); }
        };
        while (p < s.size()) {
            if (s[p] == '<') {
                const size_t e = s.find('>', p);
                if (e != std::string::npos && e - p < 40) {
                    const int32_t sid = tk.special(s.substr(p, e + 1 - p));
                    if (sid >= 0 && (ctl[p] || !tk.is_special(sid))) { flush(p); out.push_back(sid); p = e + 1; run = p; continue; }
                }
            }
            ++p;
        }
        flush(s.size());
    }
};

// message content -> list of (text, is_literal) pieces; images / video become their placeholder tokens
bool content_pieces(const JV& c, bool is_system, std::vector<std::pair<std::string, bool>>& pieces, std::string& err) {
    if (c.is_str()) { pieces.push_back({c.s, false}); return true; }
    if (c.is_null()) return true;
    if (!c.is_arr()) { err = "unexpected content type"; return false; }
    for (const JV& item : c.a) {
        const std::string type = item["type"].is_str() ? item["type"].s : "";
        if (type == "image" || type == "image_url" || type == "input_image" || item.get("image") || item.get("image_url")) {
            if (is_system) { err = "System message cannot contain images."; return false; }
            pieces.push_back({std::string(1, kImageMark), true});
        } else if (type == "video" || item.get("video")) {
            err = "video input is not supported by this server yet";
            return false;
        } else if (item["text"].is_str()) {
            pieces.push_back({item["text"].s, false});
        } else {
            err = "Unexpected item type in content.";
            return false;
        }
    }
    return true;
}
// the template applies |trim to the rendered content: trim the concatenation (only text pieces here)
bool content_text(const JV& c, bool is_system, std::string& out, std::string& err) {
    std::vector<std::pair<std::string, bool>> pieces;
    if (!content_pieces(c, is_system, pieces, err)) return false;
    out.clear();
    for (auto& p : pieces) out += p.first;
    out = trim(out);
    return true;
}

}  // namespace

bool render_qwen(const Tokenizer& tk, const JV& messages_in, const JV& tools, const JV& effort, std::vector<int32_t>& out,
                 std::string& err, std::string* text_out) {
    out.clear();
    if (!messages_in.is_arr() || messages_in.a.empty()) { err = "No messages provided."; return false; }
    // OpenAI "developer" messages: the system message of this template
    JV messages = messages_in;
    for (JV& m : messages.a) if (m["role"].is_str() && m["role"].s == "developer") m.set("role", JV::str("system"));
    // reasoning effort -> (thinking on/off, instructions)
    bool thinking = true;
    std::string level = "xhigh";
    if (effort.is_str()) {
        const std::string e = effort.s;
        if (e == "none") thinking = false;
        else if (e == "minimal" || e == "low") level = "low";
        else if (e == "medium") level = "medium";
        else if (e == "high" || e == "xhigh" || e == "max") level = "xhigh";
        else { err = "Unexpected reasoning effort " + e + ". Supported: none, low, medium, high (xhigh)."; return false; }
    } else if (effort.is_num()) {
        const double v = effort.as_num();
        if (v <= 0) thinking = false; else if (v < 0.34) level = "low"; else if (v < 0.67) level = "medium";
    }
    std::string instr;
    if (thinking) {
        if (level == "xhigh") instr = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
        else if (level == "low") instr = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";
    }
    Builder B(tk, out, text_out);
    const auto& M = messages.a;
    const bool has_tools = tools.is_arr() && !tools.a.empty();
    const bool first_system = M[0]["role"].is_str() && M[0]["role"].s == "system";
    std::string sys;
    if (first_system && !content_text(M[0]["content"], true, sys, err)) return false;
    if (has_tools) {
        B.lit("<|im_start|>system\n");
        if (!instr.empty()) B.lit(instr + "\n\n");
        std::string ts = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
        for (const JV& t : tools.a) ts += "\n" + t.dump(false);
        ts += "\n</tools>";
        B.txt(ts);
        B.lit("\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>");
        if (!sys.empty()) { B.lit("\n\n"); B.txt(sys); }
        B.lit("<|im_end|>\n");
    } else if (first_system && !sys.empty()) {
        B.lit("<|im_start|>system\n" + (instr.empty() ? std::string() : instr + "\n\n"));
        B.txt(sys);
        B.lit("<|im_end|>\n");
    } else if (!instr.empty()) {
        B.lit("<|im_start|>system\n" + instr + "<|im_end|>\n");
    }
    // last real user query (tool responses wrapped in a user turn do not count)
    int last_query = -1;
    for (int i = (int) M.size() - 1; i >= 0; --i) {
        if (!M[i]["role"].is_str() || M[i]["role"].s != "user") continue;
        std::string c;
        if (!content_text(M[i]["content"], false, c, err)) return false;
        if (!(starts_with(c, "<tool_response>") && ends_with(c, "</tool_response>"))) { last_query = i; break; }
    }
    if (last_query < 0) { err = "No user query found in messages."; return false; }
    for (size_t i = 0; i < M.size(); ++i) {
        const JV& m = M[i];
        const std::string role = m["role"].is_str() ? m["role"].s : "";
        std::string content;
        if (role != "system" && !content_text(m["content"], false, content, err)) return false;
        if (role == "system") {
            if (i != 0) { err = "System message must be at the beginning."; return false; }
        } else if (role == "user") {
            B.lit("<|im_start|>user\n"); B.txt(content); B.lit("<|im_end|>\n");
        } else if (role == "assistant") {
            std::string rc;
            if (m["reasoning_content"].is_str()) rc = m["reasoning_content"].s;
            else if (m["reasoning"].is_str()) rc = m["reasoning"].s;
            rc = trim(rc);
            B.lit("<|im_start|>assistant\n<think>\n"); B.txt(rc); B.lit("\n</think>\n\n"); B.txt(content);
            const JV& tcs = m["tool_calls"];
            if (tcs.is_arr()) {
                for (size_t k = 0; k < tcs.a.size(); ++k) {
                    const JV& tc0 = tcs.a[k];
                    const JV& tc = tc0["function"].is_obj() ? tc0["function"] : tc0;
                    const std::string name = tc["name"].is_str() ? tc["name"].s : "";
                    if (k == 0) B.lit(trim(content).empty() ? "<tool_call>\n<function=" : "\n\n<tool_call>\n<function=");
                    else B.lit("\n<tool_call>\n<function=");
                    B.txt(name); B.lit(">\n");
                    JV args = tc["arguments"];
                    if (args.is_str()) {
                        if (!args.s.empty()) {
                            try { args = JV::parse(args.s); } catch (...) { err = "tool call arguments are not valid JSON"; return false; }
                        }
                    }
                    if (args.is_obj()) {
                        for (const auto& kv : args.o) {
                            B.lit("<parameter="); B.txt(kv.first); B.lit(">\n");
                            B.txt(kv.second.is_str() ? kv.second.s : kv.second.dump(false));
                            B.lit("\n</parameter>\n");
                        }
                    }
                    B.lit("</function>\n</tool_call>");
                }
            }
            B.lit("<|im_end|>\n");
        } else if (role == "tool") {
            const bool prev_tool = i > 0 && M[i - 1]["role"].is_str() && M[i - 1]["role"].s == "tool";
            if (i > 0 && !prev_tool) B.lit("<|im_start|>user");
            B.lit("\n<tool_response>\n"); B.txt(content); B.lit("\n</tool_response>");
            const bool last = i + 1 == M.size();
            const bool next_tool = !last && M[i + 1]["role"].is_str() && M[i + 1]["role"].s == "tool";
            if (last || !next_tool) B.lit("<|im_end|>\n");
        } else {
            err = "Unexpected message role.";
            return false;
        }
    }
    B.lit(thinking ? "<|im_start|>assistant\n<think>\n" : "<|im_start|>assistant\n<think>\n\n</think>\n\n");
    B.finish();
    return true;
}

// Qwen4 (35B-A3B template): an opening system block "Reasoning effort is set to E." (+ tools), then every message as its
// own block (system / user / assistant / tool), <think>reasoning</think> glued to the text, efforts xhigh / high / low / off
bool render_qwen4(const Tokenizer& tk, const JV& messages_in, const JV& tools, const JV& effort_in, std::vector<int32_t>& out,
                  std::string& err, std::string* text_out) {
    out.clear();
    if (!messages_in.is_arr() || messages_in.a.empty()) { err = "No messages provided."; return false; }
    std::string effort = "high";
    if (effort_in.is_str()) {
        const std::string e = effort_in.s;
        if (e == "none" || e == "off") effort = "off";
        else if (e == "minimal" || e == "low") effort = "low";
        else if (e == "medium" || e == "high") effort = "high";
        else if (e == "xhigh" || e == "max") effort = "xhigh";
        else { err = "Unexpected reasoning effort " + e + ". Supported: none, low, medium, high, xhigh."; return false; }
    } else if (effort_in.is_num()) {
        const double v = effort_in.as_num();
        effort = v <= 0 ? "off" : v < 0.34 ? "low" : v < 0.8 ? "high" : "xhigh";
    } else if (effort_in.kind == JV::Bool) {
        effort = effort_in.b ? "high" : "off";
    }
    Builder B(tk, out, text_out);
    B.lit("<|im_start|>system\nReasoning effort is set to " + effort + ".");
    if (tools.is_arr() && !tools.a.empty()) {
        B.lit("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures "
              "within <tools></tools> XML tags:\n<tools>\n");
        for (const JV& t : tools.a) {
            JV w = t;
            if (!(t["type"].is_str() && t["type"].s == "function" && t["function"].is_obj())) {
                w = JV::obj();
                w.set("type", JV::str("function"));
                w.set("function", t["function"].is_obj() ? t["function"] : t);
            }
            B.txt(w.dump(false));
            B.lit("\n");
        }
        B.lit("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n"
              "<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    }
    B.lit("<|im_end|>\n");
    for (const JV& m : messages_in.a) {
        std::string role = m["role"].is_str() ? m["role"].s : "";
        if (role == "developer") role = "system";
        std::string content;
        if (role == "system" || role == "user") {
            if (!content_text(m["content"], role == "system", content, err)) return false;
            B.lit("<|im_start|>" + role + "\n"); B.txt(content); B.lit("<|im_end|>\n");
        } else if (role == "assistant") {
            if (!content_text(m["content"], false, content, err)) return false;
            std::string rc;
            if (m["reasoning_content"].is_str()) rc = m["reasoning_content"].s;
            else if (m["reasoning"].is_str()) rc = m["reasoning"].s;
            rc = trim(rc);
            B.lit("<|im_start|>assistant\n<think>");
            if (effort == "off" && rc.empty()) B.lit("</think>");
            else { B.txt(rc); B.lit("</think>"); }
            B.txt(trim(content));
            const JV& tcs = m["tool_calls"];
            if (tcs.is_arr()) {
                for (const JV& tc0 : tcs.a) {
                    const JV& tc = tc0["function"].is_obj() ? tc0["function"] : tc0;
                    B.lit("<tool_call>\n<function="); B.txt(tc["name"].is_str() ? tc["name"].s : ""); B.lit(">\n");
                    JV args = tc["arguments"];
                    if (args.is_str() && !args.s.empty()) {
                        try { args = JV::parse(args.s); } catch (...) { err = "tool call arguments are not valid JSON"; return false; }
                    }
                    if (args.is_obj())
                        for (const auto& kv : args.o) {
                            B.lit("<parameter="); B.txt(kv.first); B.lit(">\n");
                            B.txt(kv.second.is_str() ? kv.second.s : kv.second.dump(false));
                            B.lit("\n</parameter>\n");
                        }
                    B.lit("</function>\n</tool_call>");
                }
            }
            B.lit("<|im_end|>\n");
        } else if (role == "tool") {
            if (!content_text(m["content"], false, content, err)) return false;
            B.lit("<|im_start|>tool\n"); B.txt(content); B.lit("\n<|im_end|>\n");
        } else {
            err = "Unexpected message role " + role + ". Supported roles are system, developer, user, assistant and tool.";
            return false;
        }
    }
    B.lit(effort == "off" ? "<|im_start|>assistant\n<think></think>" : "<|im_start|>assistant\n<think>");
    B.finish();
    return true;
}

namespace {

// ---------------------------------------------------------------- output parser
class QwenParser : public ChatParser {
public:
    QwenParser(const Tokenizer& tk, bool thinking, const JV& tools) : tk_(tk), tools_(tools) {
        st_ = thinking ? Think : Content;
        im_end_ = tk.special("<|im_end|>");
        eot_ = tk.special("<|endoftext|>");
    }
    bool feed(int32_t tok, std::vector<ChatEvent>& ev) override {
        if (tok == im_end_ || tok == eot_ || tok == tk_.eos()) { flush(ev); return false; }
        raw_ += tk_.decode(tok);
        // keep an incomplete UTF-8 sequence for the next token
        size_t cut = raw_.size();
        for (size_t k = 1; k <= 3 && k <= raw_.size(); ++k) {
            const uint8_t b = (uint8_t) raw_[raw_.size() - k];
            if ((b & 0xC0) == 0x80) continue;
            const size_t need = b >= 0xF0 ? 4 : b >= 0xE0 ? 3 : b >= 0xC0 ? 2 : 1;
            if (need > k) cut = raw_.size() - k;
            break;
        }
        buf_ += raw_.substr(0, cut);
        raw_.erase(0, cut);
        process(ev, false);
        return true;
    }
    void flush(std::vector<ChatEvent>& ev) override {
        buf_ += raw_; raw_.clear();
        process(ev, true);
    }

private:
    enum State { Think, Content, Tool } st_;
    const Tokenizer& tk_;
    const JV& tools_;
    int32_t im_end_, eot_;
    std::string raw_, buf_, tool_;
    bool lead_ = true;      // strip the newlines that follow </think>
    bool reopened_ = false; // the leading check for a model-opened <think> block is done
    std::string pend_ws_;   // content whitespace held back (dropped before a tool call)

    // longest suffix of s that is a proper prefix of tag
    static size_t partial(const std::string& s, const std::string& tag) {
        for (size_t k = std::min(s.size(), tag.size() - 1); k > 0; --k)
            if (s.compare(s.size() - k, k, tag, 0, k) == 0) return k;
        return 0;
    }
    void emit(std::vector<ChatEvent>& ev, ChatEvent::Kind k, const std::string& t) {
        if (t.empty()) return;
        if (!ev.empty() && ev.back().kind == k) ev.back().text += t;
        else ev.push_back(ChatEvent{k, t, ""});
    }
    void content(std::vector<ChatEvent>& ev, std::string t, bool final) {
        if (lead_) {
            size_t a = 0;
            while (a < t.size() && (t[a] == '\n' || t[a] == '\r')) ++a;
            t.erase(0, a);
            if (t.empty()) return;
            lead_ = false;
        }
        // hold back trailing whitespace: it is dropped when a tool call follows
        t = pend_ws_ + t;
        pend_ws_.clear();
        if (!final) {
            size_t e = t.size();
            while (e > 0 && std::isspace((unsigned char) t[e - 1])) --e;
            pend_ws_ = t.substr(e);
            t.resize(e);
        }
        emit(ev, ChatEvent::Content, t);
    }
    void process(std::vector<ChatEvent>& ev, bool final) {
        for (;;) {
            if (st_ == Think) {
                const size_t at = buf_.find("</think>");
                if (at != std::string::npos) {
                    std::string r = buf_.substr(0, at);
                    while (!r.empty() && (r.back() == '\n' || r.back() == '\r')) r.pop_back();
                    emit(ev, ChatEvent::Reasoning, r);
                    buf_.erase(0, at + 8);
                    st_ = Content;
                    continue;
                }
                // hold back a possible "\n...</think>" tail
                size_t keep = partial(buf_, "</think>");
                size_t nl = buf_.size() - keep;
                while (nl > 0 && (buf_[nl - 1] == '\n' || buf_[nl - 1] == '\r')) --nl;
                if (final) nl = buf_.size();
                emit(ev, ChatEvent::Reasoning, buf_.substr(0, nl));
                buf_.erase(0, nl);
                return;
            }
            if (st_ == Content) {
                // a <think> block the model opens itself before any content (with thinking off it may still write
                // "<think></think>"): reasoning, not text
                if (lead_ && !reopened_) {
                    size_t a = 0;
                    while (a < buf_.size() && std::isspace((unsigned char) buf_[a])) ++a;
                    const std::string open = "<think>";
                    const size_t have = std::min(open.size(), buf_.size() - a);
                    if (buf_.compare(a, have, open, 0, have) == 0) {
                        if (have < open.size() && !final) return;   // maybe the start of "<think>": wait
                        if (have == open.size()) { buf_.erase(0, a + open.size()); reopened_ = true; st_ = Think; continue; }
                    }
                    if (a < buf_.size()) reopened_ = true;   // real content first: no more checks
                }
                const size_t at = buf_.find("<tool_call>");
                if (at != std::string::npos) {
                    content(ev, buf_.substr(0, at), false);
                    pend_ws_.clear();
                    buf_.erase(0, at + 11);
                    st_ = Tool;
                    tool_.clear();
                    continue;
                }
                const size_t keep = final ? 0 : partial(buf_, "<tool_call>");
                content(ev, buf_.substr(0, buf_.size() - keep), final);
                buf_.erase(0, buf_.size() - keep);
                return;
            }
            // Tool
            const size_t at = buf_.find("</tool_call>");
            if (at == std::string::npos) {
                if (final) { tool_ += buf_; buf_.clear(); emit_tool(ev); }
                return;
            }
            tool_ += buf_.substr(0, at);
            buf_.erase(0, at + 12);
            emit_tool(ev);
            st_ = Content;
            lead_ = true;
        }
    }
    std::string param_type(const std::string& fn, const std::string& p) const {
        if (!tools_.is_arr()) return "";
        for (const JV& t : tools_.a) {
            const JV& f = t["function"].is_obj() ? t["function"] : t;
            if (!f["name"].is_str() || f["name"].s != fn) continue;
            const JV& ty = f["parameters"]["properties"][p]["type"];
            if (ty.is_str()) return ty.s;
            if (ty.is_arr()) for (const JV& x : ty.a) if (x.is_str() && x.s != "null") return x.s;
        }
        return "";
    }
    void emit_tool(std::vector<ChatEvent>& ev) {
        const std::string& t = tool_;
        const size_t f0 = t.find("<function=");
        if (f0 == std::string::npos) return;
        const size_t f1 = t.find('>', f0);
        if (f1 == std::string::npos) return;
        const std::string name = trim(t.substr(f0 + 10, f1 - f0 - 10));
        JV args = JV::obj();
        size_t p = f1 + 1;
        for (;;) {
            const size_t a = t.find("<parameter=", p);
            if (a == std::string::npos) break;
            const size_t b = t.find('>', a);
            if (b == std::string::npos) break;
            const std::string key = trim(t.substr(a + 11, b - a - 11));
            size_t e = t.find("</parameter>", b);
            if (e == std::string::npos) e = t.find("</function>", b);
            if (e == std::string::npos) e = t.size();
            std::string val = t.substr(b + 1, e - b - 1);
            if (!val.empty() && val[0] == '\n') val.erase(0, 1);
            if (!val.empty() && val.back() == '\n') val.pop_back();
            const std::string ty = param_type(name, key);
            JV v = JV::str(val);
            if (ty != "string") {
                try { v = JV::parse(val); } catch (...) { v = JV::str(val); }
            }
            args.set(key, v);
            p = e;
        }
        ev.push_back(ChatEvent{ChatEvent::ToolCall, name, args.dump(true)});
    }
};

class QwenFormat : public ChatFormat {
public:
    const char* name() const override { return "qwen3.5"; }
    bool render(const Tokenizer& tk, const JV& messages, const JV& tools, const JV& effort, std::vector<int32_t>& out,
                std::string& err) const override {
        return render_qwen(tk, messages, tools, effort, out, err);
    }
    std::unique_ptr<ChatParser> parser(const Tokenizer& tk, const std::vector<int32_t>& prompt, const JV& tools) const override {
        // the prompt ends with "<think>\n" (thinking) or "</think>\n\n" (thinking disabled)
        const int32_t close = tk.special("</think>");
        bool thinking = true;
        for (size_t k = prompt.size(); k > 0 && k + 4 > prompt.size(); --k) if (prompt[k - 1] == close) thinking = false;
        return std::unique_ptr<ChatParser>(new QwenParser(tk, thinking, tools));
    }
    bool is_end(const Tokenizer& tk, int32_t tok) const override {
        return tok == tk.eos() || tok == tk.special("<|im_end|>") || tok == tk.special("<|endoftext|>");
    }
    // the start of the last message before the generation prompt ("<|im_start|>assistant\n<think>..."): clients rewrite
    // that message (agents append a nudge to the last tool result and drop it again later) or branch off before it (a
    // side request after an answer); the generation prompt itself re-renders as a prefix of the answer, so the
    // prompt-end checkpoint already covers it
    size_t turn_start(const Tokenizer& tk, const std::vector<int32_t>& prompt) const override {
        const int32_t s = tk.special("<|im_start|>");
        size_t k = prompt.size();
        while (k > 0 && prompt[k - 1] != s) --k;   // the generation prompt
        if (k == 0) return 0;
        --k;
        while (k > 0 && prompt[k - 1] != s) --k;   // the message before it
        return k > 0 ? k - 1 : 0;
    }
    size_t prefix_end(const Tokenizer& tk, const std::vector<int32_t>& prompt) const override {   // after "<|im_start|>system ... <|im_end|>\n"
        const int32_t s = tk.special("<|im_start|>");
        if (prompt.size() < 3 || prompt[0] != s || tk.decode(prompt[1]).compare(0, 6, "system") != 0) return 0;
        for (size_t k = 1; k < prompt.size(); ++k) if (prompt[k] == s) return k;
        return 0;
    }
};

class Qwen4Format : public QwenFormat {
public:
    const char* name() const override { return "qwen4"; }
    bool render(const Tokenizer& tk, const JV& messages, const JV& tools, const JV& effort, std::vector<int32_t>& out,
                std::string& err) const override {
        return render_qwen4(tk, messages, tools, effort, out, err);
    }
    // the cacheable prefix: every leading system block (the effort / tools block, then the request's system messages)
    size_t prefix_end(const Tokenizer& tk, const std::vector<int32_t>& prompt) const override {
        const int32_t s = tk.special("<|im_start|>");
        if (prompt.size() < 3 || prompt[0] != s) return 0;
        size_t last = 0;
        for (size_t k = 1; k + 1 < prompt.size(); ++k) {
            if (prompt[k] != s) continue;
            if (tk.decode(prompt[k + 1]).compare(0, 6, "system") != 0) return k;
            last = k;
        }
        (void) last;
        return 0;
    }
};

// ---------------------------------------------------------------- Inkling (chat.h) behind the same interface
class InklingParser : public ChatParser {
public:
    InklingParser(const Tokenizer& tk, bool pre) : cs_(tk, pre) {}
    bool feed(int32_t tok, std::vector<ChatEvent>& ev) override { return cs_.feed(tok, ev); }
    void flush(std::vector<ChatEvent>& ev) override { cs_.flush(ev); }
private:
    ChatStream cs_;
};
class InklingFormat : public ChatFormat {
public:
    const char* name() const override { return "inkling2"; }
    bool render(const Tokenizer& tk, const JV& messages, const JV& tools, const JV& effort, std::vector<int32_t>& out,
                std::string& err) const override {
        return render_chat(tk, messages, tools, effort, out, err);
    }
    std::unique_ptr<ChatParser> parser(const Tokenizer& tk, const std::vector<int32_t>& prompt, const JV&) const override {
        const bool pre = prompt.size() >= 2 && prompt[prompt.size() - 1] == tk.special("<|content_text|>") &&
                         prompt[prompt.size() - 2] == tk.special("<|message_model|>");
        return std::unique_ptr<ChatParser>(new InklingParser(tk, pre));
    }
    size_t prefix_end(const Tokenizer& tk, const std::vector<int32_t>& prompt) const override {   // before the first user message
        const int32_t u = tk.special("<|message_user|>");
        for (size_t k = 0; k < prompt.size(); ++k) if (prompt[k] == u) return k;
        return 0;
    }
};

}  // namespace

std::unique_ptr<ChatFormat> make_inkling_format() { return std::unique_ptr<ChatFormat>(new InklingFormat); }
std::unique_ptr<ChatFormat> make_qwen_format() { return std::unique_ptr<ChatFormat>(new QwenFormat); }
std::unique_ptr<ChatFormat> make_qwen4_format() { return std::unique_ptr<ChatFormat>(new Qwen4Format); }

}  // namespace duet
