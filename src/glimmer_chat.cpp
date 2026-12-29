// glimmer_chat.cpp - Muse Glimmer 1.5 chat format (channel messages with to=self / to=commentary / to=user / to=<tool>,
// ATEM XML tool calls, reasoning strength 8/32/256/512) and streaming parser.
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <map>
#include <set>

#include "chat_format.h"

namespace duet {

namespace {

constexpr char kImageMark = '\xff';

std::string replace_all(std::string s, const std::string& from, const std::string& to) {
    if (from.empty()) return s;
    size_t p = 0;
    while ((p = s.find(from, p)) != std::string::npos) {
        s.replace(p, from.size(), to);
        p += to.size();
    }
    return s;
}

std::string esc_text(const std::string& v) {
    std::string s = replace_all(v, "<|", "< |");
    s = replace_all(s, "<image>", "< image>");
    s = replace_all(s, "<video>", "< video>");
    return s;
}

std::string esc_header(const std::string& v) {
    std::string s = esc_text(v);
    for (char& c : s) if (c == '\r' || c == '\n') c = ' ';
    return s;
}

std::string esc_attr(const std::string& v) {
    std::string s = esc_header(v);
    s = replace_all(s, "&", "&amp;");
    s = replace_all(s, "\"", "&quot;");
    s = replace_all(s, "'", "&#39;");
    s = replace_all(s, "<", "&lt;");
    s = replace_all(s, ">", "&gt;");
    return s;
}

std::string unesc_xml_attr(const std::string& v) {
    std::string s = replace_all(v, "&quot;", "\"");
    s = replace_all(s, "&#39;", "'");
    s = replace_all(s, "&lt;", "<");
    s = replace_all(s, "&gt;", ">");
    s = replace_all(s, "&amp;", "&");
    return s;
}

std::string to_lower(std::string s) {
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

std::string trim_str(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace((unsigned char) s[a])) ++a;
    while (b > a && std::isspace((unsigned char) s[b - 1])) --b;
    return s.substr(a, b - a);
}

std::string current_date_str() {
    std::time_t now = std::time(nullptr);
    std::tm tm{};
    localtime_r(&now, &tm);
    char buf[32];
    std::snprintf(buf, sizeof buf, "%04d-%02d-%02d", tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday);
    return buf;
}

struct GlBuilder {
    const Tokenizer& tk;
    std::vector<int32_t>& out;
    std::string* text;
    std::string buf;
    std::vector<uint8_t> ctl;
    GlBuilder(const Tokenizer& t, std::vector<int32_t>& o, std::string* tx) : tk(t), out(o), text(tx) {}
    void lit(const std::string& s) { buf += s; ctl.insert(ctl.end(), s.size(), 1); }
    void plain(const std::string& s) { buf += s; ctl.insert(ctl.end(), s.size(), 0); }
    void txt(const std::string& s) {
        size_t a = 0;
        for (size_t b; (b = s.find(kImageMark, a)) != std::string::npos; a = b + 1) {
            plain(esc_text(s.substr(a, b - a)));
            lit("<|image_start|><|patch|><|image_end|>");
        }
        plain(esc_text(s.substr(a)));
    }
    void finish() {
        if (text) *text = buf;
        const std::string& s = buf;
        size_t run = 0, p = 0;
        auto flush = [&](size_t end) {
            if (end > run) {
                auto ids = tk.encode(s.substr(run, end - run));
                out.insert(out.end(), ids.begin(), ids.end());
            }
        };
        while (p < s.size()) {
            if (ctl[p] && s[p] == '<' && p + 1 < s.size() && s[p + 1] == '|') {
                const size_t e = s.find("|>", p + 2);
                if (e != std::string::npos && e - p < 48) {
                    const int32_t sid = tk.special(s.substr(p, e + 2 - p));
                    if (sid >= 0) {
                        flush(p);
                        out.push_back(sid);
                        p = e + 2;
                        run = p;
                        continue;
                    }
                }
            }
            ++p;
        }
        flush(s.size());
    }
};

bool extract_content(const JV& c, bool is_system, std::string& out, std::string& err) {
    out.clear();
    if (c.is_str()) { out = c.s; return true; }
    if (c.is_null()) return true;
    if (!c.is_arr()) { err = "unexpected content type"; return false; }
    for (const JV& part : c.a) {
        const std::string pt = part["type"].is_str() ? part["type"].s : "";
        if (pt == "image" || pt == "input_image" || pt == "image_url" || part.get("image") || part.get("image_url")) {
            if (is_system) { err = "System message cannot contain images."; return false; }
            out.push_back(kImageMark);
        } else if (pt == "video" || pt == "input_video" || pt == "video_url" || part.get("video")) {
            err = "video input is not supported by this server yet";
            return false;
        } else if (part["text"].is_str()) {
            out += part["text"].s;
        }
    }
    return true;
}

std::string render_fn_line(const std::string& name, const JV& fn) {
    const std::string desc = fn["description"].is_str() ? fn["description"].s : "";
    const JV& p = fn["parameters"];
    std::string ps;
    if (p.is_obj() && p.o.empty()) {
        ps = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
    } else if (p.is_obj() && !p.get("additionalProperties")) {
        std::string dumped = p.dump(false);
        if (!dumped.empty() && dumped.back() == '}') {
            dumped.pop_back();
            ps = dumped + ", \"additionalProperties\": false}";
        } else {
            ps = dumped;
        }
    } else if (!p.is_null()) {
        ps = p.dump(false);
    } else {
        ps = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
    }
    return "\n{\"name\": " + esc_text(JV::str(name).dump(false)) +
           ", \"description\": " + esc_text(JV::str(desc).dump(false)) +
           ", \"parameters\": " + esc_text(ps) + "}";
}

std::string render_tool_defs(const JV& tools) {
    std::string s;
    s += "In this environment you have access to a set of tools you can use to answer the user's question.\n\n";
    s += "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n";
    s += "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n";
    s += "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n";
    s += "Here are the functions available in JSONSchema format:\n";
    std::string meta, fns;
    bool loose = false;
    for (const JV& tool : tools.a) {
        if (tool["type"].is_str() && tool["type"].s == "namespace") {
            const std::string ns_name = tool["name"].is_str() ? tool["name"].s : "";
            const std::string ns_desc = tool["description"].is_str() ? tool["description"].s : "";
            meta += "\n{\"name\": " + esc_text(JV::str(ns_name).dump(false)) +
                    ", \"description\": " + esc_text(JV::str(ns_desc).dump(false)) + "}";
            const JV& members = tool["tools"];
            if (members.is_arr()) {
                for (const JV& m : members.a) {
                    const JV& mfn = m.get("function") ? m["function"] : m;
                    const std::string mn = mfn["name"].is_str() ? mfn["name"].s : "";
                    fns += render_fn_line(ns_name + "." + mn, mfn);
                }
            }
        } else {
            const JV& fn = tool.get("function") ? tool["function"] : tool;
            if (!loose) { meta += "\n{\"name\": \"\", \"description\": \"\"}"; loose = true; }
            const std::string fn_name = fn["name"].is_str() ? fn["name"].s : "";
            fns += render_fn_line(fn_name, fn);
        }
    }
    s += "// Tool metadata" + meta + "\n// Function schemas" + fns;
    s += "\n\n";
    s += "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n";
    s += "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n";
    s += "to=example_tool_name_1.example_function_name_1\n\n";
    s += "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n";
    s += "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n";
    s += "</atem:invoke>\n</atem:function_calls>\n\n";
    s += "to=example_tool_name_2.example_function_name_2\n\n";
    s += "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n";
    s += "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n";
    s += "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n";
    s += "</atem:invoke>\n</atem:function_calls>\n\n";
    s += "Tool Use Constraints:\n";
    s += "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";
    return s;
}

std::string render_valid_recipients(const JV& tools) {
    std::vector<std::string> rec;
    std::string s = "Use the appropriate recipient for each message:\n\n";
    rec.push_back("\"self\"");
    s += "- \"self\": private reasoning and tool planning.\n";
    rec.push_back("\"commentary\"");
    s += "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n";
    if (tools.is_arr() && !tools.a.empty()) {
        std::set<std::string> names;
        bool had_first = false;
        for (const JV& tool : tools.a) {
            if (tool["type"].is_str() && tool["type"].s == "namespace") {
                names.insert((tool["name"].is_str() ? tool["name"].s : "") + ".*");
            } else if (!had_first) {
                had_first = true;
                const JV& fn = tool.get("function") ? tool["function"] : tool;
                const std::string fn_name = fn["name"].is_str() ? fn["name"].s : "";
                names.insert("[func_name] (e.g., " + fn_name + ")");
            }
        }
        for (const auto& n : names) rec.push_back("\"" + esc_header(n) + "\"");
        s += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
    }
    rec.push_back("\"user\"");
    s += "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n";
    s += "\n# Valid recipients: ";
    for (size_t i = 0; i < rec.size(); ++i) {
        if (i) s += ", ";
        s += rec[i];
    }
    s += ".";
    return s;
}

std::string render_atem_call(const JV& tc) {
    const JV& fn = tc["function"];
    const std::string name = fn["name"].is_str() ? fn["name"].s : "";
    JV args = fn["arguments"];
    if (args.is_str()) {
        try { args = JV::parse(args.s); } catch (...) { args = JV::obj(); }
    }
    std::string s = "<atem:function_calls>\n<atem:invoke name=\"" + esc_attr(name) + "\">\n";
    if (args.is_obj()) {
        for (const auto& kv : args.o) {
            s += "<atem:parameter name=\"" + esc_attr(kv.first) + "\">";
            const JV& v = kv.second;
            if (v.kind == JV::Bool) s += v.b ? "true" : "false";
            else if (v.is_null()) s += "null";
            else if (v.is_str()) s += esc_text(v.s);
            else s += esc_text(v.dump(false));
            s += "</atem:parameter>\n";
        }
    }
    s += "</atem:invoke>\n</atem:function_calls>";
    return s;
}

// incomplete UTF-8 sequence tail length (0..3 bytes)
size_t utf8_incomplete_tail(const std::string& s) {
    const size_t n = s.size();
    for (size_t k = 1; k <= 3 && k <= n; ++k) {
        const uint8_t c = (uint8_t) s[n - k];
        if ((c & 0xC0) == 0x80) continue;
        size_t need = 1;
        if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        return need > k ? k : 0;
    }
    return 0;
}

// Parse ATEM tool call body into (tool_name, args_json)
bool parse_atem_body(const std::string& body, const std::string& fallback_name,
                     const std::map<std::string, std::map<std::string, std::string>>& param_types,
                     std::string& out_name, std::string& out_args_json) {
    out_name = fallback_name;
    const size_t inv = body.find("<atem:invoke");
    if (inv != std::string::npos) {
        const size_t np = body.find("name=\"", inv);
        const size_t gt = body.find('>', inv);
        if (np != std::string::npos && gt != std::string::npos && np < gt) {
            const size_t ne = body.find('"', np + 6);
            if (ne != std::string::npos && ne < gt) out_name = unesc_xml_attr(body.substr(np + 6, ne - (np + 6)));
        }
    }
    JV args = JV::obj();
    auto tit = param_types.find(out_name);
    size_t pos = inv == std::string::npos ? 0 : inv;
    for (;;) {
        const size_t p = body.find("<atem:parameter", pos);
        if (p == std::string::npos) break;
        const size_t gt = body.find('>', p);
        if (gt == std::string::npos) break;
        std::string pname;
        const size_t np = body.find("name=\"", p);
        if (np != std::string::npos && np < gt) {
            const size_t ne = body.find('"', np + 6);
            if (ne != std::string::npos && ne < gt) pname = unesc_xml_attr(body.substr(np + 6, ne - (np + 6)));
        }
        const size_t ce = body.find("</atem:parameter>", gt + 1);
        const std::string val = ce == std::string::npos ? body.substr(gt + 1) : body.substr(gt + 1, ce - (gt + 1));
        pos = ce == std::string::npos ? body.size() : ce + 17;
        if (pname.empty()) continue;
        std::string ptype;
        if (tit != param_types.end()) {
            auto pit = tit->second.find(pname);
            if (pit != tit->second.end()) ptype = pit->second;
        }
        if (ptype == "string") {
            args.set(pname, JV::str(val));
        } else if (!ptype.empty()) {
            try { args.set(pname, JV::parse(trim_str(val))); } catch (...) { args.set(pname, JV::str(val)); }
        } else {
            // unknown schema: try JSON for bool/null/array/object/number, keep string otherwise
            const std::string tv = trim_str(val);
            if (!tv.empty() && (tv[0] == '{' || tv[0] == '[' || tv == "true" || tv == "false" || tv == "null" ||
                                (std::isdigit((unsigned char) tv[0]) || (tv[0] == '-' && tv.size() > 1 && std::isdigit((unsigned char) tv[1]))))) {
                try { args.set(pname, JV::parse(tv)); } catch (...) { args.set(pname, JV::str(val)); }
            } else {
                args.set(pname, JV::str(val));
            }
        }
    }
    out_args_json = args.dump(false);
    return !out_name.empty();
}

class GlimmerParser : public ChatParser {
public:
    GlimmerParser(const Tokenizer& tk, bool pre_opened_user, const JV& tools)
        : tk_(tk), st_(pre_opened_user ? BodyUser : Header) {
        t_start_ = tk.special("<|start|>");
        t_msg_ = tk.special("<|message|>");
        t_eom_ = tk.special("<|eom|>");
        t_eot_ = tk.special("<|eot|>");
        t_eos_ = tk.eos();
        if (tools.is_arr()) {
            for (const JV& t : tools.a) {
                const JV& fn = t.get("function") ? t["function"] : t;
                const std::string fn_name = fn["name"].is_str() ? fn["name"].s : "";
                const JV& props = fn["parameters"]["properties"];
                if (!fn_name.empty() && props.is_obj()) {
                    auto& mp = ptypes_[fn_name];
                    for (const auto& kv : props.o)
                        if (kv.second["type"].is_str()) mp[kv.first] = kv.second["type"].s;
                }
            }
        }
    }

    bool feed(int32_t tok, std::vector<ChatEvent>& ev) override {
        if (st_ == Done) return false;
        if (tok == t_eos_ || tok == t_eot_) {
            finish_message(ev);
            st_ = Done;
            return false;
        }
        if (tok == t_eom_) {
            finish_message(ev);
            st_ = WaitStart;
            hdr_.clear();
            return true;
        }
        if (tok == t_start_) {
            if (st_ != WaitStart) finish_message(ev);
            st_ = Header;
            hdr_.clear();
            return true;
        }
        if (tok == t_msg_) {
            if (st_ == Header || st_ == WaitStart) {
                std::string rec;
                const size_t tp = hdr_.find("to=");
                if (tp != std::string::npos) rec = trim_str(hdr_.substr(tp + 3));
                hdr_.clear();
                body_.clear();
                pending_.clear();
                if (rec == "self") st_ = BodySelf;
                else if (rec.empty() || rec == "user" || rec == "commentary") st_ = BodyUser;
                else { st_ = BodyTool; tool_rec_ = rec; }
                return true;
            }
        }
        const std::string piece = tk_.decode(tok);
        if (st_ == WaitStart) {
            // tolerate missing <|start|> if model directly writes header
            hdr_ += piece;
            return true;
        }
        if (st_ == Header) {
            hdr_ += piece;
            return true;
        }
        if (st_ == BodyTool) {
            body_ += piece;
            return true;
        }
        pending_ += piece;
        emit_text(ev, false);
        return true;
    }

    void flush(std::vector<ChatEvent>& ev) override {
        finish_message(ev);
        st_ = Done;
    }

private:
    enum State { WaitStart, Header, BodySelf, BodyUser, BodyTool, Done };
    const Tokenizer& tk_;
    State st_ = Header;
    int32_t t_start_ = -1, t_msg_ = -1, t_eom_ = -1, t_eot_ = -1, t_eos_ = -1;
    std::string hdr_, body_, pending_, tool_rec_;
    std::map<std::string, std::map<std::string, std::string>> ptypes_;

    void emit_text(std::vector<ChatEvent>& ev, bool final) {
        if (pending_.empty()) return;
        const size_t tail = final ? 0 : utf8_incomplete_tail(pending_);
        const size_t n = pending_.size() - tail;
        if (n == 0) return;
        ChatEvent e;
        e.kind = (st_ == BodySelf) ? ChatEvent::Reasoning : ChatEvent::Content;
        e.text = pending_.substr(0, n);
        ev.push_back(std::move(e));
        pending_.erase(0, n);
    }

    void finish_message(std::vector<ChatEvent>& ev) {
        if (st_ == BodySelf || st_ == BodyUser) {
            emit_text(ev, true);
        } else if (st_ == BodyTool) {
            std::string name, args;
            if (parse_atem_body(body_, tool_rec_, ptypes_, name, args)) {
                ChatEvent e;
                e.kind = ChatEvent::ToolCall;
                e.text = name;
                e.args_json = args;
                ev.push_back(std::move(e));
            } else if (!body_.empty()) {
                ChatEvent e;
                e.kind = ChatEvent::Content;
                e.text = body_;
                ev.push_back(std::move(e));
            }
            body_.clear();
            tool_rec_.clear();
        }
    }
};

class GlimmerFormat : public ChatFormat {
public:
    const char* name() const override { return "muse-glimmer"; }
    bool render(const Tokenizer& tk, const JV& messages, const JV& tools, const JV& effort,
                std::vector<int32_t>& out, std::string& err) const override {
        return render_glimmer(tk, messages, tools, effort, out, err, nullptr);
    }
    std::unique_ptr<ChatParser> parser(const Tokenizer& tk, const std::vector<int32_t>& prompt, const JV& tools) const override {
        // if prompt ends with <|message|>, reasoning_effort=none pre-opened to=user<|message|>
        const int32_t t_msg = tk.special("<|message|>");
        const bool pre_user = !prompt.empty() && t_msg >= 0 && prompt.back() == t_msg;
        return std::make_unique<GlimmerParser>(tk, pre_user, tools);
    }
    bool is_end(const Tokenizer& tk, int32_t tok) const override {
        const int32_t eot = tk.special("<|eot|>");
        return tok == tk.eos() || (eot >= 0 && tok == eot);
    }
    size_t prefix_end(const Tokenizer& tk, const std::vector<int32_t>& p) const override {
        const int32_t eot = tk.special("<|eot|>");
        if (eot < 0) return 0;
        for (size_t i = 0; i < p.size(); ++i) if (p[i] == eot) return i + 1;
        return 0;
    }
    size_t turn_start(const Tokenizer& tk, const std::vector<int32_t>& p) const override {
        const int32_t st = tk.special("<|start|>");
        if (st < 0 || p.size() < 4) return 0;
        // last <|start|> is the generation prompt (<|start|>assistant); the one before it starts the last message
        int seen = 0;
        for (size_t i = p.size(); i-- > 0;) {
            if (p[i] == st && ++seen == 2) return i;
        }
        return 0;
    }
};

}  // namespace

bool render_glimmer(const Tokenizer& tk, const JV& messages_in, const JV& tools, const JV& effort,
                    std::vector<int32_t>& out, std::string& err, std::string* text_out) {
    out.clear();
    if (!messages_in.is_arr() || messages_in.a.empty()) { err = "No messages provided."; return false; }

    // reasoning effort: low=8, medium=32, high=256, xhigh/extra_high=512 (default xhigh)
    int strength = 512;
    bool no_think = false;
    if (effort.is_str()) {
        const std::string e = to_lower(trim_str(effort.s));
        if (e == "none") { strength = 8; no_think = true; }
        else if (e == "minimal" || e == "low") strength = 8;
        else if (e == "medium") strength = 32;
        else if (e == "high") strength = 256;
        else if (e == "xhigh" || e == "extra_high" || e == "extra-high" || e == "extra high" || e == "max") strength = 512;
        else { err = "Unsupported reasoning_effort: " + effort.s + ". Expected one of: none, low, medium, high, xhigh (extra_high)."; return false; }
    } else if (effort.is_num()) {
        const double v = effort.as_num();
        if (v <= 0.0) { strength = 8; no_think = true; }
        else if (v < 0.25) strength = 8;
        else if (v < 0.5) strength = 32;
        else if (v < 0.8) strength = 256;
        else strength = 512;
    }

    const auto& M = messages_in.a;
    size_t rest_start = 0;
    std::string instructions;
    if (!M.empty() && M[0]["role"].is_str() && (M[0]["role"].s == "system" || M[0]["role"].s == "developer")) {
        if (!extract_content(M[0]["content"], true, instructions, err)) return false;
        instructions = esc_text(instructions);
        instructions = replace_all(instructions, "Reasoning effort", "Reasoning strength");
        instructions = replace_all(instructions, "Reasoning Effort", "Reasoning Strength");
        instructions = replace_all(instructions, "reasoning effort", "reasoning strength");
        instructions = replace_all(instructions, "REASONING EFFORT", "REASONING STRENGTH");
        rest_start = 1;
    }

    const bool has_tools = tools.is_arr() && !tools.a.empty();
    std::vector<std::string> sys_parts;
    sys_parts.push_back("You are an open source large language model trained by Meta Superintelligence Labs");
    sys_parts.push_back("Knowledge cutoff: 2026-02-28.");
    // Omit "Current date: YYYY-MM-DD." by default so midnight rollovers and next-day SSD cache restores do not
    // invalidate prompt prefixes. Set DUET_GLIMMER_DATE=auto for live date or DUET_GLIMMER_DATE=YYYY-MM-DD to pin one.
    if (const char* env_date = std::getenv("DUET_GLIMMER_DATE"); env_date && env_date[0] != '\0') {
        const std::string d = (std::strcmp(env_date, "auto") == 0) ? current_date_str() : std::string(env_date);
        sys_parts.push_back("Current date: " + d + ".");
    }
    if (!instructions.empty()) sys_parts.push_back(instructions);
    if (has_tools) sys_parts.push_back(trim_str(render_tool_defs(tools)));
    if (to_lower(instructions).find("reasoning strength:") == std::string::npos) {
        sys_parts.push_back("Reasoning strength: " + std::to_string(strength) + ".");
    }
    sys_parts.push_back(trim_str(render_valid_recipients(tools)));

    GlBuilder B(tk, out, text_out);
    B.lit("<|begin_of_text|><|start|>system<|message|>");
    for (size_t i = 0; i < sys_parts.size(); ++i) {
        if (i) B.plain("\n\n");
        B.plain(sys_parts[i]);
    }
    B.lit("<|eot|>");

    // map tool_call_id -> function name across all messages
    std::map<std::string, std::string> id_to_name;
    for (const JV& m : M) {
        if (m["tool_calls"].is_arr()) {
            for (const JV& tc : m["tool_calls"].a) {
                if (tc["id"].is_str() && tc["function"]["name"].is_str())
                    id_to_name[tc["id"].s] = tc["function"]["name"].s;
            }
        }
    }

    for (size_t i = rest_start; i < M.size(); ++i) {
        const JV& m = M[i];
        const std::string role = m["role"].is_str() ? m["role"].s : "";
        const bool same_next = (i + 1 < M.size() && M[i + 1]["role"].is_str() && M[i + 1]["role"].s == role);
        const char* end_tok = same_next ? "<|eom|>" : "<|eot|>";

        if (role == "system" || role == "developer") {
            std::string body;
            if (!extract_content(m["content"], true, body, err)) return false;
            B.lit("<|start|>"); B.plain(role); B.lit("<|message|>");
            B.txt(body);
            B.lit("<|eot|>");
        } else if (role == "user") {
            std::string body;
            if (!extract_content(m["content"], false, body, err)) return false;
            B.lit("<|start|>user<|message|>");
            B.txt(body);
            B.lit("<|eot|>");
        } else if (role == "tool") {
            std::string tname = m["name"].is_str() ? m["name"].s : "";
            if (tname.empty() && m["tool_call_id"].is_str()) {
                auto it = id_to_name.find(m["tool_call_id"].s);
                tname = (it != id_to_name.end()) ? it->second : m["tool_call_id"].s;
            }
            if (tname.empty()) tname = "tool";
            std::string body;
            if (!extract_content(m["content"], false, body, err)) return false;
            B.lit("<|start|>tool "); B.plain(esc_header(tname)); B.lit("<|message|>");
            B.plain("<tool_output name=\"" + esc_attr(tname) + "\">\n");
            B.txt(body);
            B.plain("\n</tool_output>");
            B.lit("<|eot|>");
        } else if (role == "assistant") {
            std::string reasoning;
            if (m["reasoning_content"].is_str()) reasoning = m["reasoning_content"].s;
            else if (m["reasoning"].is_str()) reasoning = m["reasoning"].s;
            if (!reasoning.empty()) {
                B.lit("<|start|>assistant to=self<|message|>");
                B.plain(esc_text(reasoning));
                B.lit("<|eom|>");
            }
            std::string body;
            if (!extract_content(m["content"], false, body, err)) return false;
            if (m["tool_calls"].is_arr() && !m["tool_calls"].a.empty()) {
                if (!body.empty()) {
                    B.lit("<|start|>assistant to=commentary<|message|>");
                    B.txt(body);
                    B.lit("<|eom|>");
                }
                const auto& tcs = m["tool_calls"].a;
                for (size_t k = 0; k < tcs.size(); ++k) {
                    const std::string tname = tcs[k]["function"]["name"].is_str() ? tcs[k]["function"]["name"].s : "";
                    B.lit("<|start|>assistant to="); B.plain(esc_header(tname)); B.lit("<|message|>");
                    B.plain(render_atem_call(tcs[k]));
                    B.lit(k + 1 == tcs.size() ? end_tok : "<|eom|>");
                }
            } else if (!body.empty() || reasoning.empty()) {
                const std::string rec = m["recipient"].is_str() && !m["recipient"].s.empty() ? m["recipient"].s : "user";
                const bool end_turn = (rec == "user");
                B.lit("<|start|>assistant to="); B.plain(esc_header(rec)); B.lit("<|message|>");
                B.txt(body);
                B.lit(end_turn ? "<|eot|>" : "<|eom|>");
            }
        }
    }

    if (no_think) B.lit("<|start|>assistant to=user<|message|>");
    else B.lit("<|start|>assistant");
    B.finish();
    return true;
}

std::unique_ptr<ChatFormat> make_glimmer_format() { return std::make_unique<GlimmerFormat>(); }

}  // namespace duet
