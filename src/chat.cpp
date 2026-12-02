// chat.cpp - see chat.h. The renderer follows the Inkling-2 chat template line by line.
#include "chat.h"

#include <algorithm>
#include <map>

namespace duet {

namespace {

struct Builder {
    const Tokenizer& tk;
    std::vector<int32_t>& out;
    std::string text;   // pending plain text (tokenized as one run between special tokens)
    bool ok = true;
    std::string err;
    void flush() { if (!text.empty()) { auto ids = tk.encode(text); out.insert(out.end(), ids.begin(), ids.end()); text.clear(); } }
    void sp(const char* name) {
        const int32_t id = tk.special(name);
        if (id < 0) { ok = false; err = std::string("tokenizer lacks special token ") + name; return; }
        flush();
        out.push_back(id);
    }
    void t(const std::string& s) { text += s; }
};

bool effort_value(const JV& eff, double& num, std::string& err) {
    static const std::map<std::string, double> m = {{"none", 0.0}, {"minimal", 0.1}, {"low", 0.2}, {"medium", 0.7},
                                                    {"high", 0.9}, {"xhigh", 0.99}, {"max", 0.99}};
    if (eff.is_null()) { num = 0.9; return true; }
    if (eff.is_str()) {
        std::string k = eff.s;
        k.erase(0, k.find_first_not_of(" \t\n"));
        k.erase(k.find_last_not_of(" \t\n") + 1);
        auto it = m.find(k);
        if (it == m.end()) { err = "Unknown reasoning_effort: " + eff.s; return false; }
        num = it->second;
    } else if (eff.is_num()) {
        num = eff.as_num();
    } else { err = "reasoning_effort must be a string or number"; return false; }
    if (num < 0.0 || num > 0.99) { err = "reasoning_effort must be in [0.0, 0.99]"; return false; }
    return true;
}

}  // namespace

bool render_chat(const Tokenizer& tk, const JV& messages, const JV& tools, const JV& reasoning_effort,
                 std::vector<int32_t>& out, std::string& err) {
    out.clear();
    Builder B{tk, out};
    double eff = 0.9;
    if (!effort_value(reasoning_effort, eff, err)) return false;
    auto emit_effort = [&]() {
        B.sp("<|message_system|>"); B.sp("<|content_text|>");
        B.t("Thinking effort level: ");
        B.t(eff == 0.0 ? std::string("0") : JV::py_float(eff));
        B.sp("<|end_message|>");
    };
    // tool declarations
    const bool has_tools = tools.is_arr() && !tools.a.empty();
    if (has_tools) {
        JV specs = JV::arr();
        for (const JV& tool : tools.a) {
            const JV& fn = tool.get("function") ? tool["function"] : tool;
            JV spec = JV::obj();
            spec.set("description", fn["description"].truthy() ? fn["description"] : JV::str(""));
            spec.set("name", fn["name"]);
            spec.set("parameters", fn["parameters"].truthy() ? fn["parameters"] : JV::obj());
            spec.set("type", tool["type"].truthy() ? tool["type"] : JV::str("function"));
            specs.push(spec);
        }
        B.sp("<|message_system|>"); B.t("tool_declare"); B.sp("<|content_xml|>");
        B.t(specs.dump(true, true));
        B.sp("<|end_message|>");
    }
    if (!messages.is_arr()) { err = "messages must be an array"; return false; }
    static const std::map<std::string, const char*> role_token = {
        {"user", "<|message_user|>"}, {"assistant", "<|message_model|>"}, {"system", "<|message_system|>"}, {"tool", "<|message_tool|>"}};
    bool effort_emitted = false;
    for (const JV& msg : messages.a) {
        const std::string role = msg["role"].str_or("");
        auto rt = role_token.find(role);
        if (rt == role_token.end()) { err = "Unknown message role: " + role; return false; }
        if (!effort_emitted && role != "system") { emit_effort(); effort_emitted = true; }
        // header = role token (+ tool name / assistant name)
        std::string hname;
        if (role == "tool") {
            if (msg["name"].truthy()) hname = msg["name"].str_or("");
            else if (msg["tool_call_id"].truthy()) {
                for (const JV& prev : messages.a) {
                    if (prev["role"].str_or("") != "assistant" || !prev["tool_calls"].is_arr()) continue;
                    for (const JV& tc : prev["tool_calls"].a)
                        if (tc["id"].is_str() && tc["id"].s == msg["tool_call_id"].s && tc["function"]["name"].is_str()) hname = tc["function"]["name"].s;
                }
            }
        } else if (role == "assistant" && msg["name"].truthy()) hname = msg["name"].str_or("");
        auto header = [&]() { B.sp(rt->second); B.t(hname); };
        const bool asst = role == "assistant";
        const JV& content = msg["content"];
        const bool has_tc = asst && msg["tool_calls"].truthy();
        const bool has_rc = asst && msg["reasoning_content"].truthy();
        if (has_rc) { header(); B.sp("<|content_thinking|>"); B.t(msg["reasoning_content"].str_or("")); B.sp("<|end_message|>"); }
        if (content.is_str() && (!content.s.empty() || !(asst && (has_tc || has_rc)))) {
            header(); B.sp("<|content_text|>"); B.t(content.s); B.sp("<|end_message|>");
        } else if (content.truthy() && content.is_arr()) {
            for (const JV& part : content.a) {
                if (part.is_str()) { header(); B.sp("<|content_text|>"); B.t(part.s); B.sp("<|end_message|>"); continue; }
                const std::string type = part["type"].str_or("");
                if (!part.get("type") || type == "text" || type == "input_text") {
                    header(); B.sp("<|content_text|>"); B.t(part["text"].str_or("")); B.sp("<|end_message|>");
                } else if (type == "image" || type == "input_image" || type == "image_url") {
                    if (role != "user" && role != "tool") { err = "Image content is only supported for user and tool messages"; return false; }
                    header(); B.sp("<|content_image|>"); B.sp("<|unused_200054|>"); B.sp("<|end_message|>");
                } else if (type == "audio" || type == "input_audio" || type == "audio_url") {
                    err = "Inkling 2 does not accept audio input"; return false;
                } else { err = "Unsupported content part type: " + type; return false; }
            }
        }
        if (has_tc) {
            for (const JV& tc : msg["tool_calls"].a) {
                const JV& fn = tc["function"];
                if (!fn["name"].is_str()) { err = "tool call function name must be a string"; return false; }
                if (msg["name"].truthy() && msg["name"].str_or("") != fn["name"].s) { err = "assistant name does not match its tool call"; return false; }
                JV args = fn["arguments"].truthy() ? fn["arguments"] : JV::obj();
                if (args.is_str()) {   // OpenAI clients send arguments as a JSON string: canonicalize
                    try { args = args.s.empty() ? JV::obj() : JV::parse(args.s); }
                    catch (const std::exception&) { err = "tool call arguments are not valid JSON"; return false; }
                }
                if (!args.is_obj()) { err = "tool call arguments must be an object"; return false; }
                B.sp("<|message_model|>"); B.t(fn["name"].s); B.sp("<|content_invoke_tool_json|>");
                std::string body = "{\"name\":" + fn["name"].dump(true, true) + ",\"args\":{";
                std::vector<const std::pair<std::string, JV>*> kv;
                for (const auto& p : args.o) kv.push_back(&p);
                std::stable_sort(kv.begin(), kv.end(), [](auto* x, auto* y) { return x->first < y->first; });
                for (size_t i = 0; i < kv.size(); ++i) {
                    if (i) body += ",";
                    body += JV::str(kv[i]->first).dump() + ":" + kv[i]->second.dump(true, false);
                }
                body += "}}";
                B.t(body);
                B.sp("<|end_message|>");
            }
        }
        if (asst) B.sp("<|content_model_end_sampling|>");
        if (!B.ok) { err = B.err; return false; }
    }
    if (!effort_emitted) emit_effort();
    // generation prompt: none (the model opens its own channels), except when thinking is disabled and no tools are
    // declared: pre-open the text channel
    if (eff == 0.0 && !has_tools) { B.sp("<|message_model|>"); B.sp("<|content_text|>"); }
    B.flush();
    if (!B.ok) { err = B.err; return false; }
    return true;
}

std::vector<int32_t> encode_with_specials(const Tokenizer& tk, const std::string& text) {
    std::vector<int32_t> out;
    size_t p = 0, run = 0;
    while (p < text.size()) {
        if (text.compare(p, 2, "<|") == 0) {
            const size_t e = text.find("|>", p + 2);
            if (e != std::string::npos) {
                const int32_t id = tk.special(text.substr(p, e + 2 - p));
                if (id >= 0) {
                    if (p > run) { auto ids = tk.encode(text.substr(run, p - run)); out.insert(out.end(), ids.begin(), ids.end()); }
                    out.push_back(id);
                    p = run = e + 2;
                    continue;
                }
            }
        }
        ++p;
    }
    if (run < text.size()) { auto ids = tk.encode(text.substr(run)); out.insert(out.end(), ids.begin(), ids.end()); }
    return out;
}

// ---------------------------------------------------------------- streaming output parser
ChatStream::ChatStream(const Tokenizer& tk, bool pre_opened_text) : tk_(tk) {
    msg_model_ = tk.special("<|message_model|>");
    c_think_ = tk.special("<|content_thinking|>");
    c_text_ = tk.special("<|content_text|>");
    c_tjson_ = tk.special("<|content_invoke_tool_json|>");
    c_ttext_ = tk.special("<|content_invoke_tool_text|>");
    c_xml_ = tk.special("<|content_xml|>");
    end_msg_ = tk.special("<|end_message|>");
    end_samp_ = tk.special("<|content_model_end_sampling|>");
    eot_ = tk.special("<|endoftext|>");
    if (pre_opened_text) st_ = Text;
}

void ChatStream::emit_text(std::vector<ChatEvent>& ev, bool final) {
    // emit the longest complete UTF-8 prefix
    size_t n = pending_.size();
    if (!final) {
        size_t i = n;
        int back = 0;
        while (i > 0 && back < 4) {
            const uint8_t c = (uint8_t) pending_[i - 1];
            if ((c & 0xC0) != 0x80) {   // lead byte (or ASCII) at i-1
                const int need = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
                if ((int) (n - (i - 1)) < need) n = i - 1;
                break;
            }
            --i; ++back;
        }
    }
    if (n == 0) return;
    const ChatEvent::Kind k = st_ == Think ? ChatEvent::Reasoning : ChatEvent::Content;
    ev.push_back(ChatEvent{k, pending_.substr(0, n), {}});
    pending_.erase(0, n);
}

void ChatStream::flush(std::vector<ChatEvent>& ev) {
    if ((st_ == Think || st_ == Text) && !pending_.empty()) emit_text(ev, true);
}

bool ChatStream::feed(int32_t tok, std::vector<ChatEvent>& ev) {
    if (st_ == Done) return false;
    if (tok == end_samp_ || tok == eot_) {
        flush(ev);
        if (st_ == ToolJson || st_ == ToolText) {   // unterminated tool call: emit what we have
            ev.push_back(ChatEvent{ChatEvent::ToolCall, header_, st_ == ToolJson ? body_ : JV::str(body_).dump()});
            ++ntool_;
        }
        ev.push_back(ChatEvent{ChatEvent::End, {}, {}});
        st_ = Done;
        return false;
    }
    if (tok == msg_model_) {
        flush(ev);
        st_ = Header; header_.clear();
        return true;
    }
    if (tok == end_msg_) {
        flush(ev);
        if (st_ == ToolJson || st_ == ToolText) {
            std::string name = header_, args = "{}";
            if (st_ == ToolJson) {
                try {
                    const JV j = JV::parse(body_);
                    if (j["name"].is_str()) name = j["name"].s;
                    const JV& a = j.get("args") ? j["args"] : j["arguments"];
                    args = a.is_obj() ? a.dump(true, false) : JV::obj().dump();
                } catch (const std::exception&) {   // keep the raw text for the client
                    JV o = JV::obj(); o.set("raw", JV::str(body_)); args = o.dump();
                }
            } else {
                JV o = JV::obj(); o.set("text", JV::str(body_)); args = o.dump();
            }
            // trim the header name
            name.erase(0, name.find_first_not_of(" \t\n"));
            name.erase(name.find_last_not_of(" \t\n") + 1);
            ev.push_back(ChatEvent{ChatEvent::ToolCall, name, args});
            ++ntool_;
        }
        st_ = Idle;
        return true;
    }
    if (tok == c_think_) { flush(ev); st_ = Think; return true; }
    if (tok == c_text_) { flush(ev); st_ = Text; return true; }
    if (tok == c_tjson_) { st_ = ToolJson; body_.clear(); return true; }
    if (tok == c_ttext_) { st_ = ToolText; body_.clear(); return true; }
    if (tok == c_xml_) { st_ = ToolText; body_.clear(); return true; }
    if (tk_.is_special(tok)) return true;   // other control tokens carry no text
    const std::string bytes = tk_.decode(tok);
    switch (st_) {
        case Header: header_ += bytes; break;
        case ToolJson: case ToolText: body_ += bytes; break;
        case Think: case Text: pending_ += bytes; emit_text(ev, false); break;
        case Idle: st_ = Text; pending_ += bytes; emit_text(ev, false); break;   // bare text outside a channel
        case Done: break;
    }
    return true;
}

}  // namespace duet
