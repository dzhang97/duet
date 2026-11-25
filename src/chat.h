// chat.h - Inkling-2 chat format: native rendering of the model's chat template (OpenAI-style messages -> tokens) and a
// streaming parser for its channel tokens (thinking / text / tool calls).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "jsonv.h"
#include "tokenizer.h"

namespace duet {

// Renders exactly what the model's Jinja template produces. Special tokens come only from the template itself (message
// text is never scanned for special-token strings). `reasoning_effort`: null, a level name or a number in [0, 0.99].
// When effort resolves to "none" and no tools are declared, the prompt pre-opens <|message_model|><|content_text|>.
bool render_chat(const Tokenizer& tk, const JV& messages, const JV& tools, const JV& reasoning_effort,
                 std::vector<int32_t>& out, std::string& err);

// Raw completion prompt: special-token strings in the text ARE recognised.
std::vector<int32_t> encode_with_specials(const Tokenizer& tk, const std::string& text);

struct ChatEvent {
    enum Kind { Reasoning, Content, ToolCall, End } kind;
    std::string text;       // delta text (Reasoning / Content), tool name (ToolCall)
    std::string args_json;  // ToolCall arguments (compact JSON object)
};

class ChatStream {
public:
    explicit ChatStream(const Tokenizer& tk, bool pre_opened_text = false);
    // feed one generated token; appends events. Returns false once generation should stop (end of sampling).
    bool feed(int32_t tok, std::vector<ChatEvent>& ev);
    void flush(std::vector<ChatEvent>& ev);    // emit any buffered text
    int tool_calls() const { return ntool_; }

private:
    enum State { Idle, Header, Think, Text, ToolJson, ToolText, Done } st_ = Idle;
    const Tokenizer& tk_;
    std::string pending_;   // bytes not yet emitted (incomplete UTF-8 tail)
    std::string header_, body_;
    int ntool_ = 0;
    int32_t msg_model_, c_think_, c_text_, c_tjson_, c_ttext_, c_xml_, end_msg_, end_samp_, eot_;
    void emit_text(std::vector<ChatEvent>& ev, bool final);
};

}  // namespace duet
