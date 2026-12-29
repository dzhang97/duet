// chat_format.h - per-model chat formats: prompt rendering (OpenAI-style messages -> tokens) and streaming output parsers.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "chat.h"
#include "jsonv.h"
#include "tokenizer.h"

namespace duet {

class ChatParser {
public:
    virtual ~ChatParser() = default;
    // feed one generated token; appends events. Returns false once generation should stop.
    virtual bool feed(int32_t tok, std::vector<ChatEvent>& ev) = 0;
    virtual void flush(std::vector<ChatEvent>& ev) = 0;
};

class ChatFormat {
public:
    virtual ~ChatFormat() = default;
    virtual const char* name() const = 0;
    virtual bool render(const Tokenizer& tk, const JV& messages, const JV& tools, const JV& reasoning_effort,
                        std::vector<int32_t>& out, std::string& err) const = 0;
    // parser for the output that follows `prompt` (as rendered by render())
    virtual std::unique_ptr<ChatParser> parser(const Tokenizer& tk, const std::vector<int32_t>& prompt, const JV& tools) const = 0;
    // raw completions: end of generation
    virtual bool is_end(const Tokenizer& tk, int32_t tok) const { return tok == tk.eos(); }
    // start of the prompt's final turn (the generation prompt), which the next request of the conversation renders
    // differently (its assistant turn replaces it): the server keeps a checkpoint there as well. 0: none.
    virtual size_t turn_start(const Tokenizer&, const std::vector<int32_t>&) const { return 0; }
    // end of the leading system block (system prompt + tool declarations): conversations that share it (an agent's new
    // sessions) reuse a parked state there. 0: none.
    virtual size_t prefix_end(const Tokenizer&, const std::vector<int32_t>&) const { return 0; }
};

std::unique_ptr<ChatFormat> make_inkling_format();
std::unique_ptr<ChatFormat> make_qwen_format();
std::unique_ptr<ChatFormat> make_qwen4_format();
std::unique_ptr<ChatFormat> make_glimmer_format();

// Qwen3.5+ chat template (tokenizer.chat_template of the qwen35 GGUFs), exposed for tests
bool render_qwen(const Tokenizer& tk, const JV& messages, const JV& tools, const JV& reasoning_effort, std::vector<int32_t>& out,
                 std::string& err, std::string* text_out = nullptr);
// Qwen4 chat template (tokenizer.chat_template of the qwen4exp GGUFs)
bool render_qwen4(const Tokenizer& tk, const JV& messages, const JV& tools, const JV& reasoning_effort, std::vector<int32_t>& out,
                  std::string& err, std::string* text_out = nullptr);
// Muse Glimmer 1.5 chat template
bool render_glimmer(const Tokenizer& tk, const JV& messages, const JV& tools, const JV& reasoning_effort, std::vector<int32_t>& out,
                    std::string& err, std::string* text_out = nullptr);

}  // namespace duet
