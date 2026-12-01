// tokenizer.h - byte-level BPE loaded from a GGUF's tokenizer metadata. Pre-tokenizers: GPT-4o / o200k (Inkling) and
// Qwen3.5+ (tokenizer.ggml.pre = "qwen35").
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace duet {

class Tokenizer {
public:
    bool load_gguf(const std::string& path, std::string& err);
    // plain text -> ids (special-token strings in the text are NOT recognised)
    std::vector<int32_t> encode(const std::string& text) const;
    // id of a special (control) token such as "<|end_message|>", -1 if unknown
    int32_t special(const std::string& name) const;
    bool is_special(int32_t id) const { return id >= 0 && id < (int32_t) types_.size() && types_[id] == 3; }
    // raw bytes of a token (special tokens decode to their text)
    std::string decode(int32_t id) const;
    std::string decode(const std::vector<int32_t>& ids) const;
    int32_t n_vocab() const { return (int32_t) tokens_.size(); }
    int32_t eos() const { return eos_; }
    int32_t bos() const { return bos_; }
    bool add_bos() const { return add_bos_; }
    const std::string& chat_template() const { return chat_template_; }

    // pre-tokenizer pieces (exposed for tests)
    std::vector<std::string> pretokenize(const std::string& text) const;

private:
    std::vector<std::string> tokens_;       // GPT-2 byte-mapped strings
    std::vector<int32_t> types_;
    std::unordered_map<std::string, int32_t> vocab_;     // non-special tokens
    std::unordered_map<std::string, int32_t> specials_;
    std::unordered_map<std::string, int32_t> merge_rank_; // "a\x01b" -> rank
    std::vector<std::string> byte_to_str_;  // byte -> mapped UTF-8 string
    std::unordered_map<std::string, uint8_t> str_to_byte_;
    int32_t eos_ = -1;
    bool ignore_merges_ = true;
    enum class Pre { O200K, QWEN35 } pre_ = Pre::O200K;
    std::vector<std::string> pretokenize_qwen35(const std::string& text) const;
    std::string chat_template_;
    int32_t bos_ = -1;
    bool add_bos_ = false;
    mutable std::unordered_map<std::string, std::vector<int32_t>> cache_;
    void bpe(const std::string& mapped, std::vector<int32_t>& out) const;
};

}  // namespace duet
