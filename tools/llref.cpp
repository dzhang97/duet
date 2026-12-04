// llref - reference logits from llama.cpp (links llama.cpp-p100's libllama; not part of the duet build).
//   llref <model.gguf> <ids.txt> <out.bin> <first> [n_ctx]
// ids.txt: whitespace-separated token ids. Writes logits (float32, vocab per row) of positions [first, n) after one
// batched forward of all n tokens; header: int32 n_rows, int32 vocab, int32 first.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>
#include "llama.h"

int main(int argc, char** argv) {
    if (argc < 5) { std::fprintf(stderr, "usage: llref model.gguf ids.txt out.bin first [n_ctx]\n"); return 2; }
    std::vector<llama_token> ids;
    { std::ifstream f(argv[2]); for (int v; f >> v;) ids.push_back(v); }
    const int first = std::atoi(argv[4]);
    const int n = (int) ids.size();
    const int n_ctx = argc > 5 ? std::atoi(argv[5]) : ((n + 255) / 256) * 256;
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    mp.split_mode = std::getenv("LLREF_LAYER") ? LLAMA_SPLIT_MODE_LAYER : LLAMA_SPLIT_MODE_TENSOR;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    if (!model) { std::fprintf(stderr, "load failed\n"); return 1; }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx; cp.n_batch = n; cp.n_ubatch = std::min(n, std::getenv("LLREF_UBATCH") ? std::atoi(std::getenv("LLREF_UBATCH")) : 2048);
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = GGML_TYPE_F16; cp.type_v = GGML_TYPE_F16;
    llama_context* ctx = llama_init_from_model(model, cp);
    if (!ctx) { std::fprintf(stderr, "context failed\n"); return 1; }
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_batch b = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; ++i) {
        b.token[i] = ids[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = i >= first;
    }
    b.n_tokens = n;
    if (llama_decode(ctx, b) != 0) { std::fprintf(stderr, "decode failed\n"); return 1; }
    FILE* out = std::fopen(argv[3], "wb");
    const int rows = n - first;
    std::fwrite(&rows, 4, 1, out); std::fwrite(&vocab, 4, 1, out); std::fwrite(&first, 4, 1, out);
    for (int i = first; i < n; ++i) std::fwrite(llama_get_logits_ith(ctx, i), 4, vocab, out);
    std::fclose(out);
    std::fprintf(stderr, "wrote %d rows x %d\n", rows, vocab);
    llama_batch_free(b); llama_free(ctx); llama_model_free(model);
    return 0;
}
