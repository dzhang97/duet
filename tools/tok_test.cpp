// tok_test - tokenizer checks.
//   tok_test <vocab.gguf> <cases.inp> <cases.out>   llama.cpp vocab test vectors (cases separated by __ggml_vocab_test__)
//   tok_test <vocab.gguf> --ids <file>              print the ids of a file's text, space separated
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "tokenizer.h"

static std::string slurp(const char* path) {
    std::ifstream f(path, std::ios::binary);
    std::stringstream ss; ss << f.rdbuf();
    return ss.str();
}

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: tok_test vocab.gguf cases.inp cases.out | vocab.gguf --ids file\n"); return 2; }
    duet::Tokenizer tk;
    std::string err;
    if (!tk.load_gguf(argv[1], err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    if (std::string(argv[2]) == "--ids") {
        const auto ids = tk.encode(slurp(argv[3]));
        for (size_t i = 0; i < ids.size(); ++i) std::printf(i ? " %d" : "%d", ids[i]);
        std::printf("\n");
        return 0;
    }
    const std::string inp = slurp(argv[2]);
    const std::string sep = "\n__ggml_vocab_test__\n";
    std::vector<std::string> cases;
    for (size_t p = 0;;) {
        const size_t q = inp.find(sep, p);
        if (q == std::string::npos) break;
        cases.push_back(inp.substr(p, q - p));
        p = q + sep.size();
    }
    std::ifstream out(argv[3]);
    std::string line;
    int bad = 0, n = 0;
    for (const auto& text : cases) {
        if (!std::getline(out, line)) break;
        std::vector<int32_t> want;
        std::istringstream ls(line);
        for (int v; ls >> v;) want.push_back(v);
        const auto got = tk.encode(text);
        ++n;
        if (got != want) {
            ++bad;
            std::printf("MISMATCH case %d: \"%s\"\n  want:", n, text.c_str());
            for (int v : want) std::printf(" %d", v);
            std::printf("\n  got: ");
            for (int v : got) std::printf(" %d", v);
            std::printf("\n");
        }
    }
    std::printf("%d/%d cases match\n", n - bad, n);
    return bad ? 1 : 0;
}
