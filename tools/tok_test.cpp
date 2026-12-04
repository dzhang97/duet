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
    if (std::string(argv[2]) == "--text") {   // ids (whitespace separated) of a file -> text
        std::vector<int32_t> ids;
        std::stringstream in(slurp(argv[3]));
        for (int v; in >> v;) ids.push_back(v);
        std::printf("%s\n", tk.decode(ids).c_str());
        return 0;
    }
    if (std::string(argv[2]) == "--ids" || std::string(argv[2]) == "--sids") {
        // --sids: <|name|>, <think>, </think> spans that name special tokens become those tokens
        const std::string text = slurp(argv[3]);
        std::vector<int32_t> ids;
        if (std::string(argv[2]) == "--ids") ids = tk.encode(text);
        else {
            size_t a = 0;
            while (a < text.size()) {
                size_t best = std::string::npos, blen = 0; int32_t bid = -1;
                for (size_t i = a; i < text.size() && best == std::string::npos; ++i) {
                    if (text[i] != '<') continue;
                    const size_t e = text.find('>', i);
                    if (e == std::string::npos) break;
                    const int32_t id = tk.special(text.substr(i, e - i + 1));
                    if (id >= 0) { best = i; blen = e - i + 1; bid = id; }
                }
                const size_t stop = best == std::string::npos ? text.size() : best;
                if (stop > a) { const auto part = tk.encode(text.substr(a, stop - a)); ids.insert(ids.end(), part.begin(), part.end()); }
                if (best == std::string::npos) break;
                ids.push_back(bid);
                a = best + blen;
            }
        }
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
