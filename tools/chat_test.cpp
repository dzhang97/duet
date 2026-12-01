// chat_test <vocab.gguf> <request.json> : prints the Qwen-rendered prompt text and its token count
#include <cstdio>
#include <fstream>
#include <sstream>
#include "chat_format.h"
using namespace duet;
int main(int argc, char** argv) {
    Tokenizer tk; std::string err;
    if (!tk.load_gguf(argv[1], err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    std::ifstream f(argv[2]); std::stringstream ss; ss << f.rdbuf();
    JV req = JV::parse(ss.str());
    JV eff = req["reasoning_effort"];
    std::vector<int32_t> out; std::string text;
    if (!render_qwen(tk, req["messages"], req["tools"], eff, out, err, &text)) { std::fprintf(stderr, "render: %s\n", err.c_str()); return 1; }
    std::printf("%s", text.c_str());
    std::printf("\n----- %zu tokens; specials:", out.size());
    for (int32_t t : out) if (t >= 248044) std::printf(" %s", tk.decode(t).c_str());
    std::printf("\n");
}
