// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Token-id dump for tests/test_dsv41_tokenizer.py: the native tokenizer and the deepseek_v41 chat template against the
// Hugging Face tokenizer and chat_template.jinja.
//   dsv41_tok_dump <tokenizer_dir> <records_file>
// Records are separated by 0x1E. A plain record is encoded as text (special tokens allowed). A record starting with
// "\x1DT" (thinking) or "\x1DC" (chat mode) is a conversation: fields separated by 0x1F, each "role=content", rendered
// with add_generation_prompt. Prints one line of comma-separated ids per record.
#include "tokenizer.hpp"

#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>


static std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> out;
    size_t p = 0;
    for (;;) {
        const size_t q = s.find(sep, p);
        out.push_back(s.substr(p, q == std::string::npos ? std::string::npos : q - p));
        if (q == std::string::npos) return out;
        p = q + 1;
    }
}

int main(int argc, char** argv) {
    if (argc != 3) { std::fprintf(stderr, "usage: %s <tokenizer_dir> <records_file>\n", argv[0]); return 2; }
    Tokenizer tok;
    if (!tok.load(argv[1])) { std::fprintf(stderr, "cannot load tokenizer from %s\n", argv[1]); return 1; }
    std::ifstream f(argv[2], std::ios::binary);
    const std::string all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    for (const auto& rec : split(all, '\x1E')) {
        std::vector<int32_t> ids;
        if (rec.size() >= 2 && rec[0] == '\x1D') {
            std::vector<ChatMessage> msgs;
            for (const auto& fld : split(rec.substr(2), '\x1F')) {
                const size_t eq = fld.find('=');
                ChatMessage m;
                m.role = fld.substr(0, eq);
                m.content = fld.substr(eq + 1);
                msgs.push_back(m);
            }
            ChatTemplateOptions o;
            o.add_generation_prompt = true;
            o.enable_thinking = rec[1] == 'T';
            o.effort = o.enable_thinking ? ThinkEffort::High : ThinkEffort::Off;
            ids = tok.encode_chat("deepseek_v41", msgs, o);
        } else {
            ids = tok.encode(rec, false);
        }
        for (size_t i = 0; i < ids.size(); ++i) std::printf(i ? ",%d" : "%d", ids[i]);
        std::printf("\n");
    }
    return 0;
}
