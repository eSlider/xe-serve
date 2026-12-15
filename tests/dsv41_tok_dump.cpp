// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Token-id dump for tests/test_dsv41_tokenizer.py: the native tokenizer and the deepseek_v41 chat template against the
// Hugging Face tokenizer and chat_template.jinja.
//   dsv41_tok_dump <tokenizer_dir> <records_file>
// Records are separated by 0x1E. A plain record is encoded as text (special tokens allowed). A record starting with
// "\x1DT" (thinking) or "\x1DC" (chat mode) is a conversation: fields separated by 0x1F, each "role=content", rendered
// with add_generation_prompt. A record starting with "\x1DJ" is a JSON conversation:
//   {"mode": "T|L|X|N|C", "messages": [...OpenAI messages, arguments as objects...], "tools": [...], "tool_choice": ...}
// rendered the way the HTTP layer builds ChatTemplateOptions (tools as json_stringify_py). Prints one line of
// comma-separated ids per record.
#include "json_mini.hpp"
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

static void set_mode(char mode, ChatTemplateOptions& o) {
    o.add_generation_prompt = true;
    if (mode == 'C') {
        o.enable_thinking = false;
        o.effort = ThinkEffort::Off;
        return;
    }
    o.enable_thinking = true;
    if (mode == 'L') o.effort = ThinkEffort::Low;
    else if (mode == 'X') o.effort = ThinkEffort::XHigh;
    else if (mode == 'N') { o.effort = ThinkEffort::Low; o.effort_numeric = 25; }
    else o.effort = ThinkEffort::High;
}

static std::string str_of(const JsonVal& o, const char* k) {
    return o.has(k) && o.at(k).type == JsonVal::String ? o.at(k).str : std::string();
}

static std::vector<int32_t> json_record(const Tokenizer& tok, const std::string& text) {
    const JsonVal rec = JsonParser::parse_document(text, false, JsonParser::Order::All);
    ChatTemplateOptions o;
    set_mode(str_of(rec, "mode")[0], o);
    std::vector<ChatMessage> msgs;
    for (const auto& jm : rec.at("messages").arr) {
        ChatMessage m;
        m.role = str_of(jm, "role");
        m.content = str_of(jm, "content");
        m.reasoning = str_of(jm, "reasoning_content");
        m.tool_call_id = str_of(jm, "tool_call_id");
        if (jm.has("tool_calls")) {
            for (const auto& jc : jm.at("tool_calls").arr) {
                const JsonVal& fn = jc.at("function");
                m.tool_calls.push_back({str_of(jc, "id"), str_of(fn, "name"), json_stringify_ordered(fn.at("arguments"))});
            }
        }
        msgs.push_back(std::move(m));
    }
    if (rec.has("tools"))
        for (const auto& t : rec.at("tools").arr) o.tools_json.push_back(json_stringify_py(t));
    if (rec.has("tool_choice")) {
        const JsonVal& tc = rec.at("tool_choice");
        if (tc.type == JsonVal::String) {
            o.tool_choice_mode = tc.str;
        } else {
            o.tool_choice_mode = "function";
            o.tool_choice_name = tc.at("function").at("name").str;
        }
    }
    return tok.encode_chat("deepseek_v41", msgs, o);
}

int main(int argc, char** argv) {
    if (argc != 3) { std::fprintf(stderr, "usage: %s <tokenizer_dir> <records_file>\n", argv[0]); return 2; }
    Tokenizer tok;
    if (!tok.load(argv[1])) { std::fprintf(stderr, "cannot load tokenizer from %s\n", argv[1]); return 1; }
    std::ifstream f(argv[2], std::ios::binary);
    const std::string all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    for (const auto& rec : split(all, '\x1E')) {
        std::vector<int32_t> ids;
        if (rec.size() >= 2 && rec[0] == '\x1D' && rec[1] == 'J') {
            ids = json_record(tok, rec.substr(2));
        } else if (rec.size() >= 2 && rec[0] == '\x1D') {
            std::vector<ChatMessage> msgs;
            for (const auto& fld : split(rec.substr(2), '\x1F')) {
                const size_t eq = fld.find('=');
                ChatMessage m;
                m.role = fld.substr(0, eq);
                m.content = fld.substr(eq + 1);
                msgs.push_back(m);
            }
            ChatTemplateOptions o;
            set_mode(rec[1], o);
            ids = tok.encode_chat("deepseek_v41", msgs, o);
        } else {
            ids = tok.encode(rec, false);
        }
        for (size_t i = 0; i < ids.size(); ++i) std::printf(i ? ",%d" : "%d", ids[i]);
        std::printf("\n");
    }
    return 0;
}
