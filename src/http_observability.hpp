// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "http_server.hpp"
#include "json_mini.hpp"

#include <array>
#include <charconv>
#include <iterator>
#include <span>
#include <set>

namespace xe2 {

inline bool parse_token_ids(const JsonVal& array, size_t vocab, std::vector<int32_t>& ids, std::string& err) {
    if (array.type != JsonVal::Array) {
        err = "Expected an array of token IDs";
        return false;
    }
    ids.clear();
    ids.reserve(array.arr.size());
    for (size_t i = 0; i < array.arr.size(); ++i) {
        const auto& id = array.arr[i];
        if (id.type != JsonVal::Number || !id.is_int || id.i64 < 0 ||
            (uint64_t)id.i64 >= vocab || id.i64 > std::numeric_limits<int32_t>::max()) {
            err = "Invalid token ID at index " + std::to_string(i);
            return false;
        }
        ids.push_back((int32_t)id.i64);
    }
    return true;
}

inline bool parse_completion_prompt(const Tokenizer& tok, const JsonVal& body, bool allow_ids,
                                    std::vector<int32_t>& ids, std::string& error) {
    if (!body.has("prompt")) {
        error = "Missing 'prompt'";
        return false;
    }
    const auto& prompt = body.at("prompt");
    if (prompt.type == JsonVal::String) {
        ids = tok.encode(prompt.as_str(), /*add_bos=*/false);
        return true;
    }
    if (allow_ids && prompt.type == JsonVal::Array) return parse_token_ids(prompt, tok.vocab_size(), ids, error);
    error = allow_ids ? "prompt must be a string or token-ID array" : "prompt must be a string";
    return false;
}

inline std::string tokenize_result(const std::vector<int32_t>& ids, int max_model_len, int compact_at_tokens = 0) {
    const int count = (int)ids.size();
    const int remaining = (max_model_len > count) ? (max_model_len - count) : 0;
    const bool fits = (max_model_len <= 0) || (count < max_model_len);
    const bool compact_rec = (compact_at_tokens > 0 && count >= compact_at_tokens);
    std::string result = "{\"count\":" + std::to_string(count) +
                         ",\"max_model_len\":" + std::to_string(max_model_len) +
                         ",\"remaining_tokens\":" + std::to_string(remaining) +
                         ",\"fits\":" + (fits ? "true" : "false") +
                         ",\"compact_at_tokens\":" +
                         (compact_at_tokens > 0 ? std::to_string(compact_at_tokens) : std::string("null")) +
                         ",\"compact_recommended\":" + (compact_rec ? "true" : "false") +
                         ",\"tokens\":[";
    bool comma = false;
    for (int32_t id : ids) {
        if (comma) result += ',';
        result += std::to_string(id);
        comma = true;
    }
    return result + "]}";
}

inline std::string detokenize_result(const Tokenizer& tok, const std::vector<int32_t>& ids,
                                    bool skip_special_tokens = false) {
    Tokenizer::StreamDecoder dec(tok, skip_special_tokens);
    std::string text;
    for (int id : ids) text += dec.push(id);
    text += dec.finish();
    return "{\"prompt\":" + json_escape(text) + "}";
}

inline bool make_detokenize_response(const Tokenizer& tok, const JsonVal& body,
                                     std::string& response, std::string& error) {
    if (!body.has("tokens")) {
        error = "Missing 'tokens' array";
        return false;
    }
    std::vector<int32_t> ids;
    if (!parse_token_ids(body.at("tokens"), tok.vocab_size(), ids, error)) return false;
    bool skip_special_tokens = false;
    if (body.has("skip_special_tokens")) {
        const auto& value = body.at("skip_special_tokens");
        if (value.type != JsonVal::Bool) {
            error = "skip_special_tokens must be a boolean";
            return false;
        }
        skip_special_tokens = value.b;
    }
    response = detokenize_result(tok, ids, skip_special_tokens);
    return true;
}

inline bool parse_logprobs(const JsonVal& body, bool chat, SamplingParams& p, std::string& error) {
    const auto top_count = [](const JsonVal& val) {
        return val.type == JsonVal::Number && val.is_int && val.i64 >= 0 && val.i64 <= 20;
    };
    bool enabled = p.reports_logprobs();
    if (body.has("logprobs") && body.at("logprobs").type != JsonVal::Null) {
        const auto& val = body.at("logprobs");
        if (val.type == JsonVal::Bool) {
            enabled = val.b;
            p.logprob_top = val.b ? 0 : -1;
        } else if (!chat && top_count(val)) {
            p.logprob_top = (int)val.i64;
            enabled = true;
        } else {
            error = chat ? "logprobs must be a boolean" : "logprobs must be a boolean or integer in 0..20";
            return false;
        }
    }
    if (body.has("top_logprobs") && body.at("top_logprobs").type != JsonVal::Null) {
        const auto& val = body.at("top_logprobs");
        if (!top_count(val) || !enabled) {
            error = "top_logprobs must be an integer in 0..20 and requires logprobs";
            return false;
        }
        p.logprob_top = (int)val.i64;
    }
    return true;
}

inline std::string probability_json(double p) {
    std::array<char, 40> buffer{};
    const auto result = std::to_chars(buffer.data(), buffer.data() + buffer.size(), p);
    return result.ec == std::errc{} && std::isfinite(p) ? std::string(buffer.data(), result.ptr) : "null";
}

inline std::string token_display(const Tokenizer& tok, int id) {
    Tokenizer::StreamDecoder dec(tok, false, false);
    auto text = dec.push(id);
    return text + dec.finish();
}

inline std::string token_with_bytes_json(const Tokenizer& tok, int id, double p) {
    const auto raw = tok.decode_token_raw(id);
    std::string result = "{\"token\":" + json_escape(token_display(tok, id)) +
                         ",\"logprob\":" + probability_json(p) + ",\"bytes\":[";
    bool comma = false;
    for (unsigned char byte : raw) {
        if (comma) result += ',';
        result += std::to_string(byte);
        comma = true;
    }
    return result + "]";
}

struct HttpLogprob {
    TokenLogprobInfo info;
    size_t offset = 0;
};

inline std::string format_logprobs(const Tokenizer& tok, std::span<const HttpLogprob> tokens, bool chat) {
    std::string content, text, chosen, alternatives, offsets, ids;
    bool first = true;
    for (const auto& row : tokens) {
        const auto& p = row.info;
        if (chat) {
            if (!first) content += ',';
            content += token_with_bytes_json(tok, p.token, p.logprob) + ",\"top_logprobs\":[";
            bool comma = false;
            for (const auto& [id, value] : p.top) {
                if (comma) content += ',';
                content += token_with_bytes_json(tok, id, value) + '}';
                comma = true;
            }
            content += "]}";
        } else {
            if (!first) {
                text += ',';
                chosen += ',';
                alternatives += ',';
                ids += ',';
                offsets += ',';
            }
            text += json_escape(token_display(tok, p.token));
            ids += std::to_string(p.token);
            chosen += probability_json(p.logprob);
            offsets += std::to_string(row.offset);
            alternatives += '{';
            std::set<std::string> seen;
            for (const auto& [id, value] : p.top) {
                auto token = token_display(tok, id);
                if (seen.contains(token)) continue;
                if (!seen.empty()) alternatives += ',';
                seen.insert(token);
                alternatives += json_escape(token) + ':' + probability_json(value);
            }
            alternatives += '}';
        }
        first = false;
    }
    if (chat) return "{\"content\":[" + content + "]}";
    return "{\"tokens\":[" + text + "],\"token_ids\":[" + ids + "],\"token_logprobs\":[" + chosen + "],\"top_logprobs\":[" +
           alternatives + "],\"text_offset\":[" + offsets + "]}";
}

inline size_t utf8_token_characters(std::string_view raw) {
    size_t n = 0;
    for (unsigned char byte : raw) n += (byte & 0xC0) != 0x80;
    return n;
}

// Decoders and stop filters may buffer a token across several callbacks. Keep its
// report until a text or tool delta is ready, so SSE never emits a report alone.
class HttpLogprobReports {
    std::vector<HttpLogprob> pending_, delivered_;
    size_t offset_ = 0;

public:
    void record(const TokenLogprobInfo* info, std::string_view bytes) {
        if (!info) return;
        pending_.push_back({*info, offset_});
        offset_ += utf8_token_characters(bytes);
    }

    std::string deliver(const Tokenizer& tok, bool chat, bool stream) {
        if (pending_.empty()) return {};
        std::string field;
        if (stream) field = ",\"logprobs\":" + format_logprobs(tok, pending_, chat);
        else delivered_.insert(delivered_.end(), std::make_move_iterator(pending_.begin()),
                               std::make_move_iterator(pending_.end()));
        pending_.clear();
        return field;
    }

    std::string response_field(const Tokenizer& tok, bool chat) const {
        return ",\"logprobs\":" + format_logprobs(tok, delivered_, chat);
    }
};

} // namespace xe2
