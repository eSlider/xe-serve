// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

struct JsonVal {
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    bool b = false;
    bool is_int = false;
    double num = 0.0;
    int64_t i64 = 0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;
    // Order of the keys of an Object. JsonParser records each key once, at its first occurrence, and only when asked
    // (JsonParser::Order); the XML tool-call branch of parse_tool_call_body fills it by hand and may list a repeated
    // parameter again, which json_stringify_ordered emits once; other objects leave it empty.
    // `obj` stays the source of truth: json_stringify() still emits sorted keys, and the order is read by
    // json_stringify_ordered() and by the Qwen4 render in tokenizer.cpp (tool-call `arguments`, where the key order
    // the model generated must survive a client round trip so the re-rendered prompt matches).
    std::vector<std::string> key_order;

    bool has(const std::string& k) const { return type == Object && obj.count(k) > 0; }
    const JsonVal& at(const std::string& k) const {
        auto it = obj.find(k);
        if (it == obj.end()) throw std::runtime_error("JSON missing key: " + k);
        return it->second;
    }
    int64_t as_int(int64_t def = 0) const { return type == Number ? i64 : def; }
    double as_double(double def = 0.0) const { return type == Number ? num : def; }
    bool as_bool(bool def = false) const { return type == Bool ? b : def; }
    const std::string& as_str() const { return str; }

    // Strict accessors for untrusted headers. as_int(def) silently returns `def` for a non-number and
    // silently truncates a fractional number (128.9 -> 128); a checkpoint header must fail closed instead.
    bool is_integral_number() const {
        if (type != Number) return false;
        if (is_int) return true;
        return std::isfinite(num) && std::floor(num) == num &&
               num >= -9223372036854775808.0 && num < 9223372036854775808.0;
    }
    int64_t req_int(const std::string& what) const {
        if (!is_integral_number()) throw std::runtime_error("JSON field '" + what + "' must be an integer");
        return i64;
    }
};

inline void json_append_utf8(std::string& out, uint32_t cp) {
    // Replace lone UTF-16 surrogates or out-of-range codepoints with U+FFFD
    if ((cp >= 0xD800 && cp <= 0xDFFF) || cp > 0x10FFFF) cp = 0xFFFD;
    if (cp < 0x80) {
        out.push_back((char)cp);
    } else if (cp < 0x800) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

class JsonParser {
    static constexpr int kMaxDepth = 128;

public:
    // Which objects record their key order in JsonVal::key_order. Default None: nothing is recorded (headers,
    // configs, ...). All: every object (a string holding one tool call's `arguments`). Arguments: only the
    // objects below an `arguments` key or below an `input` key whose value is an object (a request body or a
    // `{"name":...,"arguments":{...}}` tool call that carries tool-call arguments).
    enum class Order { None, All, Arguments };

private:
    JsonParser(const char* s, size_t n) : s_(s), n_(n), p_(0) {}
    const char* s_;
    size_t n_, p_ = 0;
    bool unique_fields_ = false;
    Order order_ = Order::None;

    void skip_ws() {
        while (p_ < n_ && (s_[p_] == ' ' || s_[p_] == '\n' || s_[p_] == '\r' || s_[p_] == '\t')) ++p_;
    }
    char peek() { skip_ws(); return p_ < n_ ? s_[p_] : '\0'; }

    static uint32_t parse_hex4(const char* ptr) {
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = ptr[i];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
            else throw std::runtime_error("JSON invalid hex digit in \\u escape");
        }
        return v;
    }

    std::string parse_str() {
        skip_ws();
        if (p_ >= n_ || s_[p_] != '"') throw std::runtime_error("JSON expected string");
        ++p_;
        std::string out;
        while (p_ < n_ && s_[p_] != '"') {
            if (s_[p_] == '\\') {
                ++p_;
                if (p_ >= n_) throw std::runtime_error("JSON unterminated escape");
                char c = s_[p_++];
                switch (c) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (p_ + 4 > n_) throw std::runtime_error("JSON bad \\u");
                        uint32_t cp = parse_hex4(s_ + p_);
                        p_ += 4;
                        if (cp >= 0xD800 && cp <= 0xDBFF && p_ + 6 <= n_ && s_[p_] == '\\' && s_[p_ + 1] == 'u') {
                            uint32_t lo = parse_hex4(s_ + p_ + 2);
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                p_ += 6;
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            } else {
                                cp = 0xFFFD;
                            }
                        } else if (cp >= 0xD800 && cp <= 0xDFFF) {
                            cp = 0xFFFD;
                        }
                        json_append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(c); break;
                }
            } else {
                out.push_back(s_[p_++]);
            }
        }
        if (p_ >= n_ || s_[p_] != '"') throw std::runtime_error("JSON unterminated string");
        ++p_;
        return out;
    }

    JsonVal parse_val(int depth, bool rec = false) {
        if (depth > kMaxDepth) throw std::runtime_error("JSON maximum nesting depth exceeded");
        char c = peek();
        if (c == '"') { JsonVal v; v.type = JsonVal::String; v.str = parse_str(); return v; }
        if (c == '{') {
            ++p_;
            JsonVal v; v.type = JsonVal::Object;
            if (peek() == '}') { ++p_; return v; }
            while (true) {
                std::string k = parse_str();
                if (peek() != ':') throw std::runtime_error("JSON expected :");
                ++p_;
                bool child_rec = rec;
                if (order_ == Order::Arguments && (k == "arguments" || (k == "input" && peek() == '{'))) child_rec = true;
                // Duplicate key: the first value wins, as before (emplace never overwrote).
                auto [it, new_field] = v.obj.try_emplace(std::move(k));
                if (unique_fields_ && !new_field) throw std::runtime_error("JSON duplicate object key");
                if (new_field && rec) v.key_order.push_back(it->first);
                JsonVal val = parse_val(depth + 1, child_rec);
                if (new_field) it->second = std::move(val);
                char sep = peek();
                if (sep == ',') { ++p_; continue; }
                if (sep == '}') { ++p_; break; }
                throw std::runtime_error("JSON expected , or }");
            }
            return v;
        }
        if (c == '[') {
            ++p_;
            JsonVal v; v.type = JsonVal::Array;
            if (peek() == ']') { ++p_; return v; }
            while (true) {
                v.arr.push_back(parse_val(depth + 1, rec));
                char sep = peek();
                if (sep == ',') { ++p_; continue; }
                if (sep == ']') { ++p_; break; }
                throw std::runtime_error("JSON expected , or ]");
            }
            return v;
        }
        if (c == 't' && p_ + 4 <= n_ && std::memcmp(s_ + p_, "true", 4) == 0) { p_ += 4; JsonVal v; v.type = JsonVal::Bool; v.b = true; return v; }
        if (c == 'f' && p_ + 5 <= n_ && std::memcmp(s_ + p_, "false", 5) == 0) { p_ += 5; JsonVal v; v.type = JsonVal::Bool; v.b = false; return v; }
        if (c == 'n' && p_ + 4 <= n_ && std::memcmp(s_ + p_, "null", 4) == 0) { p_ += 4; return JsonVal{}; }
        const size_t start = p_;
        const auto current = [&] { return p_ < n_ ? s_[p_] : '\0'; };
        const auto digits = [&] {
            const size_t start_digits = p_;
            while (current() >= '0' && current() <= '9') ++p_;
            if (p_ == start_digits) throw std::runtime_error("JSON expected number digit");
        };
        if (current() == '-') ++p_;
        if (current() == '0') ++p_;
        else digits();
        if (current() == '.') {
            ++p_;
            digits();
        }
        if (current() == 'e' || current() == 'E') {
            ++p_;
            if (current() == '+' || current() == '-') ++p_;
            digits();
        }
        std::string tok(s_ + start, p_ - start);
        JsonVal v; v.type = JsonVal::Number;
        v.num = std::strtod(tok.c_str(), nullptr);
        if (tok.find('.') != std::string::npos || tok.find('e') != std::string::npos || tok.find('E') != std::string::npos) {
            v.is_int = false;
            if (!std::isfinite(v.num) || v.num >= 9223372036854775808.0) v.i64 = std::numeric_limits<int64_t>::max();
            else if (v.num <= -9223372036854775808.0) v.i64 = std::numeric_limits<int64_t>::min();
            else v.i64 = (int64_t)v.num;
        } else {
            v.is_int = true;
            v.i64 = std::strtoll(tok.c_str(), nullptr, 10);
        }
        return v;
    }

public:
    static JsonVal parse(const char* data, size_t len) {
        JsonParser jp(data, len);
        return jp.parse_val(0);
    }
    static JsonVal parse(const std::string& s) { return parse(s.data(), s.size()); }
    // Whole-document parse: throws on a syntax error and on anything after the first value.
    // parse() stops at the end of the first value and ignores the rest, which is right for embedded
    // fragments but accepts `{"a":1} garbage` as a request body.
    static JsonVal parse_document(const std::string& s, bool unique_fields = false, Order order = Order::None) {
        JsonParser jp(s.data(), s.size());
        jp.unique_fields_ = unique_fields;
        jp.order_ = order;
        JsonVal v = jp.parse_val(0, order == Order::All);
        jp.skip_ws();
        if (jp.p_ != jp.n_) throw std::runtime_error("JSON unexpected data after the first value");
        return v;
    }
    static bool try_parse_strict(const std::string& s, JsonVal& out, bool unique_fields = false, Order order = Order::None) {
        try {
            out = parse_document(s, unique_fields, order);
            return true;
        } catch (...) {
            return false;
        }
    }
};

inline std::string json_stringify(const JsonVal& v) {
    switch (v.type) {
        case JsonVal::Null:
            return "null";
        case JsonVal::Bool:
            return v.b ? "true" : "false";
        case JsonVal::Number: {
            if (v.is_int) return std::to_string(v.i64);
            if (!std::isfinite(v.num)) return "null";
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.17g", v.num);
            return std::string(buf);
        }
        case JsonVal::String:
            return json_escape(v.str);
        case JsonVal::Array: {
            std::string out = "[";
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) out.push_back(',');
                out += json_stringify(v.arr[i]);
            }
            out.push_back(']');
            return out;
        }
        case JsonVal::Object: {
            std::string out = "{";
            bool first = true;
            for (const auto& kv : v.obj) {
                if (!first) out.push_back(',');
                first = false;
                out += json_escape(kv.first);
                out.push_back(':');
                out += json_stringify(kv.second);
            }
            out.push_back('}');
            return out;
        }
    }
    return "null";
}

// Like json_stringify, but objects that carry a key_order are emitted in that order
// (keys not in key_order, e.g. added after parsing, follow in sorted order;
// recorded keys no longer in obj are skipped).
inline std::string json_stringify_ordered(const JsonVal& v) {
    switch (v.type) {
        case JsonVal::Array: {
            std::string out = "[";
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) out.push_back(',');
                out += json_stringify_ordered(v.arr[i]);
            }
            out.push_back(']');
            return out;
        }
        case JsonVal::Object: {
            std::string out = "{";
            bool first = true;
            size_t emitted = 0;
            auto emit = [&](const std::string& k, const JsonVal& val) {
                if (!first) out.push_back(',');
                first = false;
                out += json_escape(k);
                out.push_back(':');
                out += json_stringify_ordered(val);
                ++emitted;
            };
            std::unordered_set<std::string_view> seen;  // a key listed twice in key_order is emitted once
            for (const auto& k : v.key_order) {
                auto it = v.obj.find(k);
                if (it == v.obj.end() || !seen.insert(it->first).second) continue;
                emit(it->first, it->second);
            }
            if (emitted < v.obj.size()) {
                for (const auto& kv : v.obj) {
                    if (!seen.count(kv.first)) emit(kv.first, kv.second);
                }
            }
            out.push_back('}');
            return out;
        }
        default:
            return json_stringify(v);
    }
}

// A number as Python's json.dumps writes it: integers as parsed, floats as repr() (shortest round-trip digits,
// fixed notation for decimal exponents -4..15 with at least one fractional digit, else d.ddde+XX).
inline std::string json_number_py(const JsonVal& v) {
    if (v.is_int) return std::to_string(v.i64);
    if (!std::isfinite(v.num)) return "null";
    char buf[64];
    const auto res = std::to_chars(buf, buf + sizeof(buf), v.num, std::chars_format::scientific);
    std::string sci(buf, res.ptr);
    std::string out;
    if (sci[0] == '-') {
        out = "-";
        sci.erase(0, 1);
    }
    const size_t e = sci.find('e');
    const int exp = std::atoi(sci.c_str() + e + 1);
    std::string digits;
    for (size_t i = 0; i < e; ++i)
        if (sci[i] != '.') digits.push_back(sci[i]);
    if (exp >= -4 && exp < 16) {
        if (exp < 0) {
            out += "0." + std::string((size_t)(-exp - 1), '0') + digits;
        } else if (digits.size() <= (size_t)exp + 1) {
            out += digits + std::string((size_t)exp + 1 - digits.size(), '0') + ".0";
        } else {
            out += digits.substr(0, (size_t)exp + 1) + "." + digits.substr((size_t)exp + 1);
        }
    } else {
        out += digits.substr(0, 1);
        if (digits.size() > 1) out += "." + digits.substr(1);
        char eb[16];
        std::snprintf(eb, sizeof(eb), "e%c%02d", exp < 0 ? '-' : '+', exp < 0 ? -exp : exp);
        out += eb;
    }
    return out;
}

// Python json.dumps(..., ensure_ascii=False) / transformers `tojson`: ", " and ": " separators, keys in their
// recorded order (JsonVal::key_order, then any others sorted), floats as repr().
inline std::string json_stringify_py_ordered(const JsonVal& v) {
    switch (v.type) {
        case JsonVal::Number:
            return json_number_py(v);
        case JsonVal::Array: {
            std::string out = "[";
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) out += ", ";
                out += json_stringify_py_ordered(v.arr[i]);
            }
            out.push_back(']');
            return out;
        }
        case JsonVal::Object: {
            std::string out = "{";
            std::unordered_set<std::string_view> seen;
            auto emit = [&](const std::string& k, const JsonVal& val) {
                if (!seen.insert(k).second) return;
                if (seen.size() > 1) out += ", ";
                out += json_escape(k);
                out += ": ";
                out += json_stringify_py_ordered(val);
            };
            for (const auto& k : v.key_order) {
                auto it = v.obj.find(k);
                if (it != v.obj.end()) emit(it->first, it->second);
            }
            for (const auto& kv : v.obj) emit(kv.first, kv.second);
            out.push_back('}');
            return out;
        }
        default:
            return json_stringify(v);
    }
}

inline std::string json_stringify_py(const JsonVal& v) {
    switch (v.type) {
        case JsonVal::Null:
            return "null";
        case JsonVal::Bool:
            return v.b ? "true" : "false";
        case JsonVal::Number:
            return json_number_py(v);
        case JsonVal::String:
            return json_escape(v.str);
        case JsonVal::Array: {
            std::string out = "[";
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) out += ", ";
                out += json_stringify_py(v.arr[i]);
            }
            out.push_back(']');
            return out;
        }
        case JsonVal::Object: {
            // Match standard OpenAI / Python dict insertion order for tool & JSON Schema objects
            // so BPE tokens and Qwen4 PLE N-gram hashes match encoding_qwen4.py's json.dumps().
            static const char* kPreferredOrder[] = {
                "type", "function", "name", "description", "parameters",
                "properties", "items", "enum", "required", "additionalProperties"
            };
            std::string out = "{";
            bool first = true;
            auto emit_kv = [&](const std::string& k, const JsonVal& val) {
                if (!first) out += ", ";
                first = false;
                out += json_escape(k);
                out += ": ";
                out += json_stringify_py(val);
            };
            for (const char* pk : kPreferredOrder) {
                auto it = v.obj.find(pk);
                if (it != v.obj.end()) emit_kv(it->first, it->second);
            }
            for (const auto& kv : v.obj) {
                bool listed = false;
                for (const char* pk : kPreferredOrder) {
                    if (kv.first == pk) { listed = true; break; }
                }
                if (!listed) emit_kv(kv.first, kv.second);
            }
            out.push_back('}');
            return out;
        }
    }
    return "null";
}
