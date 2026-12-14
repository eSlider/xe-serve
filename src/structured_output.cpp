// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "structured_output.hpp"

#include "json_mini.hpp"
#include "sampler.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xe2 {
namespace {

using Rule = std::vector<int>;
using Rules = std::vector<Rule>;
using Stacks = std::vector<Rule>;

[[noreturn]] void bad_schema(const std::string& reason) {
    throw std::invalid_argument("response_format JSON schema: " + reason);
}

bool is_type(const JsonVal& value, std::string_view type) {
    if (type == "object") return value.type == JsonVal::Object;
    if (type == "array") return value.type == JsonVal::Array;
    if (type == "string") return value.type == JsonVal::String;
    if (type == "integer") return value.type == JsonVal::Number && std::isfinite(value.num) &&
                                  std::trunc(value.num) == value.num;
    if (type == "number") return value.type == JsonVal::Number;
    if (type == "boolean") return value.type == JsonVal::Bool;
    return type == "null" && value.type == JsonVal::Null;
}

bool json_equal(const JsonVal& a, const JsonVal& b) {
    if (a.type != b.type) return false;
    switch (a.type) {
        case JsonVal::Null: return true;
        case JsonVal::Bool: return a.b == b.b;
        case JsonVal::Number: return a.is_int && b.is_int ? a.i64 == b.i64 : a.num == b.num;
        case JsonVal::String: return a.str == b.str;
        case JsonVal::Array: return std::ranges::equal(a.arr, b.arr, json_equal);
        case JsonVal::Object:
            return std::ranges::equal(a.obj, b.obj, [](const auto& x, const auto& y) {
                return x.first == y.first && json_equal(x.second, y.second);
            });
    }
    return false;
}

const JsonVal& resolve(const JsonVal& root, const std::string& ref) {
    if (!ref.starts_with("#/")) bad_schema("only nonrecursive local JSON Pointer references are supported");
    const JsonVal* node = &root;
    for (size_t start = 2; start <= ref.size();) {
        const size_t end = ref.find('/', start);
        const auto key = std::string_view(ref).substr(start, end - start);
        std::string decoded;
        for (size_t i = 0; i < key.size(); ++i) {
            if (key[i] != '~') decoded += key[i];
            else if (++i == key.size() || (key[i] != '0' && key[i] != '1')) bad_schema("invalid $ref escape");
            else decoded += key[i] == '0' ? '~' : '/';
        }
        if (!node->has(decoded)) bad_schema("unresolved $ref " + ref);
        node = &node->at(decoded);
        if (end == std::string::npos) break;
        start = end + 1;
    }
    return *node;
}

bool matches(const JsonVal& value, const JsonVal& schema, const JsonVal& root) {
    if (schema.type == JsonVal::Bool) return schema.b;
    if (schema.has("$ref") && !matches(value, resolve(root, schema.at("$ref").str), root)) return false;
    if (schema.has("type")) {
        const auto& type = schema.at("type");
        if (type.type == JsonVal::String) {
            if (!is_type(value, type.str)) return false;
        } else if (std::ranges::none_of(type.arr, [&](const JsonVal& t) { return is_type(value, t.str); })) {
            return false;
        }
    }
    if (schema.has("const") && !json_equal(value, schema.at("const"))) return false;
    if (schema.has("enum") && std::ranges::none_of(schema.at("enum").arr, [&](const JsonVal& v) {
            return json_equal(value, v);
        })) return false;
    for (const char* keyword : {"anyOf", "oneOf"}) {
        if (!schema.has(keyword)) continue;
        const auto n = std::ranges::count_if(schema.at(keyword).arr, [&](const JsonVal& alt) {
            return matches(value, alt, root);
        });
        if (n == 0 || (std::string_view(keyword) == "oneOf" && n != 1)) return false;
    }
    if (value.type == JsonVal::Object) {
        if (schema.has("required")) {
            for (const auto& key : schema.at("required").arr)
                if (!value.has(key.str)) return false;
        }
        for (const auto& [key, val] : value.obj) {
            if (schema.has("properties") && schema.at("properties").has(key)) {
                if (!matches(val, schema.at("properties").at(key), root)) return false;
            } else if (schema.has("additionalProperties") &&
                       !matches(val, schema.at("additionalProperties"), root)) return false;
        }
    }
    if (value.type == JsonVal::Array && schema.has("items")) {
        for (const auto& val : value.arr)
            if (!matches(val, schema.at("items"), root)) return false;
    }
    return true;
}

// Collect a finite superset of the values before filtering them through the whole
// schema. This keeps ambiguous oneOf literals out of the grammar even when the
// choice sits inside an object or array and its closing delimiter is still ahead.
bool collect_literals(const JsonVal& spec, const JsonVal& root, std::vector<const JsonVal*>& values,
                      size_t& remaining_work) {
    if (remaining_work == 0) return false;
    --remaining_work;
    if (spec.type == JsonVal::Bool) return !spec.b;
    if (spec.has("const")) {
        values.push_back(&spec.at("const"));
        return true;
    }
    if (spec.has("enum")) {
        const auto& options = spec.at("enum").arr;
        if (options.size() > remaining_work) return false;
        remaining_work -= options.size();
        for (const auto& value : options) values.push_back(&value);
        return true;
    }
    if (spec.has("$ref"))
        return collect_literals(resolve(root, spec.at("$ref").str), root, values, remaining_work);
    for (const char* key : {"anyOf", "oneOf"}) {
        if (!spec.has(key)) continue;
        for (const auto& alt : spec.at(key).arr) {
            if (!collect_literals(alt, root, values, remaining_work)) return false;
        }
        return true;
    }
    return false;
}

void check_schema(const JsonVal& schema, const JsonVal& root, std::set<const JsonVal*>& active,
                  std::set<const JsonVal*>& checked) {
    if (checked.contains(&schema)) return;
    if (schema.type == JsonVal::Bool) return;
    if (schema.type != JsonVal::Object) bad_schema("each subschema must be an object or boolean");
    if (active.size() >= 48 || !active.insert(&schema).second) bad_schema("recursive or excessively nested schema");
    if (checked.size() > 1024) bad_schema("schema is too large");
    const auto visit = [&](const JsonVal& child) { check_schema(child, root, active, checked); };
    const auto check_type = [](const JsonVal& t) {
        static constexpr std::array types{"object", "array", "string", "integer", "number", "boolean", "null"};
        if (t.type != JsonVal::String || std::ranges::find(types, t.str) == types.end())
            bad_schema("unsupported type");
    };
    for (const auto& [key, val] : schema.obj) {
        if (key == "title" || key == "description" || key == "$schema" || key == "$comment" ||
            key == "default" || key == "examples" || key == "const") continue;
        if (key == "type") {
            if (val.type == JsonVal::Array && !val.arr.empty()) {
                for (const auto& t : val.arr) check_type(t);
            } else check_type(val);
        } else if (key == "properties" || key == "$defs" || key == "definitions") {
            if (val.type != JsonVal::Object) bad_schema(key + " must be an object");
            for (const auto& [_, child] : val.obj) visit(child);
        } else if (key == "items" || key == "additionalProperties") {
            visit(val);
        } else if (key == "required") {
            if (val.type != JsonVal::Array) bad_schema("required must be an array of unique strings");
            std::set<std::string> names;
            for (const auto& name : val.arr)
                if (name.type != JsonVal::String || !names.insert(name.str).second)
                    bad_schema("required must be an array of unique strings");
        } else if (key == "$ref") {
            if (val.type != JsonVal::String) bad_schema("$ref must be a string");
            visit(resolve(root, val.str));
        } else if (key == "anyOf" || key == "oneOf" || key == "enum") {
            if (val.type != JsonVal::Array || val.arr.empty() || val.arr.size() > 64)
                bad_schema(key + " must contain between 1 and 64 entries");
            if (key != "enum") for (const auto& child : val.arr) visit(child);
        } else bad_schema("unsupported keyword " + key);
    }
    active.erase(&schema);
    checked.insert(&schema);
}

// Starting in a free JSON string, classify a token as invalid, still in that string,
// or closing it at the returned byte offset. The suffix after a close is schema-specific.
int string_token_end(std::string_view bytes) {
    for (size_t i = 0; i < bytes.size();) {
        const auto c = (unsigned char)bytes[i++];
        if (c == '"') return (int)i;
        if (c < 0x20) return -1;
        if (c == '\\') {
            if (i == bytes.size()) return 0;
            const auto escape = bytes[i++];
            if (escape == 'u') {
                for (int digit = 0; digit < 4 && i < bytes.size(); ++digit, ++i) {
                    const char h = bytes[i];
                    if (!((h >= '0' && h <= '9') || (h >= 'a' && h <= 'f') || (h >= 'A' && h <= 'F'))) return -1;
                }
            } else if (std::string_view("\"\\/bfnrt").find(escape) == std::string_view::npos) return -1;
        } else if (c >= 0x80) {
            int trailing;
            if (c >= 0xc2 && c <= 0xdf) trailing = 1;
            else if (c >= 0xe0 && c <= 0xef) trailing = 2;
            else if (c >= 0xf0 && c <= 0xf4) trailing = 3;
            else return -1;
            for (int j = 0; j < trailing && i < bytes.size(); ++j) {
                const auto b = (unsigned char)bytes[i++];
                const auto lo = j == 0 && c == 0xe0 ? 0xa0 : j == 0 && c == 0xf0 ? 0x90 : 0x80;
                const auto hi = j == 0 && c == 0xed ? 0x9f : j == 0 && c == 0xf4 ? 0x8f : 0xbf;
                if (b < lo || b > hi) return -1;
            }
        }
    }
    return 0;
}

} // namespace

class JsonGrammar {
public:
    JsonVal schema;
    bool object_only;
    int start;
    int string_body;
    int string_plain;
    std::vector<Rules> rules;
    std::vector<std::bitset<256>> terms;

    JsonGrammar(JsonVal s, bool object);
    bool documents_match(std::string_view text) const {
        if (object_only) return true;
        JsonVal value;
        return JsonParser::try_parse_strict(std::string(text), value, /*unique_fields=*/true) && matches(value, schema, schema);
    }

private:
    int any_, string_, number_, integer_, generic_object_, generic_array_, ws_;
    std::array<int, 256> chars_{};
    std::map<const JsonVal*, int> compiled_;

    int term(std::initializer_list<std::pair<int, int>> ranges) {
        auto& bytes = terms.emplace_back();
        for (const auto& [low, high] : ranges) for (int i = low; i <= high; ++i) bytes.set(i);
        return -(int)terms.size();
    }
    int ch(unsigned char c) {
        if (!chars_[c]) chars_[c] = term({{c, c}});
        return chars_[c];
    }
    int node(Rules alternatives = {}) {
        if (rules.size() >= 8192) bad_schema("compiled grammar is too large");
        rules.push_back(std::move(alternatives));
        return (int)rules.size() - 1;
    }
    int literal(std::string_view str) {
        if (str.size() > 2048) bad_schema("literal is too long");
        Rule rule;
        for (unsigned char c : str) rule.push_back(ch(c));
        return node({std::move(rule)});
    }
    int with_space(int value) { return node({{ws_, value}}); }
    int list(int item, int close) {
        const int tail = node();
        rules[tail] = {{ws_, close}, {ws_, ch(','), ws_, item, tail}};
        return node({{ws_, close}, {ws_, item, tail}});
    }
    int compile(const JsonVal& spec);
    int compile_type(std::string_view type, const JsonVal& spec);
};

JsonGrammar::JsonGrammar(JsonVal s, bool object) : schema(std::move(s)), object_only(object) {
    const int space = term({{9, 10}, {13, 13}, {32, 32}});
    ws_ = node();
    rules[ws_] = {{}, {space, ws_}};
    const int hex = term({{'0', '9'}, {'a', 'f'}, {'A', 'F'}});
    const int cont = term({{0x80, 0xbf}});
    string_plain = term({{32, 33}, {35, 91}, {93, 127}});
    string_body = node();
    rules[string_body] = {{ch('"')}, {string_plain, string_body},
        {ch('\\'), term({{'"', '"'}, {'/', '/'}, {'\\', '\\'}, {'b', 'b'}, {'f', 'f'},
                        {'n', 'n'}, {'r', 'r'}, {'t', 't'}}), string_body},
        {ch('\\'), ch('u'), hex, hex, hex, hex, string_body},
        {term({{0xc2, 0xdf}}), cont, string_body},
        {ch(0xe0), term({{0xa0, 0xbf}}), cont, string_body},
        {term({{0xe1, 0xec}, {0xee, 0xef}}), cont, cont, string_body},
        {ch(0xed), term({{0x80, 0x9f}}), cont, string_body},
        {ch(0xf0), term({{0x90, 0xbf}}), cont, cont, string_body},
        {term({{0xf1, 0xf3}}), cont, cont, cont, string_body},
        {ch(0xf4), term({{0x80, 0x8f}}), cont, cont, string_body}};
    string_ = node({{ch('"'), string_body}});

    const int digit = term({{'0', '9'}}), nonzero = term({{'1', '9'}});
    const int digits = node();
    rules[digits] = {{}, {digit, digits}};
    const int minus = node({{}, {ch('-')}});
    integer_ = node({{minus, ch('0')}, {minus, nonzero, digits}});
    const int frac = node({{}, {ch('.'), digit, digits}});
    const int expsign = node({{}, {ch('+')}, {ch('-')}});
    const int exp = node({{}, {term({{'e', 'e'}, {'E', 'E'}}), expsign, digit, digits}});
    number_ = node({{integer_, frac, exp}});

    any_ = node();
    int member = node({{string_, ws_, ch(':'), ws_, any_}});
    generic_object_ = node({{ch('{'), list(member, ch('}'))}});
    generic_array_ = node({{ch('['), list(any_, ch(']'))}});
    rules[any_] = {{generic_object_}, {generic_array_}, {string_}, {number_},
                   {literal("true")}, {literal("false")}, {literal("null")}};
    int root = generic_object_;
    if (!object) {
        std::set<const JsonVal*> active, checked;
        check_schema(schema, schema, active, checked);
        root = compile(schema);
    }
    start = with_space(root);
    std::vector<bool> productive(rules.size(), false);
    bool changed;
    do {
        changed = false;
        for (size_t i = 0; i < rules.size(); ++i) {
            if (productive[i]) continue;
            if (std::ranges::any_of(rules[i], [&](const Rule& alt) {
                return std::ranges::all_of(alt, [&](int sym) { return sym < 0 || productive[sym]; });
            })) {
                productive[i] = true;
                changed = true;
            }
        }
    } while (changed);
    if (!productive[start]) bad_schema("schema has no valid production");
    for (auto& alts : rules) {
        std::erase_if(alts, [&](const Rule& alt) {
            return std::ranges::any_of(alt, [&](int sym) { return sym >= 0 && !productive[sym]; });
        });
    }
}

int JsonGrammar::compile_type(std::string_view type, const JsonVal& spec) {
    if (type == "string") return string_;
    if (type == "integer") return integer_;
    if (type == "number") return number_;
    if (type == "boolean") return node({{literal("true")}, {literal("false")}});
    if (type == "null") return literal("null");
    if (type == "array") return spec.has("items")
        ? node({{ch('['), list(compile(spec.at("items")), ch(']'))}}) : generic_array_;
    const JsonVal* additional = spec.has("additionalProperties") ? &spec.at("additionalProperties") : nullptr;
    int empty = node({{ws_, ch('}')}});
    int nonempty = empty;
    if (!additional || additional->type != JsonVal::Bool || additional->b) {
        const int val = additional ? compile(*additional) : any_;
        const int member = node({{string_, ws_, ch(':'), ws_, val}});
        empty = list(member, ch('}'));
        nonempty = node();
        rules[nonempty] = {{ws_, ch('}')}, {ws_, ch(','), ws_, member, nonempty}};
    }
    std::map<std::string, const JsonVal*> keys;
    if (spec.has("properties"))
        for (const auto& [key, sub] : spec.at("properties").obj) keys.emplace(key, &sub);
    std::set<std::string> required;
    if (spec.has("required"))
        for (const auto& val : spec.at("required").arr) {
            required.insert(val.str);
            keys.try_emplace(val.str, additional);
        }
    // A stable order keeps the grammar linear in the number of schema properties.
    for (auto it = keys.rbegin(); it != keys.rend(); ++it) {
        const auto& [key, sub] = *it;
        const int value = sub ? compile(*sub) : any_;
        int member = node({{literal(json_escape(key)), ws_, ch(':'), ws_, value, nonempty}});
        Rules first_rules{{ws_, member}};
        Rules next_rules{{ws_, ch(','), ws_, member}};
        if (!required.contains(key)) {
            first_rules.push_back({empty});
            next_rules.push_back({nonempty});
        }
        empty = node(std::move(first_rules));
        nonempty = node(std::move(next_rules));
    }
    return node({{ch('{'), empty}});
}

int JsonGrammar::compile(const JsonVal& spec) {
    if (spec.type == JsonVal::Bool) return spec.b ? any_ : node();
    if (const auto it = compiled_.find(&spec); it != compiled_.end()) return it->second;
    Rules alts;
    std::vector<const JsonVal*> literals;
    size_t literal_budget = 256;
    if (collect_literals(spec, schema, literals, literal_budget)) {
        std::set<std::string> seen;
        for (const auto* value : literals) {
            if (!matches(*value, spec, schema)) continue;
            const auto repr = json_stringify(*value);
            if (seen.insert(repr).second) alts.push_back({literal(repr)});
        }
    } else if (spec.has("$ref")) {
        alts.push_back({compile(resolve(schema, spec.at("$ref").str))});
    } else if (spec.has("anyOf") || spec.has("oneOf")) {
        for (const auto& child : spec.at(spec.has("anyOf") ? "anyOf" : "oneOf").arr)
            alts.push_back({compile(child)});
    } else if (spec.has("type")) {
        const auto& type = spec.at("type");
        if (type.type == JsonVal::String) alts.push_back({compile_type(type.str, spec)});
        else for (const auto& t : type.arr) alts.push_back({compile_type(t.str, spec)});
    } else {
        const bool has_object_keywords = spec.has("properties") || spec.has("required") ||
                                         spec.has("additionalProperties");
        alts = {{has_object_keywords ? compile_type("object", spec) : generic_object_},
                {spec.has("items") ? compile_type("array", spec) : generic_array_},
                {string_}, {number_}, {literal("true")}, {literal("false")}, {literal("null")}};
    }
    const int result = node(std::move(alts));
    compiled_.emplace(&spec, result);
    return result;
}

std::string_view trim_json_ws_right(std::string_view sv) {
    while (!sv.empty()) {
        const char c = sv.back();
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') sv.remove_suffix(1);
        else break;
    }
    return sv;
}

class StructuredVocabulary {
public:
    struct Node { int edge = -1; std::vector<int> tokens; };
    struct Edge { unsigned char byte; int next; int sibling; };
    std::vector<Node> nodes{1};
    std::vector<Edge> edges;
    std::vector<std::string> raw_tokens;
    std::vector<uint8_t> string_body_mask;
    std::vector<int> non_string_body_ids;
    std::vector<std::pair<int, std::string>> closing_strings;
    std::vector<std::pair<int, std::string>> reasoning_tails;
    std::unordered_map<int, std::string_view> reasoning_tail_by_id;

    explicit StructuredVocabulary(const Tokenizer& tok)
        : raw_tokens(tok.vocab_size()), string_body_mask(tok.vocab_size()) {
        non_string_body_ids.reserve(tok.vocab_size() / 4);
        for (int i = 0; i < (int)tok.vocab_size(); ++i) {
            if (tok.is_special_token(i)) {
                non_string_body_ids.push_back(i);
                continue;
            }
            const auto bytes = tok.decode_token_raw(i, true);
            if (bytes.empty()) {
                non_string_body_ids.push_back(i);
                continue;
            }
            raw_tokens[i] = bytes;
            // All supported reasoning end tags close with '>'. Only tokens with
            // bytes after that character can include an invalid JSON suffix.
            if (bytes.find('>') < bytes.size() - 1) reasoning_tails.emplace_back(i, bytes);
            const int end_of_string = string_token_end(bytes);
            if (end_of_string == 0) {
                string_body_mask[i] = 1;
            } else {
                non_string_body_ids.push_back(i);
                if (end_of_string > 0) closing_strings.emplace_back(i, bytes.substr(end_of_string));
            }
            int n = 0;
            for (const unsigned char byte : bytes) {
                int e = nodes[n].edge;
                while (e >= 0 && edges[e].byte != byte) e = edges[e].sibling;
                if (e < 0) {
                    e = (int)edges.size();
                    edges.push_back({byte, (int)nodes.size(), nodes[n].edge});
                    nodes[n].edge = e;
                    nodes.emplace_back();
                }
                n = edges[e].next;
            }
            nodes[n].tokens.push_back(i);
        }
        reasoning_tail_by_id.reserve(reasoning_tails.size() * 2 + 1);
        for (const auto& [id, bytes] : reasoning_tails) {
            reasoning_tail_by_id.emplace(id, std::string_view(bytes));
        }
    }
};

struct StructuredOutput::State {
    struct DfaState {
        Stacks stacks;
        std::array<int, 256> transitions;
        explicit DfaState(Stacks s) : stacks(std::move(s)) { transitions.fill(-1); }
    };
    struct CachedMask {
        enum class Kind : uint8_t { Sparse, FreeString, Dense };
        Kind kind = Kind::Sparse;
        // Sparse: all allowed (token, status). FreeString: allowed closing_strings (token, status).
        std::vector<std::pair<int, uint8_t>> entries;
        // Dense: full vocabulary status mask (only for non-free-string states with >kSparseLimit allowed).
        std::vector<uint8_t> dense;
    };
    static constexpr size_t kSparseLimit = 4096;
    static constexpr size_t kMaxCompactMasks = 4096;
    static constexpr size_t kMaxDenseMasks = 64;

    std::shared_ptr<const JsonGrammar> owner;
    const JsonGrammar& grammar;
    const Tokenizer& tok;
    std::shared_ptr<const StructuredVocabulary> vocabulary;
    bool thinking;
    int thinking_start;
    std::string delimiter;
    std::string pending;
    std::string text;
    int current;
    std::map<Stacks, int> state_ids;
    std::vector<DfaState> dfa;
    std::unordered_map<int, CachedMask> mask_cache;
    size_t dense_mask_count = 0;

    State(std::shared_ptr<const JsonGrammar> g, const Tokenizer& t, std::shared_ptr<const StructuredVocabulary> v,
          bool think, std::string_view end, int start)
        : owner(std::move(g)), grammar(*owner), tok(t), vocabulary(std::move(v)), thinking(think),
          thinking_start(start), delimiter(end) {
        intern({});
        current = intern({{grammar.start}});
        if (!current) bad_schema("schema has no valid initial production");
    }

    int intern(Stacks pending_stacks) {
        std::set<Rule> ready, visited;
        while (!pending_stacks.empty()) {
            Rule path = std::move(pending_stacks.back());
            pending_stacks.pop_back();
            if (path.size() > 4096 || visited.size() > 4096) bad_schema("grammar state is too complex");
            if (path.empty() || path.back() < 0) {
                ready.insert(std::move(path));
                continue;
            }
            if (!visited.insert(path).second) continue;
            const int rule = path.back();
            path.pop_back();
            for (const auto& alt : grammar.rules[rule]) {
                Rule next = path;
                next.insert(next.end(), alt.rbegin(), alt.rend());
                pending_stacks.push_back(std::move(next));
            }
        }
        Stacks normalized(ready.begin(), ready.end());
        const auto [it, inserted] = state_ids.try_emplace(normalized, (int)dfa.size());
        if (inserted) {
            if (dfa.size() >= 8192) bad_schema("too many grammar states");
            dfa.emplace_back(std::move(normalized));
        }
        return it->second;
    }

    int transit(int state, unsigned char byte) {
        int result = dfa[state].transitions[byte];
        if (result >= 0) return result;
        Stacks next;
        for (const Rule& path : dfa[state].stacks) {
            if (!path.empty() && grammar.terms[-path.back() - 1].test(byte)) {
                Rule rest = path;
                rest.pop_back();
                next.push_back(std::move(rest));
            }
        }
        result = intern(std::move(next));
        dfa[state].transitions[byte] = result;
        return result;
    }

    bool accepting(int state) const {
        return !dfa[state].stacks.empty() && dfa[state].stacks.front().empty();
    }

    int consume(int s, std::string_view bytes) {
        if (dfa[s].stacks.empty()) return -1;
        for (const unsigned char byte : bytes) {
            s = transit(s, byte);
            if (dfa[s].stacks.empty()) return -1;
        }
        return s;
    }

    bool free_string() {
        for (const Rule& path : dfa[current].stacks) {
            if (path.size() < 2 || path.back() != grammar.string_plain ||
                path[path.size() - 2] != grammar.string_body) continue;
            Rule body = path;
            body.pop_back();
            // The same closure proves there are no other active alternatives (e.g. an enum).
            return intern({std::move(body)}) == current;
        }
        return false;
    }

    // Only the syntax-derived mask is cached. Schema equality and oneOf checks use the current text.
    const CachedMask& candidates() {
        if (const auto found = mask_cache.find(current); found != mask_cache.end()) return found->second;
        if (mask_cache.size() >= kMaxCompactMasks) {
            mask_cache.clear();
            dense_mask_count = 0;
        }
        CachedMask entry;
        const auto mark = [&](int s) -> uint8_t {
            return (!grammar.object_only && accepting(s) && dfa[s].stacks.size() == 1) ? 2 : 1;
        };
        if (free_string()) {
            entry.kind = CachedMask::Kind::FreeString;
            const int closing = transit(current, '"');
            entry.entries.reserve(vocabulary->closing_strings.size());
            for (const auto& [token, tail] : vocabulary->closing_strings) {
                const int next = consume(closing, tail);
                if (next >= 0) entry.entries.emplace_back(token, mark(next));
            }
            return mask_cache.emplace(current, std::move(entry)).first->second;
        }
        std::vector<std::pair<int, uint8_t>> sparse;
        sparse.reserve(256);
        std::vector<uint8_t> dense;
        bool is_dense = false;
        std::vector<std::pair<int, int>> pending_walk{{0, current}};
        while (!pending_walk.empty()) {
            const auto [n, s] = pending_walk.back();
            pending_walk.pop_back();
            const auto& node = vocabulary->nodes[n];
            const uint8_t status = mark(s);
            for (int token : node.tokens) {
                if (!is_dense) {
                    if (sparse.size() < kSparseLimit) {
                        sparse.emplace_back(token, status);
                    } else {
                        dense.assign(vocabulary->string_body_mask.size(), 0);
                        for (const auto& [t, st] : sparse) dense[t] = st;
                        sparse.clear();
                        sparse.shrink_to_fit();
                        dense[token] = status;
                        is_dense = true;
                    }
                } else {
                    dense[token] = status;
                }
            }
            for (int e = node.edge; e >= 0; e = vocabulary->edges[e].sibling) {
                const auto& edge = vocabulary->edges[e];
                const int next = transit(s, edge.byte);
                if (!dfa[next].stacks.empty()) pending_walk.emplace_back(edge.next, next);
            }
        }
        if (is_dense) {
            if (dense_mask_count >= kMaxDenseMasks) {
                for (auto it = mask_cache.begin(); it != mask_cache.end();) {
                    if (it->second.kind == CachedMask::Kind::Dense) it = mask_cache.erase(it);
                    else ++it;
                }
                dense_mask_count = 0;
            }
            entry.kind = CachedMask::Kind::Dense;
            entry.dense = std::move(dense);
            ++dense_mask_count;
        } else {
            entry.kind = CachedMask::Kind::Sparse;
            entry.entries = std::move(sparse);
        }
        return mask_cache.emplace(current, std::move(entry)).first->second;
    }

    // Jump-forward reads the candidate set of a DFA state through this summary, so a state seen before answers
    // |A| == 1 from at most kForcedTopK entries instead of a vocabulary scan. The first query of a state pays
    // one candidates() walk, which a following mask() of that state reuses from mask_cache. A state's candidates
    // depend only on the state, so a summary never expires; the schema check of status-2 candidates reads the
    // current text and runs on every query.
    static constexpr size_t kForcedTopK = 64;
    struct ForcedSummary {
        int plain = 0;                             // status-1 candidates: allowed unless they are EOS
        bool wide = false;                         // more than kForcedTopK candidates
        std::vector<std::pair<int, uint8_t>> few;  // every candidate when !wide
    };
    std::unordered_map<int, ForcedSummary> forced_summaries;

    const ForcedSummary& forced_summary() {
        if (const auto found = forced_summaries.find(current); found != forced_summaries.end()) return found->second;
        const auto& cm = candidates();
        ForcedSummary summary;
        size_t total = 0;
        if (cm.kind == CachedMask::Kind::Sparse) {
            for (const auto& [tok_id, st] : cm.entries) {
                summary.plain += (st == 1);
                if (++total <= kForcedTopK) summary.few.emplace_back(tok_id, st);
            }
        } else if (cm.kind == CachedMask::Kind::FreeString) {
            const int body_plain = (int)vocabulary->string_body_mask.size() - (int)vocabulary->non_string_body_ids.size();
            summary.plain = body_plain;
            total = (size_t)body_plain;
            for (const auto& [tok_id, st] : cm.entries) {
                summary.plain += (st == 1);
                ++total;
            }
            if (total <= kForcedTopK) {
                for (int i = 0; i < (int)vocabulary->string_body_mask.size(); ++i)
                    if (vocabulary->string_body_mask[i]) summary.few.emplace_back(i, uint8_t{1});
                for (const auto& [tok_id, st] : cm.entries) summary.few.emplace_back(tok_id, st);
            }
        } else {
            for (int i = 0; i < (int)cm.dense.size(); ++i) {
                if (!cm.dense[i]) continue;
                summary.plain += cm.dense[i] == 1;
                if (++total <= kForcedTopK) summary.few.emplace_back(i, cm.dense[i]);
            }
        }
        if (total > kForcedTopK) {
            summary.wide = true;
            summary.few = {};
        }
        return forced_summaries.emplace(current, std::move(summary)).first->second;
    }

    bool status2_matches(int token, std::unordered_map<std::string_view, bool>& memo) const {
        const std::string_view trimmed = trim_json_ws_right(vocabulary->raw_tokens[token]);
        if (const auto it = memo.find(trimmed); it != memo.end()) return it->second;
        std::string full;
        full.reserve(text.size() + trimmed.size());
        full.append(text);
        full.append(trimmed);
        const bool ok = grammar.documents_match(full);
        memo.emplace(trimmed, ok);
        return ok;
    }

    // The single token mask() leaves finite in this state when it is not EOS, else -1. Mirrors mask() line by
    // line for a logits row of at least vocabulary size.
    int forced_token(const std::set<int>& eos) {
        if (thinking || thinking_start >= 0) return -1;
        const bool done = accepting(current) && grammar.documents_match(text);
        // A complete document keeps every EOS id allowed (EOS is in A); a terminal one allows nothing else.
        if (done && (dfa[current].stacks.size() == 1 || std::ranges::any_of(eos, [](int id) { return id >= 0; })))
            return -1;
        int found = -1, count = 0;
        std::unordered_map<std::string_view, bool> doc_memo;
        const auto visit = [&](int token, uint8_t status) {
            if (eos.contains(token)) return true;
            if (status == 2 && !status2_matches(token, doc_memo)) return true;
            found = token;
            return ++count < 2;
        };
        const auto& summary = forced_summary();
        if (!summary.wide) {
            for (const auto& [token, status] : summary.few)
                if (!visit(token, status)) return -1;
        } else {
            // Each EOS id removes at most one status-1 candidate.
            if (summary.plain - (int)eos.size() >= 2) return -1;
            const auto& cm = candidates();
            if (cm.kind == CachedMask::Kind::Sparse) {
                for (const auto& [token, status] : cm.entries)
                    if (!visit(token, status)) return -1;
            } else if (cm.kind == CachedMask::Kind::FreeString) {
                for (int i = 0; i < (int)vocabulary->string_body_mask.size(); ++i)
                    if (vocabulary->string_body_mask[i] && !visit(i, 1)) return -1;
                for (const auto& [token, status] : cm.entries)
                    if (!visit(token, status)) return -1;
            } else {
                for (int i = 0; i < (int)cm.dense.size(); ++i)
                    if (cm.dense[i] && !visit(i, cm.dense[i])) return -1;
            }
        }
        return count == 1 ? found : -1;
    }
};

StructuredConstraintSpec parse_response_format(const JsonVal& body) {
    if (!body.has("response_format") || body.at("response_format").type == JsonVal::Null) return {};
    const auto& format = body.at("response_format");
    if (!format.has("type") || format.at("type").type != JsonVal::String)
        throw std::invalid_argument("response_format.type must be a string");
    const auto& type = format.at("type").str;
    if (type == "text") return {};
    if (type == "json_object") return {StructuredConstraintSpec::Mode::JsonObject,
                                      std::make_shared<const JsonGrammar>(JsonVal{}, true)};
    if (type != "json_schema") throw std::invalid_argument("unsupported response_format.type " + type);
    if (!format.has("json_schema")) bad_schema("missing json_schema field");
    const auto& wrapper = format.at("json_schema");
    if (!wrapper.has("name") || wrapper.at("name").type != JsonVal::String || wrapper.at("name").str.empty())
        bad_schema("name must be a non-empty string");
    if (wrapper.has("strict") && wrapper.at("strict").type != JsonVal::Bool) bad_schema("strict must be boolean");
    if (!wrapper.has("schema")) bad_schema("missing schema");
    return {StructuredConstraintSpec::Mode::JsonSchema,
            std::make_shared<const JsonGrammar>(wrapper.at("schema"), false)};
}

std::shared_ptr<const StructuredVocabulary> build_structured_vocabulary(const Tokenizer& tokenizer) {
    return std::make_shared<const StructuredVocabulary>(tokenizer);
}

StructuredOutput::StructuredOutput(const StructuredConstraintSpec& spec, const Tokenizer& tokenizer,
                                   std::shared_ptr<const StructuredVocabulary> vocab, bool thinking,
                                   std::string_view thinking_end, int thinking_start)
    : state_(std::make_unique<State>(spec.grammar, tokenizer, std::move(vocab), thinking, thinking_end, thinking_start)) {}
StructuredOutput::~StructuredOutput() = default;

// The DFA and mask caches only grow or are recomputed, so they stay valid across a restore.
StructuredOutput::Checkpoint StructuredOutput::save_state() const {
    const auto& s = *state_;
    return {s.thinking, s.thinking_start, s.current, s.pending, s.text};
}

void StructuredOutput::restore_state(const Checkpoint& checkpoint) {
    auto& s = *state_;
    s.thinking = checkpoint.thinking;
    s.thinking_start = checkpoint.thinking_start;
    s.current = checkpoint.current;
    s.pending = checkpoint.pending;
    s.text = checkpoint.text;
}

bool StructuredOutput::complete() const {
    const auto& s = *state_;
    return !s.thinking && s.accepting(s.current) && s.grammar.documents_match(s.text);
}

bool StructuredOutput::is_thinking() const {
    return state_->thinking;
}

bool StructuredOutput::thinking_topk_unblocked(const float* vals, const int* ids, int k, const std::set<int>& eos) {
    auto& s = *state_;
    if (!s.thinking || k <= 0) return false;
    std::string joined;
    for (int j = 0; j < k; ++j) {
        if (!std::isfinite(vals[j])) return false;
        const int id = ids[j];
        if (eos.contains(id)) return false;
        const auto it = s.vocabulary->reasoning_tail_by_id.find(id);
        if (it == s.vocabulary->reasoning_tail_by_id.end()) continue;
        std::string_view span = it->second;
        if (!s.pending.empty()) {
            joined = s.pending;
            joined += it->second;
            span = joined;
        }
        const auto end = span.find(s.delimiter);
        if (end != std::string_view::npos && !prefix_is_valid(span.substr(end + s.delimiter.size())))
            return false;
    }
    return true;
}

bool StructuredOutput::prefix_is_valid(std::string_view bytes) {
    auto& s = *state_;
    const int next = s.consume(s.current, bytes);
    if (next < 0) return false;
    return !s.accepting(next) || s.dfa[next].stacks.size() > 1 ||
           s.grammar.documents_match(s.text + std::string(bytes));
}

void StructuredOutput::mask(float* logits, int size, const std::set<int>& eos) {
    auto& s = *state_;
    constexpr float blocked = -std::numeric_limits<float>::infinity();
    if (s.thinking) {
        for (int id : eos) if (id >= 0 && id < size) logits[id] = blocked;
        // A token can finish the reasoning tag and start the answer at once.
        // Validate that suffix before sampling, including tags split across tokens.
        std::string joined;
        for (const auto& [id, bytes] : s.vocabulary->reasoning_tails) {
            if (id >= size || !std::isfinite(logits[id])) continue;
            std::string_view span = bytes;
            if (!s.pending.empty()) {
                joined = s.pending;
                joined += bytes;
                span = joined;
            }
            const auto end = span.find(s.delimiter);
            if (end != std::string_view::npos && !prefix_is_valid(span.substr(end + s.delimiter.size())))
                logits[id] = blocked;
        }
        if (std::none_of(logits, logits + size, [](float v) { return std::isfinite(v); }))
            throw std::runtime_error("no valid token can finish or continue structured reasoning");
        return;
    }
    const bool done = complete();
    const bool terminal = s.accepting(s.current) && s.dfa[s.current].stacks.size() == 1;
    const auto* cm = terminal && done ? nullptr : &s.candidates();
    // EOS probabilities come from the target model and are masked until the document is complete.
    std::vector<std::pair<int, float>> end_logits;
    if (done) {
        for (int i : eos) if (i >= 0 && i < size) end_logits.emplace_back(i, logits[i]);
    }
    bool any_valid = false;
    const int vocab_n = (int)s.vocabulary->string_body_mask.size();
    const int known = std::min(size, vocab_n);
    if (!cm) {
        std::fill(logits, logits + size, blocked);
    } else if (cm->kind == State::CachedMask::Kind::Sparse) {
        std::vector<std::pair<int, float>> kept;
        kept.reserve(cm->entries.size() + 1);
        std::unordered_map<std::string_view, bool> doc_memo;
        for (const auto& [i, status] : cm->entries) {
            if (i >= known || !std::isfinite(logits[i])) continue;
            if (i != s.thinking_start && status == 2 && !s.status2_matches(i, doc_memo)) continue;
            kept.emplace_back(i, logits[i]);
        }
        if (s.thinking_start >= 0 && s.thinking_start < known && std::isfinite(logits[s.thinking_start])) {
            kept.emplace_back(s.thinking_start, logits[s.thinking_start]);
        }
        std::fill(logits, logits + size, blocked);
        for (const auto& [i, val] : kept) logits[i] = val;
        if (!done) for (int i : eos) if (i >= 0 && i < size) logits[i] = blocked;
        for (const auto& [i, logit] : end_logits) logits[i] = logit;
        for (const auto& [i, _] : kept) {
            if (std::isfinite(logits[i])) { any_valid = true; break; }
        }
        if (!any_valid) {
            for (const auto& [i, _] : end_logits) {
                if (std::isfinite(logits[i])) { any_valid = true; break; }
            }
        }
        if (!any_valid) throw std::runtime_error("no valid token can continue the structured response");
        return;
    } else if (cm->kind == State::CachedMask::Kind::FreeString) {
        const float ts_logit = (s.thinking_start >= 0 && s.thinking_start < known)
                                   ? logits[s.thinking_start]
                                   : blocked;
        std::vector<std::pair<int, float>> kept_closing;
        kept_closing.reserve(cm->entries.size());
        std::unordered_map<std::string_view, bool> doc_memo;
        for (const auto& [i, status] : cm->entries) {
            if (i >= known || !std::isfinite(logits[i])) continue;
            if (i != s.thinking_start && status == 2 && !s.status2_matches(i, doc_memo)) continue;
            kept_closing.emplace_back(i, logits[i]);
        }
        for (int i : s.vocabulary->non_string_body_ids) {
            if (i < known) logits[i] = blocked;
        }
        std::fill(logits + known, logits + size, blocked);
        for (const auto& [i, val] : kept_closing) logits[i] = val;
        if (s.thinking_start >= 0 && s.thinking_start < known) logits[s.thinking_start] = ts_logit;
    } else {
        std::unordered_map<std::string_view, bool> doc_memo;
        for (int i = 0; i < known; ++i) {
            if (i == s.thinking_start) continue;
            const uint8_t status = cm->dense[i];
            if (status == 0) {
                logits[i] = blocked;
            } else if (status == 2 && std::isfinite(logits[i]) && !s.status2_matches(i, doc_memo)) {
                logits[i] = blocked;
            }
        }
        std::fill(logits + known, logits + size, blocked);
    }
    for (const auto& [i, logit] : end_logits) logits[i] = logit;
    if (!done) for (int i : eos) if (i >= 0 && i < size) logits[i] = blocked;
    if (std::none_of(logits, logits + size, [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("no valid token can continue the structured response");
}

bool StructuredOutput::can_jump_forward(bool reports_logprobs) const {
    return !reports_logprobs && !state_->thinking && state_->thinking_start < 0;
}

std::vector<int> StructuredOutput::probe_forced_run(int max_run, const std::set<int>& eos) {
    std::vector<int> run;
    if (max_run <= 0 || !can_jump_forward(false)) return run;
    const auto committed = save_state();
    try {
        for (int token; (int)run.size() < max_run && (token = state_->forced_token(eos)) >= 0;) {
            run.push_back(token);
            accept(token);
        }
    } catch (...) {
        restore_state(committed);
        throw;
    }
    restore_state(committed);
    return run;
}

void StructuredOutput::commit_forced_run(std::span<const int> tokens, const std::set<int>& eos) {
    const auto committed = save_state();
    try {
        for (const int token : tokens) {
            if (state_->forced_token(eos) != token)
                throw std::logic_error("jump-forward token is not forced by the committed grammar state");
            accept(token);
        }
    } catch (...) {
        restore_state(committed);
        throw;
    }
}

void StructuredOutput::accept(int token) {
    auto& s = *state_;
    const int thinking_start = std::exchange(s.thinking_start, -1);
    if (thinking_start >= 0 && token == thinking_start) {
        s.thinking = true;
        return;
    }
    std::string bytes = s.tok.decode_token_raw(token, !s.thinking);
    if (s.thinking) {
        s.pending += bytes;
        const auto end = s.pending.find(s.delimiter);
        if (end == std::string::npos) {
            if (s.pending.size() >= s.delimiter.size())
                s.pending.erase(0, s.pending.size() - s.delimiter.size() + 1);
            return;
        }
        bytes = s.pending.substr(end + s.delimiter.size());
        s.pending.clear();
        s.thinking = false;
    }
    if (bytes.empty()) return;
    const int next = s.consume(s.current, bytes);
    if (next < 0) throw std::runtime_error("token is not a valid structured response continuation");
    s.current = next;
    s.text += bytes;
}

int sample_structured_target(Sampler& sampler, float* row, int size, const SamplingParams& params,
                             StructuredOutput* structured, const std::set<int>& eos) {
    if (structured) structured->mask(row, size, eos);
    const int token = sampler.sample_one(row, size, params);
    if (structured && !eos.contains(token)) structured->accept(token);
    return token;
}

} // namespace xe2
