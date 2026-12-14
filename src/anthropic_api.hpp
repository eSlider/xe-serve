// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Anthropic Messages API adapter: POST /v1/messages and POST /v1/messages/count_tokens.
//
// Request side: translate_request() maps a Messages body onto the OpenAI chat-completions body the
// server already validates and renders (system blocks, user/assistant content blocks, tool_use /
// tool_result, tools + tool_choice, extended-thinking controls). Response side: MessageAssembler
// turns the server's generation events into either one Message JSON object or the Messages SSE
// event sequence. Header-only and socket-free so it can be unit-tested without a GPU.
#include "json_mini.hpp"
#include "proto_common.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace xe2::anthropic {

using proto::jget;
using proto::jget_str;
using proto::jis_str;
using proto::jv_arr;
using proto::jv_bool;
using proto::jv_int;
using proto::jv_obj;
using proto::jv_str;

// ---- errors ----------------------------------------------------------------------------------

inline const char* error_type_for_status(int status) {
    switch (status) {
        case 400: return "invalid_request_error";
        case 401: return "authentication_error";
        case 403: return "permission_error";
        case 404: return "not_found_error";
        case 413: return "request_too_large";
        case 429: return "rate_limit_error";
        case 503: return "overloaded_error";
        case 529: return "overloaded_error";
        default: return "api_error";
    }
}

inline std::string error_body(const std::string& type, const std::string& message) {
    return "{\"type\":\"error\",\"error\":{\"type\":" + json_escape(type) + ",\"message\":" + json_escape(message) + "}}";
}

// Wording clients key their context compaction on.
inline std::string prompt_too_long_message(int prompt_tokens, int max_prompt_tokens) {
    return "prompt is too long: " + std::to_string(prompt_tokens) + " tokens > " +
           std::to_string(max_prompt_tokens) + " maximum";
}

// Tool-use ids in this API conventionally start with "toolu_"; the server's own ids start with "call_".
inline std::string to_tool_use_id(const std::string& call_id) {
    if (call_id.rfind("toolu_", 0) == 0) return call_id;
    if (call_id.rfind("call_", 0) == 0) return "toolu_" + call_id.substr(5);
    return "toolu_" + call_id;
}

// Deterministic placeholder for the signature field of thinking blocks. The server cannot produce
// a real signature; clients only store it and send it back with the block, which is accepted.
inline std::string thinking_signature(const std::string& thinking) {
    return "xe-serve-local." + proto::hex64(proto::fnv1a64(thinking));
}

// budget_tokens -> chat reasoning_effort. Three bands, so small / medium / very large budgets land
// on the three effort levels the chat templates can express.
inline const char* effort_for_budget(int64_t budget_tokens) {
    if (budget_tokens < 8192) return "low";
    if (budget_tokens < 24576) return "high";
    return "xhigh";
}

// stop_reason for the final message.
inline std::string stop_reason_for(const std::string& finish_reason, bool has_tool_calls, bool stop_sequence_hit) {
    if (has_tool_calls) return "tool_use";
    if (finish_reason == "length") return "max_tokens";
    if (stop_sequence_hit) return "stop_sequence";
    return "end_turn";
}

// ---- request translation ---------------------------------------------------------------------

namespace detail {

inline void push_msg(JsonVal& msgs, const std::string& role, const std::string& content) {
    JsonVal m = jv_obj();
    m.obj["role"] = jv_str(role);
    m.obj["content"] = jv_str(content);
    msgs.arr.push_back(std::move(m));
}

// Text of a tool_result block's content (string or array of blocks; media become placeholders).
inline std::string tool_result_text(const JsonVal& block, std::vector<std::string>& warnings) {
    const JsonVal* c = jget(block, "content");
    if (!c) return "";
    if (c->type == JsonVal::String) return c->str;
    std::string out;
    if (c->type == JsonVal::Array) {
        for (const auto& part : c->arr) {
            if (part.type == JsonVal::String) { out += part.str; continue; }
            const std::string ty = jget_str(part, "type");
            if (ty == "text") {
                if (!out.empty()) out += "\n";
                out += jget_str(part, "text");
            } else if (ty == "image") {
                if (!out.empty()) out += "\n";
                out += proto::kImageOmitted;
                warnings.push_back("tool_result image replaced with a text placeholder (model is text-only)");
            } else if (ty == "document") {
                if (!out.empty()) out += "\n";
                out += proto::kDocumentOmitted;
                warnings.push_back("tool_result document replaced with a text placeholder (model is text-only)");
            }
        }
    }
    return out;
}

// Image block -> OpenAI image_url content part (inline data URIs only). `where` prefixes `err`.
inline bool image_url_part(const JsonVal& block, const std::string& where, JsonVal& part, std::string& err) {
    const JsonVal* src = jget(block, "source");
    if (!src || src->type != JsonVal::Object) {
        err = where + ": image block requires a 'source' object";
        return false;
    }
    const std::string stype = jget_str(*src, "type");
    std::string data_uri;
    if (stype == "base64") {
        std::string mt = jget_str(*src, "media_type");
        if (mt.empty()) mt = "image/png";
        if (mt.rfind("image/", 0) != 0) {
            err = where + ": image.source.media_type must start with 'image/'";
            return false;
        }
        const std::string data = jget_str(*src, "data");
        if (data.empty()) {
            err = where + ": image.source.data is required";
            return false;
        }
        data_uri = "data:" + mt + ";base64," + data;
    } else if (stype == "url") {
        data_uri = jget_str(*src, "url");
        if (data_uri.rfind("data:image/", 0) != 0) {
            err = where + ": image.source.url only supports inline data:image/...;base64,... URIs";
            return false;
        }
    } else {
        err = where + ": unsupported image.source.type '" + stype.substr(0, 32) + "'";
        return false;
    }
    JsonVal iu = jv_obj();
    iu.obj["url"] = jv_str(data_uri);
    part = jv_obj();
    part.obj["type"] = jv_str("image_url");
    part.obj["image_url"] = std::move(iu);
    return true;
}

// Multimodal content of a tool_result that holds at least one image (vision servers only): text
// parts keep tool_result_text's "\n" joins, images become image_url parts. `parts` is left
// untouched (not an array) when there is no image, so the caller keeps the plain-text path.
inline bool tool_result_parts(const JsonVal& block, const std::string& where, JsonVal& parts,
                              std::vector<std::string>& warnings, std::string& err) {
    const JsonVal* c = jget(block, "content");
    if (!c || c->type != JsonVal::Array ||
        std::ranges::none_of(c->arr, [](const JsonVal& p) { return jget_str(p, "type") == "image"; })) {
        return true;
    }
    JsonVal out = jv_arr();
    std::string text;
    bool any = false; // tool_result_text's `!out.empty()`, with each image standing in for its placeholder
    auto add_text = [&](const std::string& t, bool join) {
        if (join && any) text += "\n";
        text += t;
        any = any || !t.empty();
    };
    auto flush_text = [&] {
        if (text.empty()) return;
        JsonVal tp = jv_obj();
        tp.obj["type"] = jv_str("text");
        tp.obj["text"] = jv_str(text);
        out.arr.push_back(std::move(tp));
        text.clear();
    };
    for (const auto& part : c->arr) {
        if (part.type == JsonVal::String) { add_text(part.str, false); continue; }
        const std::string ty = jget_str(part, "type");
        if (ty == "text") {
            add_text(jget_str(part, "text"), true);
        } else if (ty == "image") {
            JsonVal ip;
            if (!image_url_part(part, where, ip, err)) return false;
            if (any) text += "\n";
            flush_text();
            out.arr.push_back(std::move(ip));
            any = true;
        } else if (ty == "document") {
            add_text(proto::kDocumentOmitted, true);
            warnings.push_back("tool_result document replaced with a text placeholder (model is text-only)");
        }
    }
    flush_text();
    parts = std::move(out);
    return true;
}

inline std::string document_text(const JsonVal& block, std::vector<std::string>& warnings) {
    const JsonVal* src = jget(block, "source");
    if (src && jget_str(*src, "type") == "text" && jis_str(jget(*src, "data"))) return jget(*src, "data")->str;
    warnings.push_back("document block replaced with a text placeholder (model is text-only)");
    return proto::kDocumentOmitted;
}

} // namespace detail

// Translates a Messages request body into an OpenAI chat-completions body.
// `require_max_tokens` is false for count_tokens. Returns false with a client-facing `err`.
// `warnings` collects lossy substitutions (media placeholders, skipped server tools) for logging.
inline bool translate_request(const JsonVal& in, JsonVal& out, std::string& err,
                              std::vector<std::string>& warnings, bool require_max_tokens = true,
                              bool vision_enabled = false) {
    if (in.type != JsonVal::Object) { err = "Body must be a JSON object"; return false; }
    out = jv_obj();

    // Sampling and limits.
    if (const JsonVal* v = jget(in, "penalty_last_n"); v && v->type != JsonVal::Null) {
        err = "penalty_last_n is only supported on OpenAI-compatible endpoints";
        return false;
    }
    if (const JsonVal* mt = jget(in, "max_tokens"); mt && mt->type != JsonVal::Null) {
        if (mt->type != JsonVal::Number) { err = "max_tokens: must be an integer"; return false; }
        out.obj["max_tokens"] = *mt;
    } else if (require_max_tokens) {
        err = "max_tokens: Field required";
        return false;
    }
    // Copied whatever their type: prepare_openai_request refuses a wrong type instead of defaulting it.
    for (const char* k : {"temperature", "top_p", "top_k"}) {
        if (const JsonVal* v = jget(in, k); v && v->type != JsonVal::Null) out.obj[k] = *v;
    }
    // The Messages API accepts temperature 0..1 (the shared validator allows OpenAI's 0..2).
    if (const JsonVal* v = jget(in, "temperature"); v && v->type == JsonVal::Number && !(v->num >= 0.0 && v->num <= 1.0)) {
        err = "temperature: must be between 0 and 1";
        return false;
    }
    if (const JsonVal* ss = jget(in, "stop_sequences"); ss && ss->type != JsonVal::Null) {
        if (ss->type != JsonVal::Array) { err = "stop_sequences: must be an array of strings"; return false; }
        JsonVal stops = jv_arr();
        for (const auto& s : ss->arr) {
            if (s.type != JsonVal::String) { err = "stop_sequences: must be an array of strings"; return false; }
            if (!s.str.empty()) stops.arr.push_back(s);
        }
        if (!stops.arr.empty()) out.obj["stop"] = std::move(stops);
    }
    if (const JsonVal* st = jget(in, "stream"); st && st->type != JsonVal::Null) out.obj["stream"] = *st;

    // Extended thinking.
    if (const JsonVal* th = jget(in, "thinking"); th && th->type == JsonVal::Object) {
        const std::string ty = jget_str(*th, "type");
        if (ty == "enabled") {
            out.obj["enable_thinking"] = jv_bool(true);
            const JsonVal* b = jget(*th, "budget_tokens");
            if (b && b->type != JsonVal::Null) {
                if (b->type != JsonVal::Number || !std::isfinite(b->num) || std::floor(b->num) != b->num || b->as_int() < -1) {
                    err = "thinking.budget_tokens: must be an integer >= -1";
                    return false;
                }
                const int64_t bv = b->as_int();
                out.obj["reasoning_effort"] = jv_str(bv >= 0 ? effort_for_budget(bv) : "high");
                out.obj["thinking_token_budget"] = *b;
            } else {
                out.obj["reasoning_effort"] = jv_str("high");
            }
        } else if (ty == "disabled") {
            out.obj["enable_thinking"] = jv_bool(false);
        } else if (ty == "adaptive") {
            out.obj["enable_thinking"] = jv_bool(true);
        } else if (!ty.empty()) {
            err = "thinking.type: expected \"enabled\", \"disabled\" or \"adaptive\"";
            return false;
        }
    }
    if (const JsonVal* oc = jget(in, "output_config"); oc && oc->type == JsonVal::Object) {
        const std::string eff = jget_str(*oc, "effort");
        const bool thinking_off = out.has("enable_thinking") && !out.at("enable_thinking").b;
        if (!eff.empty() && !thinking_off && !out.has("reasoning_effort")) {
            out.obj["reasoning_effort"] = jv_str(eff == "max" ? "xhigh" : eff);
        }
    }

    // Tools.
    if (const JsonVal* tools = jget(in, "tools"); tools && tools->type != JsonVal::Null) {
        if (tools->type != JsonVal::Array) { err = "tools: must be an array"; return false; }
        JsonVal otools = jv_arr();
        for (size_t i = 0; i < tools->arr.size(); ++i) {
            const JsonVal& t = tools->arr[i];
            if (t.type != JsonVal::Object) { err = "tools." + std::to_string(i) + ": must be an object"; return false; }
            const std::string ttype = jget_str(t, "type");
            const JsonVal* schema = jget(t, "input_schema");
            if (!ttype.empty() && ttype != "custom" && !schema) {
                warnings.push_back("server tool '" + ttype + "' is not available locally and was skipped");
                continue;
            }
            const std::string name = jget_str(t, "name");
            if (name.empty()) { err = "tools." + std::to_string(i) + ".name: Field required"; return false; }
            JsonVal fn = jv_obj();
            fn.obj["name"] = jv_str(name);
            if (jis_str(jget(t, "description"))) fn.obj["description"] = *jget(t, "description");
            if (schema && schema->type == JsonVal::Object) {
                fn.obj["parameters"] = *schema;
            } else {
                JsonVal p = jv_obj();
                p.obj["type"] = jv_str("object");
                p.obj["properties"] = jv_obj();
                fn.obj["parameters"] = std::move(p);
            }
            JsonVal ot = jv_obj();
            ot.obj["type"] = jv_str("function");
            ot.obj["function"] = std::move(fn);
            otools.arr.push_back(std::move(ot));
        }
        if (!otools.arr.empty()) out.obj["tools"] = std::move(otools);
    }
    if (const JsonVal* tc = jget(in, "tool_choice"); tc && tc->type == JsonVal::Object) {
        const std::string ty = jget_str(*tc, "type");
        if (ty == "auto") {
            if (out.has("tools")) out.obj["tool_choice"] = jv_str("auto");
        } else if (ty == "none") {
            out.obj["tool_choice"] = jv_str("none");
        } else if (ty == "any") {
            out.obj["tool_choice"] = jv_str("required");
        } else if (ty == "tool") {
            const std::string name = jget_str(*tc, "name");
            if (name.empty()) { err = "tool_choice.name: Field required"; return false; }
            JsonVal f = jv_obj();
            f.obj["name"] = jv_str(name);
            JsonVal o = jv_obj();
            o.obj["type"] = jv_str("function");
            o.obj["function"] = std::move(f);
            out.obj["tool_choice"] = std::move(o);
        } else {
            err = "tool_choice.type: expected \"auto\", \"any\", \"tool\" or \"none\"";
            return false;
        }
    }

    // System prompt (honor Anthropic cache_control: {"type": "ephemeral"} breakpoints for Tier-2 pinning).
    auto has_ephemeral_cc = [](const JsonVal& obj) -> bool {
        const JsonVal* cc = jget(obj, "cache_control");
        return cc && cc->type == JsonVal::Object && jget_str(*cc, "type") == "ephemeral";
    };
    int cache_bp_msg_idx = -1;
    JsonVal msgs = jv_arr();
    if (const JsonVal* sys = jget(in, "system"); sys && sys->type != JsonVal::Null) {
        std::string text;
        bool sys_cc = false;
        if (sys->type == JsonVal::String) {
            text = sys->str;
        } else if (sys->type == JsonVal::Array) {
            for (const auto& b : sys->arr) {
                if (b.type == JsonVal::String) {
                    if (!text.empty()) text += "\n";
                    text += b.str;
                    continue;
                }
                if (jget_str(b, "type") != "text") {
                    warnings.push_back("non-text system block skipped");
                    continue;
                }
                if (has_ephemeral_cc(b)) sys_cc = true;
                if (!text.empty()) text += "\n";
                text += jget_str(b, "text");
            }
        } else {
            err = "system: must be a string or an array of text blocks";
            return false;
        }
        if (!text.empty()) {
            detail::push_msg(msgs, "system", text);
            if (sys_cc) cache_bp_msg_idx = (int)msgs.arr.size() - 1;
        }
    }

    // Conversation.
    const JsonVal* jm = jget(in, "messages");
    if (!jm || jm->type != JsonVal::Array || jm->arr.empty()) {
        err = "messages: Field required (a non-empty array)";
        return false;
    }
    for (size_t mi = 0; mi < jm->arr.size(); ++mi) {
        const JsonVal& m = jm->arr[mi];
        const std::string where = "messages." + std::to_string(mi);
        if (m.type != JsonVal::Object) { err = where + ": must be an object"; return false; }
        const std::string role = jget_str(m, "role");
        if (role != "user" && role != "assistant") {
            err = where + ".role: expected \"user\" or \"assistant\"";
            return false;
        }
        const JsonVal* content = jget(m, "content");
        if (!content || content->type == JsonVal::Null) { err = where + ".content: Field required"; return false; }
        if (content->type == JsonVal::String) {
            detail::push_msg(msgs, role, content->str);
            continue;
        }
        if (content->type != JsonVal::Array) { err = where + ".content: must be a string or an array"; return false; }

        if (role == "user") {
            std::string pending;
            bool any_user_part = false;
            bool has_real_image = false;
            JsonVal mm_parts = jv_arr();
            auto flush_pending_text_to_mm = [&]() {
                if (any_user_part && !pending.empty()) {
                    JsonVal tp = jv_obj();
                    tp.obj["type"] = jv_str("text");
                    tp.obj["text"] = jv_str(pending);
                    mm_parts.arr.push_back(std::move(tp));
                }
                pending.clear();
                any_user_part = false;
            };
            auto flush = [&]() {
                if (has_real_image) {
                    flush_pending_text_to_mm();
                    JsonVal um = jv_obj();
                    um.obj["role"] = jv_str("user");
                    um.obj["content"] = std::move(mm_parts);
                    msgs.arr.push_back(std::move(um));
                    mm_parts = jv_arr();
                    has_real_image = false;
                } else if (any_user_part) {
                    detail::push_msg(msgs, "user", pending);
                }
                pending.clear();
                any_user_part = false;
            };
            auto add_text = [&](const std::string& t) {
                if (any_user_part && !pending.empty()) pending += "\n";
                pending += t;
                any_user_part = true;
            };
            bool user_cc = false;
            for (const auto& b : content->arr) {
                if (b.type == JsonVal::String) { add_text(b.str); continue; }
                const bool block_cc = has_ephemeral_cc(b);
                const std::string ty = jget_str(b, "type");
                if (ty == "text") {
                    add_text(jget_str(b, "text"));
                    if (block_cc) user_cc = true;
                } else if (ty == "image") {
                    if (block_cc) user_cc = true;
                    if (!vision_enabled) {
                        add_text(proto::kImageOmitted);
                        warnings.push_back("image block replaced with a text placeholder (model is text-only)");
                    } else {
                        JsonVal ip;
                        if (!detail::image_url_part(b, where + ".content", ip, err)) return false;
                        flush_pending_text_to_mm();
                        has_real_image = true;
                        mm_parts.arr.push_back(std::move(ip));
                    }
                } else if (ty == "document") {
                    add_text(detail::document_text(b, warnings));
                    if (block_cc) user_cc = true;
                } else if (ty == "tool_result") {
                    flush();
                    const std::string tool_use_id = jget_str(b, "tool_use_id");
                    if (tool_use_id.empty()) { err = where + ".content: tool_result.tool_use_id: Field required"; return false; }
                    JsonVal t = jv_obj();
                    t.obj["role"] = jv_str("tool");
                    t.obj["tool_call_id"] = jv_str(tool_use_id);
                    JsonVal parts;
                    if (vision_enabled && !detail::tool_result_parts(b, where + ".content", parts, warnings, err)) return false;
                    t.obj["content"] = parts.type == JsonVal::Array ? std::move(parts)
                                                                    : jv_str(detail::tool_result_text(b, warnings));
                    msgs.arr.push_back(std::move(t));
                    if (block_cc) cache_bp_msg_idx = (int)msgs.arr.size() - 1;
                } else if (ty == "thinking" || ty == "redacted_thinking") {
                    // not meaningful on a user turn
                } else {
                    warnings.push_back("unsupported user content block '" + ty.substr(0, 40) + "' skipped");
                }
            }
            flush();
            if (user_cc && !msgs.arr.empty()) cache_bp_msg_idx = (int)msgs.arr.size() - 1;
        } else {
            JsonVal a = jv_obj();
            a.obj["role"] = jv_str("assistant");
            std::string text, reasoning;
            JsonVal calls = jv_arr();
            bool asst_cc = false;
            for (const auto& b : content->arr) {
                if (b.type == JsonVal::String) { text += b.str; continue; }
                if (has_ephemeral_cc(b)) asst_cc = true;
                const std::string ty = jget_str(b, "type");
                if (ty == "text") {
                    text += jget_str(b, "text");
                } else if (ty == "thinking") {
                    reasoning += jget_str(b, "thinking"); // signature accepted and ignored
                } else if (ty == "redacted_thinking") {
                    // opaque: nothing to render
                } else if (ty == "tool_use") {
                    const std::string id = jget_str(b, "id");
                    const std::string name = jget_str(b, "name");
                    if (id.empty() || name.empty()) { err = where + ".content: tool_use needs id and name"; return false; }
                    const JsonVal* input = jget(b, "input");
                    JsonVal fn = jv_obj();
                    fn.obj["name"] = jv_str(name);
                    if (!input || input->type == JsonVal::Null) fn.obj["arguments"] = jv_str("{}");
                    else if (input->type == JsonVal::String) fn.obj["arguments"] = *input;
                    else fn.obj["arguments"] = jv_str(json_stringify_ordered(*input));
                    JsonVal c = jv_obj();
                    c.obj["id"] = jv_str(id);
                    c.obj["type"] = jv_str("function");
                    c.obj["function"] = std::move(fn);
                    calls.arr.push_back(std::move(c));
                } else {
                    warnings.push_back("unsupported assistant content block '" + ty.substr(0, 40) + "' skipped");
                }
            }
            a.obj["content"] = jv_str(text);
            if (!reasoning.empty()) a.obj["reasoning"] = jv_str(reasoning);
            if (!calls.arr.empty()) a.obj["tool_calls"] = std::move(calls);
            msgs.arr.push_back(std::move(a));
            if (asst_cc) cache_bp_msg_idx = (int)msgs.arr.size() - 1;
        }
    }
    if (cache_bp_msg_idx >= 0) {
        out.obj["_xe_cache_breakpoint_msg_idx"] = jv_int(cache_bp_msg_idx);
    }
    out.obj["messages"] = std::move(msgs);
    return true;
}

// ---- response assembly -----------------------------------------------------------------------

// Builds the assistant message from generation events. Every event method returns the SSE text to
// send when streaming (callers that do not stream ignore it) and also records the final content
// blocks for message_json(). Whitespace-only text between blocks (e.g. the newline before a tool
// call) is held back and dropped instead of becoming an empty-looking text block.
class MessageAssembler {
public:
    MessageAssembler(std::string id, std::string model) : id_(std::move(id)), model_(std::move(model)) {}

    const std::string& id() const { return id_; }

    std::string start(int prompt_tokens, int cached_tokens = 0) const {
        const int cached = std::max(0, std::min(cached_tokens, prompt_tokens));
        std::string msg = "{\"type\":\"message_start\",\"message\":{\"id\":" + json_escape(id_) +
                          ",\"type\":\"message\",\"role\":\"assistant\",\"model\":" + json_escape(model_) +
                          ",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":" +
                          std::to_string(prompt_tokens - cached) +
                          ",\"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":" + std::to_string(cached) +
                          ",\"output_tokens\":0}}}";
        return proto::sse_event("message_start", msg) + ping_event();
    }

    static std::string ping_event() { return proto::sse_event("ping", "{\"type\":\"ping\"}"); }

    static std::string error_event(const std::string& type, const std::string& message) {
        return proto::sse_event("error", error_body(type, message));
    }

    std::string thinking(const std::string& t) {
        if (t.empty()) return "";
        std::string out;
        if (open_ != Open::Thinking) {
            out += close_open();
            open_ = Open::Thinking;
            out += proto::sse_event("content_block_start",
                "{\"type\":\"content_block_start\",\"index\":" + std::to_string(index_) +
                ",\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}");
        }
        buf_ += t;
        out += delta("thinking_delta", "thinking", t);
        return out;
    }

    std::string text(const std::string& t) {
        if (t.empty()) return "";
        std::string out;
        std::string piece = t;
        if (open_ != Open::Text) {
            lead_ws_ += piece;
            if (proto::is_all_ws(lead_ws_)) return "";
            size_t a = 0;
            while (a < lead_ws_.size() && (lead_ws_[a] == ' ' || lead_ws_[a] == '\t' || lead_ws_[a] == '\r' || lead_ws_[a] == '\n')) ++a;
            piece = lead_ws_.substr(a);
            lead_ws_.clear();
            out += close_open();
            open_ = Open::Text;
            out += proto::sse_event("content_block_start",
                "{\"type\":\"content_block_start\",\"index\":" + std::to_string(index_) +
                ",\"content_block\":{\"type\":\"text\",\"text\":\"\"}}");
        }
        // Hold trailing whitespace until more text arrives, so a block never ends in the newline
        // that precedes a tool call.
        size_t b = piece.size();
        while (b > 0 && (piece[b - 1] == ' ' || piece[b - 1] == '\t' || piece[b - 1] == '\r' || piece[b - 1] == '\n')) --b;
        if (b == 0) {
            tail_ws_ += piece;
            return out;
        }
        std::string emit = tail_ws_ + piece.substr(0, b);
        tail_ws_ = piece.substr(b);
        buf_ += emit;
        out += delta("text_delta", "text", emit);
        return out;
    }

    std::string tool_use(const proto::ToolCallOut& tc) {
        std::string out = close_open();
        lead_ws_.clear();
        const std::string tid = to_tool_use_id(tc.id);
        const std::string raw_args = tc.arguments_json.empty() ? "{}" : tc.arguments_json;
        JsonVal input;
        if (!JsonParser::try_parse_strict(raw_args, input, false, JsonParser::Order::All) || input.type != JsonVal::Object) input = jv_obj();
        const std::string clean_args = json_stringify_ordered(input);
        out += proto::sse_event("content_block_start",
            "{\"type\":\"content_block_start\",\"index\":" + std::to_string(index_) +
            ",\"content_block\":{\"type\":\"tool_use\",\"id\":" + json_escape(tid) + ",\"name\":" + json_escape(tc.name) +
            ",\"input\":{}}}");
        out += proto::sse_event("content_block_delta",
            "{\"type\":\"content_block_delta\",\"index\":" + std::to_string(index_) +
            ",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":" + json_escape(clean_args) + "}}");
        out += proto::sse_event("content_block_stop",
            "{\"type\":\"content_block_stop\",\"index\":" + std::to_string(index_) + "}");
        blocks_.push_back("{\"type\":\"tool_use\",\"id\":" + json_escape(tid) + ",\"name\":" + json_escape(tc.name) +
                          ",\"input\":" + clean_args + "}");
        ++index_;
        ++tool_calls_;
        return out;
    }

    int tool_call_count() const { return tool_calls_; }

    // Closes any open block and emits message_delta + message_stop.
    std::string finish(const std::string& stop_reason, const std::string& stop_sequence, const proto::UsageCounts& u) {
        std::string out = close_open();
        lead_ws_.clear();
        out += proto::sse_event("message_delta",
            "{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":" + json_escape(stop_reason) +
            ",\"stop_sequence\":" + (stop_sequence.empty() ? std::string("null") : json_escape(stop_sequence)) +
            "},\"usage\":" + usage_json(u) + "}");
        out += proto::sse_event("message_stop", "{\"type\":\"message_stop\"}");
        return out;
    }

    // Non-streaming response body. Call after all events (closes any open block).
    std::string message_json(const std::string& stop_reason, const std::string& stop_sequence, const proto::UsageCounts& u) {
        close_open();
        std::string content = "[";
        for (size_t i = 0; i < blocks_.size(); ++i) {
            if (i) content += ",";
            content += blocks_[i];
        }
        content += "]";
        return "{\"id\":" + json_escape(id_) + ",\"type\":\"message\",\"role\":\"assistant\",\"model\":" + json_escape(model_) +
               ",\"content\":" + content + ",\"stop_reason\":" + json_escape(stop_reason) +
               ",\"stop_sequence\":" + (stop_sequence.empty() ? std::string("null") : json_escape(stop_sequence)) +
               ",\"usage\":" + usage_json(u) + "}";
    }

    // input_tokens excludes cache reads in this API: total prompt = input + cache_read + cache_creation.
    static std::string usage_json(const proto::UsageCounts& u) {
        const int cached = std::max(0, std::min(u.cached_tokens, u.prompt_tokens));
        return "{\"input_tokens\":" + std::to_string(u.prompt_tokens - cached) +
               ",\"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":" + std::to_string(cached) +
               ",\"output_tokens\":" + std::to_string(u.completion_tokens) + "}";
    }

private:
    enum class Open { None, Thinking, Text };

    std::string delta(const char* dtype, const char* field, const std::string& t) const {
        return proto::sse_event("content_block_delta",
            "{\"type\":\"content_block_delta\",\"index\":" + std::to_string(index_) +
            ",\"delta\":{\"type\":\"" + std::string(dtype) + "\",\"" + std::string(field) + "\":" + json_escape(t) + "}}");
    }

    std::string close_open() {
        std::string out;
        if (open_ == Open::Thinking) {
            const std::string sig = thinking_signature(buf_);
            out += proto::sse_event("content_block_delta",
                "{\"type\":\"content_block_delta\",\"index\":" + std::to_string(index_) +
                ",\"delta\":{\"type\":\"signature_delta\",\"signature\":" + json_escape(sig) + "}}");
            blocks_.push_back("{\"type\":\"thinking\",\"thinking\":" + json_escape(buf_) + ",\"signature\":" + json_escape(sig) + "}");
        } else if (open_ == Open::Text) {
            blocks_.push_back("{\"type\":\"text\",\"text\":" + json_escape(buf_) + "}");
            tail_ws_.clear();
        } else {
            return out;
        }
        out += proto::sse_event("content_block_stop",
            "{\"type\":\"content_block_stop\",\"index\":" + std::to_string(index_) + "}");
        ++index_;
        buf_.clear();
        open_ = Open::None;
        return out;
    }

    std::string id_;
    std::string model_;
    Open open_ = Open::None;
    int index_ = 0;
    int tool_calls_ = 0;
    std::string buf_;
    std::string lead_ws_;
    std::string tail_ws_;
    std::vector<std::string> blocks_;
};

} // namespace xe2::anthropic
