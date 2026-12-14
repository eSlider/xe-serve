// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// OpenAI Responses API adapter: POST /v1/responses (the wire format of newer coding-agent CLIs).
//
// Request side: translate_request() maps `instructions` + `input` items (message, reasoning,
// function_call, function_call_output, custom_tool_call[_output]) + tools onto the OpenAI
// chat-completions body the server already validates and renders. Response side: ResponseAssembler
// turns generation events into a Response object or the Responses SSE event sequence.
// The HTTP server resolves previous_response_id and supplies the ordered input segments.
// Header-only and socket-free so it can be unit-tested without a GPU.
#include "json_mini.hpp"
#include "proto_common.hpp"

#include <algorithm>
#include <ranges>
#include <span>
#include <set>
#include <string>
#include <vector>

namespace xe2::responses {

using proto::jget;
using proto::jget_str;
using proto::jis_str;
using proto::jv_arr;
using proto::jv_bool;
using proto::jv_int;
using proto::jv_obj;
using proto::jv_str;

inline std::string error_body(const std::string& message, const std::string& type, const std::string& code = "") {
    return "{\"error\":{\"message\":" + json_escape(message) + ",\"type\":" + json_escape(type) +
           ",\"param\":null,\"code\":" + (code.empty() ? std::string("null") : json_escape(code)) + "}}";
}

inline std::string context_exceeded_message(int prompt_tokens, int max_prompt_tokens) {
    return "Your input exceeds the context window of this model: prompt is too long: " + std::to_string(prompt_tokens) +
           " tokens > " + std::to_string(max_prompt_tokens) + " maximum";
}

namespace detail {

// Text of a message content value (string or parts array). Media parts become placeholders.
inline std::string content_text(const JsonVal& c, std::vector<std::string>& warnings) {
    if (c.type == JsonVal::String) return c.str;
    std::string out;
    if (c.type != JsonVal::Array) return out;
    for (const auto& p : c.arr) {
        if (p.type == JsonVal::String) { out += p.str; continue; }
        const std::string ty = jget_str(p, "type");
        if (ty == "input_text" || ty == "output_text" || ty == "text" || ty == "summary_text" || ty == "reasoning_text") {
            out += jget_str(p, "text");
        } else if (ty == "refusal") {
            out += jget_str(p, "refusal");
        } else if (ty == "input_image") {
            if (!out.empty() && out.back() != '\n') out += "\n";
            out += proto::kImageOmitted;
            warnings.push_back("input_image replaced with a text placeholder (model is text-only)");
        } else if (ty == "input_file") {
            if (!out.empty() && out.back() != '\n') out += "\n";
            out += proto::kDocumentOmitted;
            warnings.push_back("input_file replaced with a text placeholder (model is text-only)");
        } else if (!ty.empty()) {
            warnings.push_back("unsupported Responses content part skipped");
        }
    }
    return out;
}

// Parts array holding at least one input_image -> chat content parts (text + image_url), for vision
// servers. Returns false, leaving `out` untouched, when there is no image so the text path applies.
inline bool multimodal_parts(const JsonVal& c, JsonVal& out, std::vector<std::string>& warnings) {
    if (c.type != JsonVal::Array ||
        std::ranges::none_of(c.arr, [](const JsonVal& p) { return jget_str(p, "type") == "input_image"; })) {
        return false;
    }
    out = jv_arr();
    auto push_text = [&](const std::string& t) {
        JsonVal tp = jv_obj();
        tp.obj["type"] = jv_str("text");
        tp.obj["text"] = jv_str(t);
        out.arr.push_back(std::move(tp));
    };
    for (const auto& p : c.arr) {
        if (p.type == JsonVal::String) { push_text(p.str); continue; }
        const std::string pty = jget_str(p, "type");
        if (pty == "input_text" || pty == "text") {
            push_text(jget_str(p, "text"));
        } else if (pty == "input_image") {
            std::string url = jget_str(p, "image_url");
            if (url.empty()) {
                if (const JsonVal* iu = jget(p, "image_url"); iu && iu->type == JsonVal::Object) url = jget_str(*iu, "url");
            }
            JsonVal iu = jv_obj();
            iu.obj["url"] = jv_str(url);
            JsonVal ip = jv_obj();
            ip.obj["type"] = jv_str("image_url");
            ip.obj["image_url"] = std::move(iu);
            out.arr.push_back(std::move(ip));
        } else if (pty == "input_file") {
            push_text(proto::kDocumentOmitted);
            warnings.push_back("input_file replaced with a text placeholder (model is text-only)");
        }
    }
    return true;
}

inline JsonVal string_param_schema() {
    JsonVal input = jv_obj();
    input.obj["type"] = jv_str("string");
    JsonVal props = jv_obj();
    props.obj["input"] = std::move(input);
    JsonVal req = jv_arr();
    req.arr.push_back(jv_str("input"));
    JsonVal p = jv_obj();
    p.obj["type"] = jv_str("object");
    p.obj["properties"] = std::move(props);
    p.obj["required"] = std::move(req);
    return p;
}

} // namespace detail

// Translates a Responses request body into an OpenAI chat-completions body. `custom_tools` receives
// the names of freeform ("custom") tools, which are exposed to the model as a function with one
// string parameter `input` and reported back as custom_tool_call items.
inline bool translate_request(const JsonVal& in, JsonVal& out, std::string& err,
                              std::vector<std::string>& warnings, std::set<std::string>& custom_tools,
                              bool vision_enabled = false,
                              std::span<const std::span<const JsonVal>> input_segments = {}) {
    if (in.type != JsonVal::Object) { err = "Body must be a JSON object"; return false; }
    if (const JsonVal* prev = jget(in, "previous_response_id"); prev && prev->type == JsonVal::String && !prev->str.empty()) {
        err = "previous_response_id must be resolved before translation";
        return false;
    }
    out = jv_obj();
    custom_tools.clear();

    if (const JsonVal* v = jget(in, "max_output_tokens"); v && v->type != JsonVal::Null) {
        if (v->type != JsonVal::Number) { err = "max_output_tokens must be a number"; return false; }
        out.obj["max_tokens"] = *v;
    }
    for (const char* k : {"temperature", "top_p", "top_k", "min_p", "presence_penalty",
                          "frequency_penalty", "repetition_penalty", "penalty_last_n", "typical_p", "seed",
                          "thinking_token_budget", "reasoning_budget", "chat_template_kwargs"}) {
        if (const JsonVal* v = jget(in, k); v && v->type != JsonVal::Null) out.obj[k] = *v;
    }
    if (const JsonVal* v = jget(in, "stream"); v && v->type != JsonVal::Null) out.obj["stream"] = *v;
    if (const JsonVal* r = jget(in, "reasoning"); r && r->type == JsonVal::Object) {
        JsonVal ro = jv_obj();
        if (const JsonVal* ef = jget(*r, "effort")) ro.obj["effort"] = *ef;
        if (const JsonVal* bt = jget(*r, "budget_tokens")) ro.obj["budget_tokens"] = *bt;
        if (const JsonVal* mt = jget(*r, "max_tokens")) ro.obj["max_tokens"] = *mt;
        if (!ro.obj.empty()) out.obj["reasoning"] = std::move(ro);
    }
    if (const JsonVal* t = jget(in, "text"); t && t->type != JsonVal::Null) {
        if (t->type != JsonVal::Object) { err = "text must be an object"; return false; }
        if (const JsonVal* f = jget(*t, "format"); f && f->type != JsonVal::Null) {
            const std::string type = jget_str(*f, "type");
            if (type != "text" && type != "json_object" && type != "json_schema") {
                err = "text.format must be an object with type \"text\", \"json_object\" or \"json_schema\"";
                return false;
            }
            if (type != "text") {
                JsonVal format = jv_obj();
                format.obj["type"] = jv_str(type);
                if (type == "json_schema") {
                    JsonVal schema = jv_obj();
                    for (const char* k : {"name", "schema", "strict", "description"}) {
                        if (const JsonVal* v = jget(*f, k)) schema.obj[k] = *v;
                    }
                    format.obj["json_schema"] = std::move(schema);
                }
                out.obj["response_format"] = std::move(format);
            }
        }
    }

    // Tools.
    if (const JsonVal* tools = jget(in, "tools"); tools && tools->type != JsonVal::Null) {
        if (tools->type != JsonVal::Array) { err = "'tools' must be an array"; return false; }
        JsonVal otools = jv_arr();
        for (size_t i = 0; i < tools->arr.size(); ++i) {
            const JsonVal& t = tools->arr[i];
            const std::string ty = jget_str(t, "type");
            if (ty != "function" && ty != "custom") {
                warnings.push_back("unsupported Responses tool type skipped");
                continue;
            }
            const std::string name = jget_str(t, "name");
            if (name.empty()) { err = "tools[" + std::to_string(i) + "].name must be a non-empty string"; return false; }
            JsonVal fn = jv_obj();
            fn.obj["name"] = jv_str(name);
            if (jis_str(jget(t, "description"))) fn.obj["description"] = *jget(t, "description");
            if (ty == "custom") {
                custom_tools.insert(name);
                fn.obj["parameters"] = detail::string_param_schema();
            } else if (const JsonVal* p = jget(t, "parameters"); p && p->type == JsonVal::Object) {
                fn.obj["parameters"] = *p;
            }
            JsonVal ot = jv_obj();
            ot.obj["type"] = jv_str("function");
            ot.obj["function"] = std::move(fn);
            otools.arr.push_back(std::move(ot));
        }
        if (!otools.arr.empty()) out.obj["tools"] = std::move(otools);
    }
    if (const JsonVal* tc = jget(in, "tool_choice"); tc && tc->type != JsonVal::Null) {
        if (tc->type == JsonVal::String) {
            if (tc->str == "auto" || tc->str == "none" || tc->str == "required") {
                if (tc->str != "auto" || out.has("tools")) out.obj["tool_choice"] = *tc;
            } else {
                err = "Invalid 'tool_choice': expected \"auto\", \"none\", \"required\" or a tool object";
                return false;
            }
        } else if (tc->type == JsonVal::Object) {
            const std::string ty = jget_str(*tc, "type");
            if (ty == "function" || ty == "custom") {
                const std::string name = jget_str(*tc, "name");
                if (name.empty()) { err = "tool_choice.name must be a non-empty string"; return false; }
                JsonVal f = jv_obj();
                f.obj["name"] = jv_str(name);
                JsonVal o = jv_obj();
                o.obj["type"] = jv_str("function");
                o.obj["function"] = std::move(f);
                out.obj["tool_choice"] = std::move(o);
            } else {
                warnings.push_back("unsupported Responses tool_choice type treated as \"auto\"");
            }
        }
    }

    // Conversation.
    JsonVal msgs = jv_arr();
    if (const JsonVal* ins = jget(in, "instructions"); ins && ins->type == JsonVal::String && !ins->str.empty()) {
        JsonVal m = jv_obj();
        m.obj["role"] = jv_str("system");
        m.obj["content"] = *ins;
        msgs.arr.push_back(std::move(m));
    }
    const JsonVal* input = jget(in, "input");
    if (input_segments.empty() && (!input || input->type == JsonVal::Null)) {
        err = "Missing 'input'";
        return false;
    }
    if (input_segments.empty() && input->type == JsonVal::String) {
        JsonVal m = jv_obj();
        m.obj["role"] = jv_str("user");
        m.obj["content"] = *input;
        msgs.arr.push_back(std::move(m));
    } else if (!input_segments.empty() || input->type == JsonVal::Array) {
        const std::span<const JsonVal> single = input_segments.empty()
            ? std::span<const JsonVal>(input->arr) : std::span<const JsonVal>{};
        if (input_segments.empty()) input_segments = {&single, 1};
        long cur_assistant = -1; // index in msgs of the assistant turn still being assembled
        std::string pending_reasoning;
        auto new_assistant = [&]() -> JsonVal& {
            JsonVal a = jv_obj();
            a.obj["role"] = jv_str("assistant");
            a.obj["content"] = jv_str("");
            if (!pending_reasoning.empty()) a.obj["reasoning"] = jv_str(pending_reasoning);
            pending_reasoning.clear();
            msgs.arr.push_back(std::move(a));
            cur_assistant = (long)msgs.arr.size() - 1;
            return msgs.arr.back();
        };
        auto add_call = [&](const std::string& call_id, const std::string& name, const std::string& args) {
            JsonVal* a = (cur_assistant >= 0 && pending_reasoning.empty()) ? &msgs.arr[(size_t)cur_assistant] : &new_assistant();
            if (!a->has("tool_calls")) a->obj["tool_calls"] = jv_arr();
            JsonVal fn = jv_obj();
            fn.obj["name"] = jv_str(name);
            fn.obj["arguments"] = jv_str(args.empty() ? "{}" : args);
            JsonVal c = jv_obj();
            c.obj["id"] = jv_str(call_id);
            c.obj["type"] = jv_str("function");
            c.obj["function"] = std::move(fn);
            a->obj["tool_calls"].arr.push_back(std::move(c));
        };
        size_t i = 0;
        for (const JsonVal& it : input_segments | std::views::join) {
            const std::string where = "input[" + std::to_string(i++) + "]";
            if (it.type != JsonVal::Object) { err = where + " must be an object"; return false; }
            std::string ty = jget_str(it, "type");
            if (ty.empty() && jget(it, "role")) ty = "message";
            if (ty == "message") {
                std::string role = jget_str(it, "role");
                if (role != "user" && role != "assistant" && role != "system" && role != "developer") {
                    err = where + ".role must be user, assistant, system or developer";
                    return false;
                }
                const JsonVal* c = jget(it, "content");
                JsonVal mm_arr;
                const bool built_mm = vision_enabled && role == "user" && c && detail::multimodal_parts(*c, mm_arr, warnings);
                std::string text = (c && !built_mm) ? detail::content_text(*c, warnings) : "";
                if (role == "assistant") {
                    const bool reuse = cur_assistant >= 0 && pending_reasoning.empty() &&
                                       !msgs.arr[(size_t)cur_assistant].has("tool_calls");
                    JsonVal& a = reuse ? msgs.arr[(size_t)cur_assistant] : new_assistant();
                    a.obj["content"].str += text;
                } else {
                    JsonVal m = jv_obj();
                    m.obj["role"] = jv_str(role);
                    if (built_mm) m.obj["content"] = std::move(mm_arr);
                    else m.obj["content"] = jv_str(text);
                    msgs.arr.push_back(std::move(m));
                    cur_assistant = -1;
                    pending_reasoning.clear();
                }
            } else if (ty == "reasoning") {
                std::string r;
                if (const JsonVal* s = jget(it, "summary")) r += detail::content_text(*s, warnings);
                if (const JsonVal* c = jget(it, "content")) {
                    std::string ct = detail::content_text(*c, warnings);
                    if (!ct.empty()) r = r.empty() ? ct : r + "\n" + ct;
                }
                if (!r.empty()) {
                    // Reasoning opens a new assistant turn when one is already under way.
                    if (cur_assistant >= 0) cur_assistant = -1;
                    pending_reasoning += r;
                }
            } else if (ty == "function_call") {
                const std::string call_id = jget_str(it, "call_id", jget_str(it, "id"));
                const std::string name = jget_str(it, "name");
                if (call_id.empty() || name.empty()) { err = where + ": function_call needs call_id and name"; return false; }
                std::string args = "{}";
                if (const JsonVal* a = jget(it, "arguments"); a && a->type != JsonVal::Null) {
                    if (a->type == JsonVal::String) args = a->str.empty() ? "{}" : a->str;
                    else if (a->type == JsonVal::Object) args = json_stringify_ordered(*a);
                }
                add_call(call_id, name, args);
            } else if (ty == "custom_tool_call") {
                const std::string call_id = jget_str(it, "call_id", jget_str(it, "id"));
                const std::string name = jget_str(it, "name");
                if (call_id.empty() || name.empty()) { err = where + ": custom_tool_call needs call_id and name"; return false; }
                JsonVal args = jv_obj();
                args.obj["input"] = jv_str(jget_str(it, "input"));
                add_call(call_id, name, json_stringify(args));
            } else if (ty == "function_call_output" || ty == "custom_tool_call_output") {
                const std::string call_id = jget_str(it, "call_id");
                if (call_id.empty()) { err = where + ": " + ty + " needs call_id"; return false; }
                const JsonVal* o = jget(it, "output");
                JsonVal m = jv_obj();
                m.obj["role"] = jv_str("tool");
                m.obj["tool_call_id"] = jv_str(call_id);
                JsonVal mm_arr;
                if (vision_enabled && o && detail::multimodal_parts(*o, mm_arr, warnings)) {
                    m.obj["content"] = std::move(mm_arr);
                } else {
                    m.obj["content"] = jv_str(o ? detail::content_text(*o, warnings) : "");
                }
                msgs.arr.push_back(std::move(m));
                cur_assistant = -1;
                pending_reasoning.clear();
            } else {
                warnings.push_back("unsupported Responses input item skipped");
            }
        }
    } else {
        err = "'input' must be a string or an array of items";
        return false;
    }
    if (msgs.arr.empty()) { err = "'input' contains no messages"; return false; }
    out.obj["messages"] = std::move(msgs);
    return true;
}

// Builds the Response from generation events. Every event method returns the SSE text to send when
// streaming and records the final output items for response_json().
class ResponseAssembler {
public:
    ResponseAssembler(std::string id, std::string model, long long created_at, std::set<std::string> custom_tools = {})
        : id_(std::move(id)), model_(std::move(model)), created_at_(created_at), custom_tools_(std::move(custom_tools)) {}

    const std::string& id() const { return id_; }
    const std::vector<std::string>& output_items() const { return items_; }

    void history(std::string previous_id, bool store) {
        previous_id_ = std::move(previous_id);
        store_ = store;
    }

    void stored(bool value) { store_ = value; }

    std::string begin() {
        const std::string r = response_json("in_progress", nullptr, false);
        std::string out = ev("response.created", "\"response\":" + r);
        out += ev("response.in_progress", "\"response\":" + r);
        return out;
    }

    std::string reasoning(const std::string& d) {
        if (d.empty()) return "";
        std::string out;
        if (open_ != Open::Reasoning) {
            out += close_open();
            open_ = Open::Reasoning;
            item_id_ = proto::make_id("rs_");
            out_index_ = next_index_++;
            out += ev("response.output_item.added",
                      oi() + ",\"item\":{\"type\":\"reasoning\",\"id\":" + json_escape(item_id_) + ",\"summary\":[]}");
            out += ev("response.reasoning_summary_part.added",
                      item_ref() + ",\"summary_index\":0,\"part\":{\"type\":\"summary_text\",\"text\":\"\"}");
        }
        buf_ += d;
        out += ev("response.reasoning_summary_text.delta", item_ref() + ",\"summary_index\":0,\"delta\":" + json_escape(d));
        return out;
    }

    std::string text(const std::string& d) {
        if (d.empty()) return "";
        std::string out;
        std::string piece = d;
        if (open_ != Open::Message) {
            lead_ws_ += piece;
            if (proto::is_all_ws(lead_ws_)) return "";
            size_t a = 0;
            while (a < lead_ws_.size() && (lead_ws_[a] == ' ' || lead_ws_[a] == '\t' || lead_ws_[a] == '\r' || lead_ws_[a] == '\n')) ++a;
            piece = lead_ws_.substr(a);
            lead_ws_.clear();
            out += close_open();
            open_ = Open::Message;
            item_id_ = proto::make_id("msg_");
            out_index_ = next_index_++;
            out += ev("response.output_item.added",
                      oi() + ",\"item\":{\"type\":\"message\",\"id\":" + json_escape(item_id_) +
                      ",\"status\":\"in_progress\",\"role\":\"assistant\",\"content\":[]}");
            out += ev("response.content_part.added",
                      item_ref() + ",\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[]}");
        }
        size_t b = piece.size();
        while (b > 0 && (piece[b - 1] == ' ' || piece[b - 1] == '\t' || piece[b - 1] == '\r' || piece[b - 1] == '\n')) --b;
        if (b == 0) {
            tail_ws_ += piece;
            return out;
        }
        std::string emit = tail_ws_ + piece.substr(0, b);
        tail_ws_ = piece.substr(b);
        buf_ += emit;
        out += ev("response.output_text.delta", item_ref() + ",\"content_index\":0,\"delta\":" + json_escape(emit));
        return out;
    }

    std::string tool_call(const proto::ToolCallOut& tc) {
        std::string out = close_open();
        lead_ws_.clear();
        const int idx = next_index_++;
        const std::string args = tc.arguments_json.empty() ? "{}" : tc.arguments_json;
        const std::string oidx = "\"output_index\":" + std::to_string(idx);
        if (custom_tools_.count(tc.name)) {
            const std::string iid = proto::make_id("ctc_");
            std::string input = args;
            JsonVal jv;
            if (JsonParser::try_parse_strict(args, jv) && jv.type == JsonVal::Object && jv.has("input") &&
                jv.at("input").type == JsonVal::String) {
                input = jv.at("input").str;
            }
            const std::string ref = "\"item_id\":" + json_escape(iid) + "," + oidx;
            out += ev("response.output_item.added",
                      oidx + ",\"item\":{\"type\":\"custom_tool_call\",\"id\":" + json_escape(iid) + ",\"call_id\":" +
                      json_escape(tc.id) + ",\"name\":" + json_escape(tc.name) + ",\"input\":\"\",\"status\":\"in_progress\"}");
            out += ev("response.custom_tool_call_input.delta", ref + ",\"delta\":" + json_escape(input));
            out += ev("response.custom_tool_call_input.done", ref + ",\"input\":" + json_escape(input));
            const std::string item = "{\"type\":\"custom_tool_call\",\"id\":" + json_escape(iid) + ",\"call_id\":" +
                                     json_escape(tc.id) + ",\"name\":" + json_escape(tc.name) + ",\"input\":" +
                                     json_escape(input) + ",\"status\":\"completed\"}";
            out += ev("response.output_item.done", oidx + ",\"item\":" + item);
            items_.push_back(item);
        } else {
            const std::string iid = proto::make_id("fc_");
            const std::string ref = "\"item_id\":" + json_escape(iid) + "," + oidx;
            out += ev("response.output_item.added",
                      oidx + ",\"item\":{\"type\":\"function_call\",\"id\":" + json_escape(iid) + ",\"call_id\":" +
                      json_escape(tc.id) + ",\"name\":" + json_escape(tc.name) + ",\"arguments\":\"\",\"status\":\"in_progress\"}");
            out += ev("response.function_call_arguments.delta", ref + ",\"delta\":" + json_escape(args));
            out += ev("response.function_call_arguments.done", ref + ",\"arguments\":" + json_escape(args));
            const std::string item = "{\"type\":\"function_call\",\"id\":" + json_escape(iid) + ",\"call_id\":" +
                                     json_escape(tc.id) + ",\"name\":" + json_escape(tc.name) + ",\"arguments\":" +
                                     json_escape(args) + ",\"status\":\"completed\"}";
            out += ev("response.output_item.done", oidx + ",\"item\":" + item);
            items_.push_back(item);
        }
        ++tool_calls_;
        return out;
    }

    int tool_call_count() const { return tool_calls_; }

    // Closes open items and emits response.completed. A length cut-off still ends with
    // response.completed (clients then continue the turn), but the Response carries
    // status "incomplete" and incomplete_details.reason = "max_output_tokens".
    std::string finish_items() {
        std::string out = close_open();
        lead_ws_.clear();
        return out;
    }

    std::string finish(const proto::UsageCounts& u, bool truncated, const std::string& timings = "") {
        std::string out = finish_items();
        out += ev("response.completed", "\"response\":" +
                  response_json(truncated ? "incomplete" : "completed", &u, truncated, timings));
        return out;
    }

    std::string failed(const std::string& message) {
        std::string out = close_open();
        std::string r = response_json("failed", nullptr, false);
        // Splice the error object in place of the null error field.
        const std::string needle = "\"error\":null";
        size_t p = r.find(needle);
        if (p != std::string::npos) {
            r.replace(p, needle.size(), "\"error\":{\"code\":\"server_error\",\"message\":" + json_escape(message) + "}");
        }
        out += ev("response.failed", "\"response\":" + r);
        return out;
    }

    // Full Response object. `u` may be null (no usage yet). Closes any open item.
    std::string response_json(const std::string& status, const proto::UsageCounts* u, bool truncated,
                              const std::string& timings = "") {
        if (status != "in_progress") close_open();
        std::string output = "[";
        for (size_t i = 0; i < items_.size(); ++i) {
            if (i) output += ",";
            output += items_[i];
        }
        output += "]";
        std::string usage = "null";
        if (u) {
            const int cached = std::max(0, std::min(u->cached_tokens, u->prompt_tokens));
            usage = "{\"input_tokens\":" + std::to_string(u->prompt_tokens) +
                    ",\"input_tokens_details\":{\"cached_tokens\":" + std::to_string(cached) +
                    "},\"output_tokens\":" + std::to_string(u->completion_tokens) +
                    ",\"output_tokens_details\":{\"reasoning_tokens\":" + std::to_string(u->reasoning_tokens) +
                    "},\"total_tokens\":" + std::to_string(u->prompt_tokens + u->completion_tokens) + "}";
        }
        return "{\"id\":" + json_escape(id_) + ",\"object\":\"response\",\"created_at\":" + std::to_string(created_at_) +
               ",\"status\":" + json_escape(status) + ",\"model\":" + json_escape(model_) + ",\"output\":" + output +
               ",\"usage\":" + usage + ",\"previous_response_id\":" +
               (previous_id_.empty() ? std::string("null") : json_escape(previous_id_)) +
               ",\"store\":" + (store_ ? "true" : "false") +
               (timings.empty() ? "" : ",\"timings\":" + timings) +
               ",\"error\":null,\"incomplete_details\":" +
               (truncated ? std::string("{\"reason\":\"max_output_tokens\"}") : std::string("null")) + "}";
    }

private:
    enum class Open { None, Reasoning, Message };

    std::string ev(const char* type, const std::string& fields) {
        return proto::sse_event(type, "{\"type\":\"" + std::string(type) + "\",\"sequence_number\":" +
                                          std::to_string(seq_++) + "," + fields + "}");
    }
    std::string oi() const { return "\"output_index\":" + std::to_string(out_index_); }
    std::string item_ref() const { return "\"item_id\":" + json_escape(item_id_) + "," + oi(); }

    std::string close_open() {
        std::string out;
        if (open_ == Open::Reasoning) {
            out += ev("response.reasoning_summary_text.done", item_ref() + ",\"summary_index\":0,\"text\":" + json_escape(buf_));
            out += ev("response.reasoning_summary_part.done",
                      item_ref() + ",\"summary_index\":0,\"part\":{\"type\":\"summary_text\",\"text\":" + json_escape(buf_) + "}");
            const std::string item = "{\"type\":\"reasoning\",\"id\":" + json_escape(item_id_) +
                                     ",\"summary\":[{\"type\":\"summary_text\",\"text\":" + json_escape(buf_) + "}]}";
            out += ev("response.output_item.done", oi() + ",\"item\":" + item);
            items_.push_back(item);
        } else if (open_ == Open::Message) {
            const std::string part = "{\"type\":\"output_text\",\"text\":" + json_escape(buf_) + ",\"annotations\":[]}";
            out += ev("response.output_text.done", item_ref() + ",\"content_index\":0,\"text\":" + json_escape(buf_));
            out += ev("response.content_part.done", item_ref() + ",\"content_index\":0,\"part\":" + part);
            const std::string item = "{\"type\":\"message\",\"id\":" + json_escape(item_id_) +
                                     ",\"status\":\"completed\",\"role\":\"assistant\",\"content\":[" + part + "]}";
            out += ev("response.output_item.done", oi() + ",\"item\":" + item);
            items_.push_back(item);
            tail_ws_.clear();
        } else {
            return out;
        }
        buf_.clear();
        open_ = Open::None;
        return out;
    }

    std::string id_;
    std::string previous_id_;
    bool store_ = false;
    std::string model_;
    long long created_at_ = 0;
    std::set<std::string> custom_tools_;
    Open open_ = Open::None;
    std::string item_id_;
    int out_index_ = 0;
    int next_index_ = 0;
    int seq_ = 0;
    int tool_calls_ = 0;
    std::string buf_;
    std::string lead_ws_;
    std::string tail_ws_;
    std::vector<std::string> items_;
};

} // namespace xe2::responses
