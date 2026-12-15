// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/checkpoint_inspect.hpp"
#include "../src/hadamard_signs.hpp"
#include "../src/http_server.cpp"

#include <cassert>
#include <filesystem>
#include <fstream>
#include <sstream>

int main(int argc, char** argv) {
    namespace fs = std::filesystem;
    const auto dir = fs::temp_directory_path() / ("xe-inspect-" + std::to_string(getpid()));
    fs::create_directory(dir);
    std::ofstream(dir / "config.json") << R"({
        "model_type":"qwen4_moe","text_config":{"num_hidden_layers":40,"num_key_value_heads":2,"head_dim":256},
        "quantization_config":{"quant_method":"mixed","format_version":"1","tier":"XeBit4+INT8","had_block":128,"had_seed":101}
    })";
    const std::string header = R"({"weight":{"dtype":"I8","shape":[3],"data_offsets":[0,3]}})";
    {
        std::ofstream shard(dir / "part.safetensors", std::ios::binary);
        const uint64_t len = header.size();
        shard.write((const char*)&len, sizeof(len));
        shard << header << "abc";
    }
    const auto manifest_file = dir / "tensor_sha256_manifest.json";
    std::ofstream(manifest_file) << R"({"num_tensors":1,"tensors":{"weight":{"sha256":)"
        "\"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad\"}}}";
    std::ostringstream report;
    xe2::inspect_checkpoint(dir.string(), true, true, report);
    const auto inspected = JsonParser::parse(report.str());
    assert(inspected.at("effective_bpw").num == 8.0);
    assert(inspected.at("verified_tensors").as_int() == 1);
    assert(inspected.at("tensors").at("INT8").at("count").as_int() == 1);
    assert(inspected.at("vram_estimates").arr.size() == 4);
    std::ofstream(manifest_file) << R"({"num_tensors":1,"tensors":{"weight":")" << std::string(64, '0') << "\"}}";
    bool mismatch = false;
    try { xe2::inspect_checkpoint(dir.string(), true, true, report); }
    catch (const std::runtime_error& e) { mismatch = std::string_view(e.what()).find("mismatch") != std::string_view::npos; }
    assert(mismatch);
    // Place raw INT8 and packed weights alongside one another, as in a mixed tier.
    const std::string mixed_header = R"({
        "three.q_pack":{"dtype":"I32","shape":[6],"data_offsets":[0,24]},
        "three.u_pack":{"dtype":"BF16","shape":[1],"data_offsets":[24,26]},
        "three.d_row":{"dtype":"F32","shape":[1],"data_offsets":[26,30]},
        "four.q_pack":{"dtype":"I32","shape":[8],"data_offsets":[30,62]},
        "four.u_pack":{"dtype":"BF16","shape":[1],"data_offsets":[62,64]},
        "four.d_row":{"dtype":"F32","shape":[1],"data_offsets":[64,68]},
        "eight.q_pack":{"dtype":"I32","shape":[16],"data_offsets":[68,132]},
        "eight.u_pack":{"dtype":"BF16","shape":[1],"data_offsets":[132,134]},
        "eight.d_row":{"dtype":"F32","shape":[1],"data_offsets":[134,138]},
        "full.weight":{"dtype":"BF16","shape":[2],"data_offsets":[138,142]}
    })";
    {
        std::ofstream shard(dir / "mixed.safetensors", std::ios::binary);
        const uint64_t len = mixed_header.size();
        shard.write((const char*)&len, sizeof(len));
        shard << mixed_header << std::string(142, '\0');
    }
    std::ostringstream mixed_report;
    xe2::inspect_checkpoint(dir.string(), false, true, mixed_report);
    const auto mixed = JsonParser::parse(mixed_report.str());
    const auto& groups = mixed.at("tensors");
    assert(mixed.at("tensor_count").as_int() == 11);
    assert(groups.at("XeBit3").at("count").as_int() == 1);
    assert(groups.at("XeBit4").at("count").as_int() == 1);
    assert(groups.at("INT8").at("count").as_int() == 2);
    assert(groups.at("BF16").at("count").as_int() == 1);
    assert(std::abs(mixed.at("effective_bpw").num - 145.0 * 8 / 197) < 0.0001);
    fs::remove_all(dir);

    // Native EXL3 checkpoint inspection: 3D .trellis [K/16, N/16, 16*bits] + .suh/.svh/.mul1
    const auto exl3_dir = fs::temp_directory_path() / ("xe-inspect-exl3-" + std::to_string(getpid()));
    fs::create_directory(exl3_dir);
    std::ofstream(exl3_dir / "config.json") << R"({
        "model_type":"qwen4_moe","text_config":{"num_hidden_layers":40,"num_key_value_heads":2,"head_dim":256}
    })";
    std::ofstream(exl3_dir / "quantization_config.json") << R"({
        "quant_method":"exl3","version":"0.0.1","bits":4.17,"head_bits":5,"codebook":"mul1",
        "tensor_storage":{"proj":{"quant_format":"exl3","bits_per_weight":4.0,"stored_tensors":{"proj.mul1":{}}}}
    })";
    // [K/16=2, N/16=2, 64] I16 -> 1024 weights, 512 bytes trellis + 64 bytes suh + 64 bytes svh + 2 bytes mul1 = 642 bytes
    const std::string exl3_hdr = R"({
        "proj.trellis":{"dtype":"I16","shape":[2,2,64],"data_offsets":[0,512]},
        "proj.suh":{"dtype":"F16","shape":[32],"data_offsets":[512,576]},
        "proj.svh":{"dtype":"F16","shape":[32],"data_offsets":[576,640]},
        "proj.mul1":{"dtype":"I16","shape":[1],"data_offsets":[640,642]}
    })";
    {
        std::ofstream shard(exl3_dir / "model.safetensors", std::ios::binary);
        const uint64_t len = exl3_hdr.size();
        shard.write((const char*)&len, sizeof(len));
        shard << exl3_hdr << std::string(642, '\0');
    }
    std::ostringstream exl3_report;
    xe2::inspect_checkpoint(exl3_dir.string(), false, true, exl3_report);
    const auto exl3_insp = JsonParser::parse(exl3_report.str());
    assert(exl3_insp.at("quant_method").str == "exl3");
    assert(exl3_insp.at("tier").str == "EXL3-4.17");
    assert(exl3_insp.at("tensors").at("EXL3").at("count").as_int() == 1);
    assert(std::abs(exl3_insp.at("effective_bpw").num - (642.0 * 8.0 / 1024.0)) < 0.0001);
    bool missing_manifest = false;
    try { xe2::inspect_checkpoint(exl3_dir.string(), true, true, exl3_report); }
    catch (const std::runtime_error& e) {
        missing_manifest = std::string_view(e.what()).find("tensor_sha256_manifest.json") != std::string_view::npos;
    }
    assert(missing_manifest);
    fs::remove_all(exl3_dir);

    std::string sha_block(1000, 'a');
    assert(xe2::sha256_hex(reinterpret_cast<const uint8_t*>(sha_block.data()), sha_block.size()) ==
           "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3");

    Tokenizer tok;
    ChatTemplateOptions opt;
    opt.enable_thinking = false;
    opt.tools_json = {R"({"type":"function","function":{"name":"weather","description":"Forecast",)"
                      R"("parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}})"};
    const std::vector<ChatMessage> messages{
        {"developer", "Brief answers."},
        {"user", "Weather in Madrid?"},
        {"assistant", "", "Find current weather.", "", {{"call_01", "weather", R"({"city":"Madrid"})"}}},
        {"tool", R"({"temperature":15,"summary":"sunny"})", "", "call_01"}
    };
    const auto prompt = tok.apply_chat_template("gemma4", messages, opt);
    assert(prompt.find("<|turn>system\nBrief answers.") != std::string::npos);
    assert(prompt.find("<|tool>declaration:weather") != std::string::npos);
    assert(prompt.find("type:<|\"|>STRING<|\"|>") != std::string::npos);
    assert(prompt.find("<|tool_call>call:weather{city:<|\"|>Madrid<|\"|>}<tool_call|>") != std::string::npos);
    assert(prompt.ends_with("<|tool_response>response:weather{summary:<|\"|>sunny<|\"|>,temperature:15}<tool_response|>"));

    std::unordered_map<std::string, ToolParamSchema> tools{{"weather", {}}};
    const std::string call = R"(<|tool_call>call:weather{city:<|"|>Madrid, {Spain}<|"|>,options:[true,null,{x:-1.5}]}<tool_call|>)";
    ToolCallStreamParser streaming(tools, ToolFormat::Gemma);
    std::vector<ParsedToolCall> calls;
    for (char c : call) {
        auto parts = streaming.push(std::string(1, c));
        assert(parts.content.empty());
        for (auto& item : parts.calls) calls.push_back(std::move(item));
    }
    assert(streaming.finish().content.empty());
    assert(calls.size() == 1 && calls[0].name == "weather");
    assert(JsonParser::parse(calls[0].arguments_json).at("city").str == "Madrid, {Spain}");
    ToolCallStreamParser whole(tools, ToolFormat::Gemma);
    auto result = whole.push("Before " + call + " after");
    assert(result.calls.size() == 1 && result.calls[0].arguments_json == calls[0].arguments_json);
    assert(result.content == "Before  after");
    ToolCallStreamParser legacy(tools, ToolFormat::GemmaLegacy);
    assert(legacy.push("<|call>call:weather{}<call|>").calls.size() == 1);
    assert(legacy.push("<|call>call:unknown{}<call|>").calls.empty());

    opt.tools_json.clear();
    opt.enable_thinking = true;
    opt.effort = ThinkEffort::Low;
    const auto ink = tok.apply_chat_template("inkling2", {{"developer", "Be brief."}}, opt);
    assert(ink.find("Be brief.") != std::string::npos && ink.find("0.3") != std::string::npos);

    // DeepSeek-V4.1 reasoning efforts: off, low (50), high (75), xhigh/max (100), and numeric 1..100.
    {
        ChatTemplateOptions ds;
        ds.add_generation_prompt = true;
        ds.enable_thinking = true;
        ds.effort = ThinkEffort::Low;
        const auto s50 = tok.apply_chat_template("deepseek_v41", {{"user", "hi"}}, ds);
        assert(s50.find("Reasoning Effort: 50 ") != std::string::npos && s50.find("<think>") != std::string::npos);
        ds.effort = ThinkEffort::High;
        const auto s75 = tok.apply_chat_template("deepseek_v41", {{"user", "hi"}}, ds);
        assert(s75.find("Reasoning Effort: 75 ") != std::string::npos);
        ds.effort = ThinkEffort::XHigh;
        const auto s100 = tok.apply_chat_template("deepseek_v41", {{"user", "hi"}}, ds);
        assert(s100.find("Reasoning Effort: 100 ") != std::string::npos);
        ds.effort_numeric = 25;
        const auto s25 = tok.apply_chat_template("deepseek_v41", {{"user", "hi"}}, ds);
        assert(s25.find("Reasoning Effort: 25 ") != std::string::npos);
        ds.enable_thinking = false;
        ds.effort = ThinkEffort::Off;
        ds.effort_numeric = 0;
        const auto soff = tok.apply_chat_template("deepseek_v41", {{"user", "hi"}}, ds);
        assert(soff.find("Reasoning Effort:") == std::string::npos && soff.find("</think>") != std::string::npos);
    }

    // parse_thinking_options + build_capabilities_json for deepseek_v41: all efforts + numeric 1..100 + fail-closed.
    {
        const auto ddir = fs::temp_directory_path() / ("xe-inspect-dsv41-" + std::to_string(getpid()));
        fs::create_directory(ddir);
        std::ofstream(ddir / "tokenizer.json") << R"({"model":{"type":"BPE","vocab":{"a":0,"h":1,"i":2},"merges":[]},)"
            R"("added_tokens":[{"id":3,"content":"<think>","special":true},{"id":4,"content":"</think>","special":true}]})";
        Tokenizer dtok;
        assert(dtok.load(ddir.string()));
        fs::remove_all(ddir);

        HttpServerConfig dcfg;
        dcfg.model_family = "deepseek_v41";
        dcfg.max_seq = 4096;
        dcfg.default_thinking = true;
        dcfg.default_reasoning_effort = ThinkEffort::High;

        const std::string caps = build_capabilities_json(dcfg, dtok);
        const auto cj = JsonParser::parse(caps);
        const auto& effs = cj.at("reasoning_efforts").arr;
        assert(effs.size() == 4 && effs[0].str == "off" && effs[1].str == "low" &&
               effs[2].str == "high" && effs[3].str == "xhigh");

        auto check_eff = [&](const std::string& json_val, bool want_ok, bool want_think, ThinkEffort want_lvl, int want_num) {
            ChatTemplateOptions co;
            std::string perr;
            const std::string body = R"({"reasoning_effort":)" + json_val + "}";
            const bool ok = parse_thinking_options(JsonParser::parse(body), true, ThinkEffort::High, co, perr);
            assert(ok == want_ok);
            if (want_ok) {
                assert(co.enable_thinking == want_think && co.effort == want_lvl && co.effort_numeric == want_num);
            } else {
                assert(!perr.empty());
            }
        };
        check_eff("\"low\"", true, true, ThinkEffort::Low, 0);
        check_eff("\"high\"", true, true, ThinkEffort::High, 0);
        check_eff("\"xhigh\"", true, true, ThinkEffort::XHigh, 0);
        check_eff("\"max\"", true, true, ThinkEffort::XHigh, 0);
        check_eff("\"off\"", true, false, ThinkEffort::Off, 0);
        check_eff("0", true, false, ThinkEffort::Off, 0);
        check_eff("25", true, true, ThinkEffort::Low, 25);
        check_eff("75", true, true, ThinkEffort::High, 75);
        check_eff("100", true, true, ThinkEffort::XHigh, 100);
        check_eff("\"15\"", true, true, ThinkEffort::Low, 15);
        check_eff("101", false, false, ThinkEffort::Off, 0);
        check_eff("-1", false, false, ThinkEffort::Off, 0);
        check_eff("12.5", false, false, ThinkEffort::Off, 0);
        check_eff("\"999\"", false, false, ThinkEffort::Off, 0);
    }
    const auto body = JsonParser::parse(R"({"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"none"})");
    std::string error;
    assert(!parse_tools_and_choice(body, true, "inkling2", tok, opt, tools, error));
    assert(!error.empty());

    if (argc == 2) {
        std::ostringstream live;
        xe2::inspect_checkpoint(argv[1], false, true, live);
        const auto info = JsonParser::parse(live.str());
        assert(info.at("tensor_count").as_int() > 0);
        assert(info.at("tensors").at("XeBit4").at("count").as_int() > 0);
        assert(info.at("ngram_tables").type == JsonVal::Object);
    }
}
