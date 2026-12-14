// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free checks of the native EXL3 (mul1) mapping for the Qwen3.5 / Qwen3.8 dense hybrid engine:
// upstream tensor names and geometry (turboderp/Qwen3.8-27B-exl3), the quantization_config contract, the fused-projection
// column offsets, the super-tile packing of one part, the fail-closed gates, and CPU parity of a fused projection.

#include "../src/qwen3_exl3.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace xe2;

namespace {

int g_pass = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
    ++g_pass;
}

template <class Fn>
void expect_throw(Fn&& fn, const char* msg) {
    try {
        fn();
    } catch (const std::exception&) {
        ++g_pass;
        return;
    }
    std::fprintf(stderr, "[FAIL] expected throw: %s\n", msg);
    std::exit(1);
}

// Qwen3.8-27B (config.json of turboderp/Qwen3.8-27B-exl3).
Q3Dims dims_27b() {
    Q3Dims g;
    g.H = 5120;
    g.I = 17408;
    g.Hq = 24;
    g.Hkv = 4;
    g.D = 256;
    g.Hk = 16;
    g.Hv = 48;
    return g;
}

const char* kP = "model.language_model.layers.";

void test_layer_plans_match_upstream_layout() {
    const Q3Dims g = dims_27b();
    const std::string l0 = std::string(kP) + "0";
    const Q3Exl3LayerPlan gdn = q3_exl3_layer_plan(l0, true, g);
    check(gdn.is_linear, "layer 0 is GDN");
    // Real tensor_storage: in_proj_qkv svh [10240], in_proj_z svh [6144], out_proj suh [6144] svh [5120].
    check(gdn.in_proj_qkvz.parts.size() == 2 && gdn.in_proj_qkvz.K == 5120 && gdn.in_proj_qkvz.N == 16384, "qkvz geometry");
    check(gdn.in_proj_qkvz.parts[0].base == l0 + ".linear_attn.in_proj_qkv" && gdn.in_proj_qkvz.parts[0].N == 10240, "in_proj_qkv");
    check(gdn.in_proj_qkvz.parts[1].base == l0 + ".linear_attn.in_proj_z" && gdn.in_proj_qkvz.parts[1].N == 6144, "in_proj_z");
    check(gdn.out_proj.parts.size() == 1 && gdn.out_proj.K == 6144 && gdn.out_proj.N == 5120, "out_proj");
    check(gdn.out_proj.parts[0].base == l0 + ".linear_attn.out_proj", "out_proj name");
    check(gdn.in_proj_a == l0 + ".linear_attn.in_proj_a" && gdn.in_proj_b == l0 + ".linear_attn.in_proj_b", "a/b stay plain");
    check(gdn.qkv_gate.parts.empty() && gdn.o_proj.parts.empty(), "GDN layer has no attention projections");

    const std::string l3 = std::string(kP) + "3";
    const Q3Exl3LayerPlan att = q3_exl3_layer_plan(l3, false, g);
    // q_proj svh [12288] (q | gate per head), k_proj svh [1024], v_proj [1024]; o_proj K = Hq*D = 6144.
    check(att.qkv_gate.parts.size() == 3 && att.qkv_gate.N == 14336 && att.qkv_gate.K == 5120, "qkv_gate geometry");
    check(att.qkv_gate.parts[0].base == l3 + ".self_attn.q_proj" && att.qkv_gate.parts[0].N == 12288, "q_proj");
    check(att.qkv_gate.parts[1].base == l3 + ".self_attn.k_proj" && att.qkv_gate.parts[1].N == 1024, "k_proj");
    check(att.qkv_gate.parts[2].base == l3 + ".self_attn.v_proj" && att.qkv_gate.parts[2].N == 1024, "v_proj");
    check(att.o_proj.K == 6144 && att.o_proj.N == 5120 && att.o_proj.parts[0].base == l3 + ".self_attn.o_proj", "o_proj");
    check(att.in_proj_qkvz.parts.empty(), "attention layer has no GDN projections");

    for (const Q3Exl3LayerPlan* p : {&gdn, &att}) {
        check(p->gate_up.parts.size() == 2 && p->gate_up.K == 5120 && p->gate_up.N == 34816, "gate_up geometry");
        check(p->down.parts.size() == 1 && p->down.K == 17408 && p->down.N == 5120, "down geometry");
    }
    check(gdn.gate_up.parts[0].base == l0 + ".mlp.gate_proj" && gdn.gate_up.parts[1].base == l0 + ".mlp.up_proj", "gate|up order");

    // Column offsets of the fused outputs: kernels read q|k|v and gate|up contiguously.
    check((q3_exl3_col_offsets(att.qkv_gate) == std::vector<int>{0, 12288, 13312}), "qkv col offsets");
    check((q3_exl3_col_offsets(gdn.in_proj_qkvz) == std::vector<int>{0, 10240}), "qkvz col offsets");
    check((q3_exl3_col_offsets(gdn.gate_up) == std::vector<int>{0, 17408}), "gate_up col offsets");

    // 6 EXL3 bases per GDN layer part count: qkv, z, out, gate, up, down; 7 per attention layer: q, k, v, o, gate, up, down.
    check(q3_exl3_layer_bases(gdn).size() == 6 && q3_exl3_layer_bases(att).size() == 7, "bases per layer");

    // Community checkpoints without the language_model infix map the same way.
    const Q3Exl3LayerPlan flat = q3_exl3_layer_plan("model.layers.7", true, g);
    check(flat.gate_up.parts[0].base == "model.layers.7.mlp.gate_proj", "flat prefix");

    const Q3Exl3ScratchDims sd = q3_exl3_scratch_dims(g);
    check(sd.max_k == 17408 && sd.max_part_n == 17408, "scratch dims of 27B (down_proj K, gate_proj N)");

    // The packed super-tile is byte-for-byte the size of the checkpoint trellis (real n_bytes of mlp.gate_proj b4).
    check(exl3_supertile_words(5120, 17408, 8) * 4 == 44564480u, "gate_proj packed bytes == trellis n_bytes");
    check(exl3_supertile_words(17408, 5120, 8) * 4 == 44564480u, "down_proj packed bytes == trellis n_bytes");
    check(exl3_supertile_words(5120, 248320, 12) * 4 == 953548800u, "lm_head b12 packed bytes == trellis n_bytes");
    check(q3_exl3_part_device_bytes(5120, 17408, 8) == 44564480u + 10240u + 34816u, "device bytes incl. suh/svh");
}

std::string tensor_entry(const std::string& base, double bpw) {
    std::ostringstream o;
    o << "\"" << base << "\": {\"stored_tensors\": {\"" << base << ".suh\": {\"dtype\": \"torch.float16\"}, \"" << base
      << ".svh\": {\"dtype\": \"torch.float16\"}, \"" << base << ".mul1\": {\"shape\": [], \"dtype\": \"torch.int32\"}, \""
      << base << ".trellis\": {\"dtype\": \"torch.int16\"}}, \"quant_format\": \"exl3\", \"bits_per_weight\": " << bpw
      << ", \"mul1_multiplier\": 2212286765}";
    return o.str();
}

void test_quantization_config_contract() {
    const Q3Dims g = dims_27b();
    std::string entries;
    for (int l = 0; l < 4; ++l) {
        const Q3Exl3LayerPlan p = q3_exl3_layer_plan(std::string(kP) + std::to_string(l), l != 3, g);
        for (const auto& b : q3_exl3_layer_bases(p)) entries += (entries.empty() ? "" : ",") + tensor_entry(b, 4.0);
    }
    // Plain tensors carry no quant_format and must not become EXL3 entries.
    entries += ",\"model.language_model.layers.0.linear_attn.in_proj_b\": {\"stored_tensors\": {\"x.weight\": {\"dtype\": \"torch.float16\"}}}";
    entries += "," + tensor_entry("lm_head", 6.0);
    const std::string json = "{\"quant_method\": \"exl3\", \"version\": \"1.4.2\", \"bits\": 4.0, \"head_bits\": 6, "
                             "\"calibration\": {\"rows\": 250, \"cols\": 2048}, \"out_scales\": \"always\", \"codebook\": \"mul1\", "
                             "\"mtp_bits\": 4, \"tensor_storage\": {" + entries + "}}";
    const Exl3Config cfg = Exl3Config::parse_json(json);
    check(cfg.codebook == "mul1" && cfg.head_bits == 6 && cfg.bits == 4.0, "header fields");
    for (int l = 0; l < 4; ++l) {
        const Q3Exl3LayerPlan p = q3_exl3_layer_plan(std::string(kP) + std::to_string(l), l != 3, g);
        for (const auto& b : q3_exl3_layer_bases(p)) {
            check(cfg.find_matrix(b) != nullptr && cfg.require_exl3_mul1(b).bits2 == 8, "4.0 bpw body tensors are b4 (bits2 = 8)");
        }
    }
    check(cfg.require_exl3_mul1("lm_head").bits2 == 12, "6.0 bpw head is b6 (bits2 = 12)");
    check(cfg.find_matrix("model.language_model.layers.0.linear_attn.in_proj_b") == nullptr, "in_proj_b is not EXL3");

    const std::string mcg = "{\"quant_method\": \"exl3\", \"codebook\": \"mcg\", \"tensor_storage\": {}}";
    expect_throw([&] { (void)Exl3Config::parse_json(mcg); }, "reject mcg checkpoint codebook");
    expect_throw([&] { (void)Exl3Config::parse_json("{\"quant_method\": \"awq\"}"); }, "reject non-exl3");
    expect_throw([&] { (void)cfg.require_exl3_mul1("model.language_model.layers.9.mlp.gate_proj"); }, "reject missing tensor entry");
}

// Raw trellis of a synthetic [K, N] projection.
std::vector<uint16_t> random_trellis(std::mt19937& rng, int K, int N, int bits2) {
    std::vector<uint16_t> raw(static_cast<size_t>(K / 16) * (N / 16) * (8 * bits2));
    for (auto& v : raw) v = static_cast<uint16_t>(rng());
    return raw;
}

std::vector<uint16_t> random_scales(std::mt19937& rng, int n) {
    std::uniform_real_distribution<float> mag(0.25f, 1.5f);
    std::vector<uint16_t> s(n);
    for (auto& v : s) v = exl3_f32_to_f16(((rng() & 1) ? 1.0f : -1.0f) * mag(rng));
    return s;
}

Exl3Config synthetic_config(const std::vector<std::pair<std::string, double>>& entries) {
    std::string e;
    for (const auto& [b, bpw] : entries) e += (e.empty() ? "" : ",") + tensor_entry(b, bpw);
    return Exl3Config::parse_json("{\"quant_method\": \"exl3\", \"codebook\": \"mul1\", \"tensor_storage\": {" + e + "}}");
}

void test_pack_part_and_fail_closed_gates() {
    std::mt19937 rng(20261212u);
    const int K = 256, N = 128;
    for (int bits2 : {8, 12}) {
        const Exl3Config cfg = synthetic_config({{"L.proj", bits2 / 2.0}});
        const Q3Exl3PartSpec spec{"L.proj", K, N};
        const auto raw = random_trellis(rng, K, N, bits2);
        Q3Exl3TrellisView tr;
        tr.data = raw.data();
        tr.shape = {K / 16, N / 16, 8 * bits2};
        tr.dtype_i16 = true;
        const auto suh = random_scales(rng, K), svh = random_scales(rng, N);

        const Q3Exl3HostPart hp = q3_exl3_pack_part(cfg, spec, tr, suh, svh, 640, 3);
        std::vector<uint32_t> ref;
        exl3_pack_supertile(raw.data(), K, N, bits2, ref, 1);
        check(hp.bits2 == bits2 && hp.K == K && hp.N == N && hp.col_offset == 640, "part descriptor");
        check(hp.w_pack == ref && hp.w_pack.size() == exl3_supertile_words(K, N, bits2), "part == canonical super-tile");
        check(hp.suh == suh && hp.svh == svh, "scales kept verbatim");

        // Gates.
        Q3Exl3TrellisView bad = tr;
        bad.dtype_i16 = false;
        expect_throw([&] { (void)q3_exl3_pack_part(cfg, spec, bad, suh, svh, 0); }, "reject non-int16 trellis");
        bad = tr;
        bad.shape = {K / 16, N / 16 + 8, 8 * bits2};
        expect_throw([&] { (void)q3_exl3_pack_part(cfg, spec, bad, suh, svh, 0); }, "reject N mismatch");
        bad = tr;
        bad.shape = {K / 16, N / 16, 8 * bits2 + 8};
        expect_throw([&] { (void)q3_exl3_pack_part(cfg, spec, bad, suh, svh, 0); }, "reject bitrate/words mismatch");
        expect_throw([&] { (void)q3_exl3_pack_part(cfg, spec, tr, std::vector<uint16_t>(K - 1), svh, 0); }, "reject short suh");
        expect_throw([&] { (void)q3_exl3_pack_part(cfg, spec, tr, suh, std::vector<uint16_t>(N + 1), 0); }, "reject long svh");
        expect_throw([&] { (void)q3_exl3_pack_part(cfg, Q3Exl3PartSpec{"L.other", K, N}, tr, suh, svh, 0); }, "reject unknown tensor");
        expect_throw([&] { (void)q3_exl3_pack_part(cfg, Q3Exl3PartSpec{"L.proj", 192, N}, tr, suh, svh, 0); }, "reject K % 128 != 0");
    }
    expect_throw([] { (void)q3_exl3_make_plan({{"a", 128, 128}, {"b", 256, 128}}); }, "reject parts with different K");
    expect_throw([] { q3_exl3_check_part_geometry({"x", 128, 100}, 8); }, "reject N % 128 != 0");
    expect_throw([] { q3_exl3_check_part_geometry({"x", 128, 128}, 9); }, "reject unsupported bits2");
}

// y = W x through the exact EXL3 factorization: ((x * suh) H128) T (H128) * svh.
std::vector<float> ref_matvec(const std::vector<uint16_t>& raw, const std::vector<uint16_t>& suh,
                              const std::vector<uint16_t>& svh, const std::vector<float>& x, int K, int N, int bits2) {
    std::vector<float> T;
    exl3_decode_raw_trellis_to_T(raw.data(), K, N, bits2, T);
    std::vector<float> xh(x.size());
    for (int b = 0; b < K; b += 128) {
        for (int k = 0; k < 128; ++k) xh[b + k] = x[b + k] * exl3_f16_to_f32(suh[b + k]);
        exl3_fwht_inplace(xh.data() + b, 128);
    }
    std::vector<float> y(N, 0.0f);
    for (int k = 0; k < K; ++k)
        for (int n = 0; n < N; ++n) y[n] += xh[k] * T[static_cast<size_t>(k) * N + n];
    for (int b = 0; b < N; b += 128) exl3_fwht_inplace(y.data() + b, 128);
    for (int n = 0; n < N; ++n) y[n] *= exl3_f16_to_f32(svh[n]);
    return y;
}

// A fused projection [part0 | part1]: running each part and writing it at its col_offset must equal one matvec through
// the concatenated dense matrix (what the consumer kernels read), for the real body (b4) and head (b6) bitrates.
void test_fused_projection_cpu_parity() {
    std::mt19937 rng(8675309u);
    const int K = 256;
    for (int bits2 : {8, 12}) {
        const Q3Exl3LinearPlan plan = q3_exl3_make_plan({{"p0", K, 128}, {"p1", K, 256}});
        const std::vector<int> off = q3_exl3_col_offsets(plan);
        std::vector<std::vector<uint16_t>> raws, suhs, svhs, dense;
        for (const auto& part : plan.parts) {
            raws.push_back(random_trellis(rng, K, part.N, bits2));
            suhs.push_back(random_scales(rng, K));
            svhs.push_back(random_scales(rng, part.N));
            dense.push_back(exl3_unpack_matrix_bf16(raws.back().data(), suhs.back().data(), svhs.back().data(), K, part.N, bits2));
        }
        std::vector<float> x(K);
        for (int k = 0; k < K; ++k) x[k] = std::sin(0.071f * (k + 1)) + 0.25f * std::cos(0.9f * k);

        std::vector<float> y_fused(plan.N, 0.0f), y_dense(plan.N, 0.0f);
        for (size_t i = 0; i < plan.parts.size(); ++i) {
            const int N = plan.parts[i].N;
            const auto y = ref_matvec(raws[i], suhs[i], svhs[i], x, K, N, bits2);
            for (int n = 0; n < N; ++n) y_fused[static_cast<size_t>(off[i]) + n] = y[n];
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) acc += x[k] * exl3_bf16_to_f32(dense[i][static_cast<size_t>(n) * K + k]);
                y_dense[static_cast<size_t>(off[i]) + n] = acc;
            }
        }
        double dot = 0, na = 0, nb = 0;
        for (int n = 0; n < plan.N; ++n) {
            dot += (double)y_fused[n] * y_dense[n];
            na += (double)y_fused[n] * y_fused[n];
            nb += (double)y_dense[n] * y_dense[n];
        }
        check(na > 0 && nb > 0 && dot / std::sqrt(na * nb) > 0.9999, "fused [p0|p1] EXL3 matvec == concatenated dense matvec");
    }
}

} // namespace

int main() {
    test_layer_plans_match_upstream_layout();
    test_quantization_config_contract();
    test_pack_part_and_fail_closed_gates();
    test_fused_projection_cpu_parity();
    std::printf("test_qwen3_exl3_cpu: %d checks passed\n", g_pass);
    return 0;
}
