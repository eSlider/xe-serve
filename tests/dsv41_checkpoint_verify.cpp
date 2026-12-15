// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only verifier for a DeepSeek-V4.1-Flash checkpoint directory against
// docs/DEEPSEEK-V41-FLASH-CHECKPOINT-SCHEMA.md. It runs the engine's own loader in dry mode
// (DeepseekV41Model::validate): config, every tensor name / dtype / shape, the expert format (MXFP4 or XeBit3, incl.
// the Hadamard sign hashes), the Engram hash metadata and every Engram table (FP8 or LM4 header + first/last row
// decode). No GPU, no Level Zero device is touched.
//
//   dsv41_checkpoint_verify <model_dir> [--engram-dir DIR]... [--engram-format auto|fp8|lm4]
// Exit 0 = the engine would load this checkpoint; 1 = it would refuse it (the reason is printed); 2 = bad usage.
//
// Build (one line): g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/dsv41_checkpoint_verify.cpp
//        src/deepseek_v41_model.cpp src/deepseek_v41_engram.cpp src/l0_runtime.cpp src/safetensors.cpp -lze_loader -lpthread
#include "deepseek_v41_model.hpp"

#include <cstdio>
#include <cstring>
#include <exception>
#include <string>

int main(int argc, char** argv) {
    using namespace xe2;
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <model_dir> [--engram-dir DIR]... [--engram-format auto|fp8|lm4]\n", argv[0]);
        return 2;
    }
    DeepseekV41Options opt;
    std::string dir = argv[1];
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--engram-dir" && i + 1 < argc) {
            opt.engram_dirs.push_back(argv[++i]);
        } else if (a == "--engram-format" && i + 1 < argc) {
            std::string f = argv[++i];
            if (f == "auto") opt.engram_format = DsEngramFormat::Auto;
            else if (f == "fp8") opt.engram_format = DsEngramFormat::Fp8;
            else if (f == "lm4") opt.engram_format = DsEngramFormat::Lm4;
            else { std::fprintf(stderr, "unknown --engram-format %s\n", f.c_str()); return 2; }
        } else {
            std::fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    try {
        std::printf("%s", DeepseekV41Model::validate(dir, opt).c_str());
        std::printf("VERIFY PASS %s\n", dir.c_str());
        return 0;
    } catch (const std::exception& e) {
        std::printf("VERIFY FAIL %s\n  %s\n", dir.c_str(), e.what());
        return 1;
    }
}
