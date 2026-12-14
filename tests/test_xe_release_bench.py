#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""GPU-free unit tests for tools/xe_release_bench.py."""

from __future__ import annotations

import io
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import xe_release_bench as rb  # noqa: E402


def test_parse_cli_metrics() -> None:
    sample_log = """
[L0] Device 1: Intel(R) Graphics [0xe223] (pci=0xe223, ip=20.2.0, arch=bmg_g31, VRAM=30.30 GiB)
[Qwen4] Loaded 40L (dense=8b, moe=4/4b, hc=8b, lmh=8b, mtp=yes, draftV=0) in 4.12s | VRAM weights=18.74 GiB
[Qwen4] Shared phase scratch arena: 108.4 MiB (saved 193.8 MiB vs unaliased)
[Qwen4] Total VRAM allocated (weights + M=1024 arena, kv=k8v4 unified-paged@1048576, pool<=10.42 GiB): 19.12 GiB
[prefill] 8192 tokens in 798.40 ms (10260.5 tok/s), first_tok=760
[decode] 256 tokens (52 steps, avg 4.92 tok/step) in 701.20 ms -> 365.09 tok/s
"""
    m = rb.parse_cli_metrics(sample_log)
    assert m["gpu_arch"] == "bmg_g31"
    assert abs(m["gpu_vram_gib"] - 30.30) < 1e-6
    assert abs(m["vram_weights_gib"] - 18.74) < 1e-6
    assert abs(m["vram_allocated_gib"] - 19.12) < 1e-6
    assert m["kv_mode"] == "k8v4"
    assert abs(m["kv_pool_max_gib"] - 10.42) < 1e-6
    assert abs(m["scratch_mib"] - 108.4) < 1e-6
    assert m["prompt_tokens"] == 8192
    assert abs(m["prefill_tps"] - 10260.5) < 1e-6
    assert m["gen_tokens"] == 256
    assert m["decode_steps"] == 52
    assert abs(m["avg_tok_per_step"] - 4.92) < 1e-6
    assert abs(m["decode_tps"] - 365.09) < 1e-6


def test_estimate_qwen4_vram_capacity_b70() -> None:
    cap = rb.estimate_qwen4_vram_capacity(gpu_vram_gib=30.30, weights_gib=18.74)
    assert cap["max_ctx_k8v4"] == 1048576
    assert cap["max_ctx_int8"] > cap["max_ctx_bf16"]
    assert cap["max_ctx_k8v4"] >= cap["max_ctx_int8"]
    assert cap["gdn_sstate_fp32_mib_per_slot"] == 60.0
    assert cap["gdn_sstate_bf16_mib_per_slot"] == 30.0


def test_percentiles_and_delta() -> None:
    vals = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert rb.percentile(vals, 50) == 30.0
    assert rb.percentile(vals, 95) == 48.0
    assert rb.fmt_delta(100.0, 112.5) == "+12.50%"
    assert "9.00x faster" in rb.fmt_delta(135.0, 15.0, lower_is_better=True)


def test_stream_usage_and_errors() -> None:
    def request(*events):
        body = "".join(f"data: {e if isinstance(e, str) else json.dumps(e)}\n\n" for e in events)
        with patch.object(rb.http.client, "HTTPConnection") as factory:
            conn = factory.return_value
            response = conn.getresponse.return_value
            response.status = 200
            response.readline.side_effect = io.BytesIO(body.encode()).readline
            result = rb.stream_chat_request(8080, "test", 32, 1, 0.95, 20, 42)
            assert json.loads(conn.request.call_args.kwargs["body"])["stream_options"] == {"include_usage": True}
            conn.close.assert_called_once()
            return result

    text = {"choices": [{"delta": {"content": "answer"}}]}
    thought = {"choices": [{"delta": {"reasoning_content": "reasoning"}}]}
    stop = {"choices": [{"delta": {}, "finish_reason": "stop"}]}
    length = {"choices": [{"delta": {}, "finish_reason": "length"}]}
    usage = {"prompt_tokens": 34, "completion_tokens": 27, "prompt_tokens_details": {"cached_tokens": 33}}
    final = {"choices": [], "usage": usage, "timings": {"predicted_per_second": 120.5}}
    with patch.object(rb.time, "perf_counter", side_effect=[1.0, 1.1, 1.2, 1.3]):
        r = request(thought, text, stop, final, "[DONE]")
    assert r["ok"] and (r["prompt_tokens"], r["cached_tokens"], r["completion_tokens"]) == (34, 33, 27)
    assert r["decode_tps"] == 120.5 and r["ttft_ms"] == 100 and r["tbt_max_ms"] == 100
    # A single coalesced delta followed 1 ms later by [DONE] gives no decode interval.
    with patch.object(rb.time, "perf_counter", side_effect=[0, 1.1, 1.101]):
        r = request(text, length, {"usage": dict(usage, completion_tokens=12)}, "[DONE]")
    assert r["ok"] and r["ttft_ms"] == 1100 and r["decode_tps"] is None and r["tbt_max_ms"] is None
    r = request(text, stop, final, "[DONE]")
    assert r["decode_tps"] == 120.5 and r["tbt_p95_ms"] is None
    r = request(thought, text, stop, dict(final, timings={"predicted_per_second": -1}), "[DONE]")
    assert r["ok"] and r["decode_tps"] is None and r["tbt_max_ms"] is not None
    for events in (
        (text, stop, final), (text, stop, "[DONE]"), (text, {"error": {"message": "failed"}}, stop, final, "[DONE]"),
        (text, "{", stop, final, "[DONE]"), (text, stop, final, final, "[DONE]"), (stop, final, "[DONE]"),
        (text, stop, {"usage": dict(usage, completion_tokens=True)}, "[DONE]"),
        (text, stop, {"usage": dict(usage, prompt_tokens_details={"cached_tokens": 35})}, "[DONE]"),
        (text, final, "[DONE]"), (text, stop, text, final, "[DONE]"), (text, stop, length, final, "[DONE]"),
        (text, {"choices": [{"finish_reason": "error"}]}, final, "[DONE]"),
        ({"choices": [{"delta": {"content": 42}}]}, stop, final, "[DONE]"),
        (text, {"choices": [{"delta": {"reasoning_content": []}}]}, stop, final, "[DONE]"),
    ):
        failure = request(*events)
        assert not failure["ok"] and "decode_tps" not in failure, events


def test_http_scenarios_require_evidence() -> None:
    args = ("xe-serve", [], [])
    sampling = (1, 0.95, 20, 42)
    with patch.object(rb, "find_free_port", return_value=8080), patch.object(rb.subprocess, "Popen") as popen, \
            patch.object(rb, "wait_server_ready", return_value=True), patch.object(rb.time, "sleep"), \
            patch.object(rb, "stream_chat_request") as stream:
        stream.side_effect = [{"ok": True}, {"ok": False, "error": "stream failed"}]
        assert rb.run_serve_concurrent_scenario(*args, 1, 8, *sampling)["status"] == "error"
        stream.side_effect = [{"ok": True}, {"ok": True, "completion_tokens": 8, "ttft_ms": 42,
                                           "decode_tps": None, "tbt_p95_ms": None, "tbt_p99_ms": None}]
        result = rb.run_serve_concurrent_scenario(*args, 1, 8, *sampling)
        assert result["status"] == "ok" and result["total_tokens"] == 8 and result["aggregate_tps"] > 0
        assert result["per_slot_tps_median"] is None and result["tbt_p95_ms"] is None
        stream.side_effect = lambda port, prompt, *rest: {
            "ok": True, "first_delta": 1.0, "last_delta": 2.0, "request_start": 3.0}
        assert rb.run_layer_slice_tbt_scenario(*args, 2, *sampling)["status"] == "error"
        assert popen.call_args.args[0][-2:] == ["--prefill-layer-slice", "2"]
        # Set the baseline explicitly where available. v0.13 does not recognize this flag.
        rb.run_layer_slice_tbt_scenario(*args, 0, *sampling, supports_slice=True)
        assert popen.call_args.args[0][-2:] == ["--prefill-layer-slice", "0"]
        rb.run_layer_slice_tbt_scenario(*args, 0, *sampling)
        assert "--prefill-layer-slice" not in popen.call_args.args[0]
        for cold, warm, status in ((1, 10, "error"), (0, 0, "error"), (0, None, "error"), (0, 10, "ok")):
            stream.side_effect = [{"ok": True, "cached_tokens": x, "ttft_ms": 5, "prompt_tokens": 20}
                                  for x in (cold, warm)]
            assert rb.run_prefix_cache_scenario(*args, 100, *sampling)["status"] == status


def test_comparison_markdown() -> None:
    before = {
        "schema": "xe_release_bench_v1",
        "host": {"gpu_name": "Intel Arc Pro B70", "gpu_arch": "bmg_g31", "gpu_vram_gib": 30.30},
        "binary": {"version": "0.13.0", "capabilities": {"k8v4": False}},
        "model": {"model_name": "Qwen4-35B-A3B-XeBit4.9", "model_type": "qwen4_moe"},
        "config": {"sampling": "model-card", "temp": 1.0, "top_p": 0.95, "top_k": 20, "seed": 42},
        "vram_and_capacity": {
            "weights_gib": 18.74,
            "max_ctx_bf16": 524288,
            "max_ctx_int8": 991232,
            "max_ctx_k8v4": 1048576,
            "k8v4_supported": False,
            "nvme_prefix_cache_supported": False,
            "gdn_sstate_fp32_mib_per_slot": 30.0,
            "gdn_sstate_bf16_mib_per_slot": 15.0,
        },
        "scenarios": {
            "S1_serial_sampled": {"status": "ok", "decode_tps_median": 124.2, "prefill_tps_median": 10500.0},
            "S3_dflash_sampled": {"status": "ok", "decode_tps_median": 355.3, "avg_tok_per_step": 4.7},
            "S5a_serve_plain_concurrent": {"status": "ok", "aggregate_tps": 50.0, "tbt_p95_ms": None},
            "S6a_tbt_stall_default": {"status": "ok", "tbt_p99_ms": 136.2, "tbt_max_ms": 253.7},
            "S7_prefix_cache_return": {"status": "ok", "warm_ttft_ms": 420.0, "ttft_speedup_x": 3.5},
        },
    }
    after = json.loads(json.dumps(before))
    after["binary"]["version"] = "0.14.0"
    after["vram_and_capacity"]["k8v4_supported"] = True
    after["vram_and_capacity"]["nvme_prefix_cache_supported"] = True
    after["scenarios"]["S1_serial_sampled"]["decode_tps_median"] = 135.5
    after["scenarios"]["S3_dflash_sampled"]["decode_tps_median"] = 365.6
    after["scenarios"]["S5a_serve_plain_concurrent"]["tbt_p95_ms"] = 0.0
    after["scenarios"]["S4b_long_k8v4_1m"] = {"status": "ok", "prefill_tps_median": 10260.7, "decode_tps_median": 118.4}
    after["scenarios"]["S6b_tbt_stall_layer_slice2"] = {"status": "ok", "tbt_p99_ms": 15.2, "tbt_max_ms": 71.7}
    after["scenarios"]["S7_prefix_cache_return"] = {"status": "ok", "warm_ttft_ms": 113.0, "ttft_speedup_x": 11.2}

    md = rb.build_comparison_markdown(before, after)
    assert "`0.13.0` -> `0.14.0`" in md
    assert "Serial Decode (sampled)" in md
    assert "DFlash-2 Speculative (sampled)" in md
    assert "p95 SSE gap n/a -> 0.0 ms" in md
    assert "p95 SSE gap n/a" in rb.build_hardware_report_markdown(before)
    assert "1,048,576" in md
    assert "8.96x faster" not in md
    assert "`slice=off`) | 136.2 ms | 136.2 ms | **+0.0%**" in md
    assert "`slice=2`) | n/a | 15.2 ms | **n/a**" in md
    assert "XEP3 v1" in md

    with tempfile.TemporaryDirectory() as td:
        b_p = Path(td) / "b.json"
        a_p = Path(td) / "a.json"
        out_md = Path(td) / "cmp.md"
        b_p.write_text(json.dumps(before))
        a_p.write_text(json.dumps(after))
        sys.argv = ["xe_release_bench.py", "compare", str(b_p), str(a_p), "--out-md", str(out_md)]
        assert rb.main() == 0
        assert out_md.is_file() and "`0.13.0` -> `0.14.0`" in out_md.read_text()


def test_prefill_comparison_by_slice() -> None:
    off, sliced = "S6a_tbt_stall_default", "S6b_tbt_stall_layer_slice2"
    receipt = {
        "config": {"sampling": "model-card", "temp": 1, "top_p": 0.95, "top_k": 20},
        "scenarios": {
            off: {"status": "ok", "slice_layers": 0, "tbt_p99_ms": 120, "tbt_max_ms": 130},
            sliced: {"status": "ok", "slice_layers": 2, "tbt_p99_ms": 12, "tbt_max_ms": 15},
        },
    }
    same = rb.build_comparison_markdown(receipt, receipt)
    assert same.count("**+0.0%**") == 2 and "faster" not in same
    assert "worst: 130.0 ms -> 130.0 ms" in same and "worst: 15.0 ms -> 15.0 ms" in same
    report = rb.build_hardware_report_markdown(receipt)
    assert "same build" in report and "120.0 ms -> 12.0 ms" in report

    before = rb.sanitize_receipt_for_public(receipt)
    before["scenarios"][off]["tbt_p99_ms"] = 60
    before["scenarios"][sliced].update(tbt_p99_ms=24, tbt_max_ms=30)
    md = rb.build_comparison_markdown(before, receipt)
    assert "60.0 ms | 120.0 ms | **+100.0%**" in md
    assert "24.0 ms | 12.0 ms | **-50.0% (2.00x faster)**" in md
    for previous, label in (({"status": "unsupported"}, "unsupported"), ({"status": "error"}, "error"),
                            ({"status": "ok", "tbt_p99_ms": None}, "n/a"),
                            ({"status": "ok", "slice_layers": 0, "tbt_p99_ms": 120}, "slice mismatch")):
        before["scenarios"][sliced] = previous
        assert f"| {label} | 12.0 ms | **n/a**" in rb.build_comparison_markdown(before, receipt)
        assert f"| 12.0 ms | {label} | **n/a**" in rb.build_comparison_markdown(receipt, before)
        assert f"60.0 ms -> {label}" in rb.build_hardware_report_markdown(before)


def test_long_prompt_deterministic() -> None:
    p1 = rb.make_long_prompt(4096)
    p2 = rb.make_long_prompt(4096)
    assert p1 == p2
    assert len(p1.splitlines()) > 200


def test_greedy_extra_args() -> None:
    probe = {"version": "0.14.1", "capabilities": {}}
    with tempfile.TemporaryDirectory() as td, patch.object(rb, "probe_binary", return_value=probe), \
            patch.object(rb, "collect_hardware_inventory", return_value={}), \
            patch.object(rb, "run_cli_scenario", return_value={"status": "ok", "decode_tps_median": 111}) as run:
        out = Path(td) / "bench.json"
        argv = ["xe_release_bench.py", "run", "--bin", sys.executable, "--model", td, "--profile", "quick",
                "--extra-args=--greedy", "--out", str(out)]
        with patch.object(sys, "argv", argv), patch.object(sys, "stdout", io.StringIO()):
            assert rb.main() == 0
        receipt = json.loads(out.read_text())
        assert run.call_args.args[5] == ["--greedy"]
        assert receipt["config"]["sampling"] == "greedy" and receipt["config"]["temp"] == 0
        assert "tok/s" not in rb.build_hardware_report_markdown(receipt)


def test_version_tuple_ordering() -> None:
    assert rb.parse_version("xe-serve 0.9.0 (commit abcdef123456)") == "0.9.0"
    assert rb.parse_version("xe-serve 0.14.0") == "0.14.0"
    assert rb.version_tuple("0.9.0") == (0, 9, 0)
    assert rb.version_tuple("0.13.0") == (0, 13, 0)
    assert rb.version_tuple("0.14.0") == (0, 14, 0)
    assert rb.version_tuple("0.9.0") < rb.version_tuple("0.14.0")
    assert rb.version_tuple("0.13.0") < rb.version_tuple("0.14.0")
    assert rb.version_tuple("0.14.0") < rb.version_tuple("1.0.0")
    assert rb.version_tuple("unknown") == (0, 0, 0)


def test_hardware_report_and_sanitization() -> None:
    inv = rb.collect_hardware_inventory("")
    assert "kernel" in inv and "ram_total_gib" in inv and isinstance(inv["intel_gpus"], list)
    sample = {
        "schema": "xe_release_bench_v1",
        "host": {
            "os": "Ubuntu 24.04",
            "hostname": "secret-private-host",
            "gpu_name": "Intel Arc B580",
            "gpu_arch": "bmg_g21",
            "gpu_vram_gib": 11.40,
            "hardware_inventory": {
                "distro": "Ubuntu 24.04 LTS",
                "kernel": "6.14.0",
                "arch": "x86_64",
                "cpu_model": "Intel Core i5-14400",
                "cpu_threads": 16,
                "ram_total_gib": 15.6,
                "ram_available_gib": 13.2,
                "nvme_devices": 1,
                "intel_gpus": [
                    {
                        "index": 0,
                        "pci_id": "8086:e20b",
                        "pcie_current": "16.0 GT/s PCIe x8",
                        "pcie_max": "16.0 GT/s PCIe x8",
                        "rebar_bar2_gib": 16.0,
                        "display_connected": False,
                    }
                ],
                "runtime_packages": {"libze1": "1.34.0"},
            },
        },
        "binary": {"version": "0.14.1", "bin": "/home/alice/secret/xe-serve"},
        "model": {"model_name": "Qwen4-35B-A3B-XeBit4.3", "model_type": "qwen4_moe", "model_dir": "/home/alice/models/q4", "weights_gib": 16.24},
        "config": {"sampling": "model-card", "temp": 1.0, "top_p": 0.95, "top_k": 20, "seed": 42},
        "scenarios": {
            "S1_serial_sampled": {"status": "ok", "decode_tps_median": 99.4, "prefill_tps_median": 5120.0},
            "S2_mtp_sampled": {"status": "ok", "decode_tps_median": 122.1, "avg_tok_per_step": 1.91},
        },
    }
    md = rb.build_hardware_report_markdown(sample)
    assert "Intel Arc B580" in md
    assert "8086:e20b" in md
    assert "122.10 tok/s" in md
    assert "secret-private-host" not in md
    assert "/home/alice" not in md
    assert "16.0 GT/s PCIe x8" in md
    sample["scenarios"]["S3_dflash_sampled"] = {
        "status": "error", "error": "Could not read /srv/private/model", "runs": [{"note": "local log"}]}
    sample["scenarios"]["S1_serial_sampled"]["extra"] = "private field"
    sample["host"]["hardware_inventory"]["xe_serve_devices"] = ["raw output"]
    public = rb.sanitize_receipt_for_public(sample)
    assert public["scenarios"]["S3_dflash_sampled"] == {"status": "error"}
    assert "extra" not in public["scenarios"]["S1_serial_sampled"]
    assert "xe_serve_devices" not in public["host"]["hardware_inventory"]
    assert "error" in sample["scenarios"]["S3_dflash_sampled"]

    with tempfile.TemporaryDirectory() as td:
        del sample["host"]["hardware_inventory"]
        sample["host"]["kernel"] = "original-kernel"
        rec_p = Path(td) / "rec.json"
        out_md = Path(td) / "hardware_report.md"
        rec_p.write_text(json.dumps(sample))
        sys.argv = ["xe_release_bench.py", "report", "--from-receipt", str(rec_p), "--out", str(out_md)]
        with patch.object(rb, "collect_hardware_inventory", side_effect=AssertionError("foreign hardware")):
            assert rb.main() == 0
        txt = out_md.read_text()
        assert "Native Hardware & Cross-Card Benchmark Report" in txt
        assert "original-kernel" in txt and "Ubuntu 24.04" in txt
        assert "/home/alice" not in txt and "/srv/private" not in txt

    sample["config"]["vram_cap"] = 11.2
    sample["host"]["gpu_name"] = "Intel Arc Pro B70"
    assert "VRAM-cap sim on B70" in rb.build_hardware_report_markdown(sample).splitlines()[0]
    assert "VRAM-cap sim on B70" in rb.build_comparison_markdown(sample, sample)
    for k in (0, 2, 20):
        sample["config"].update(top_k=k, top_p=1)
        assert "122.10 tok/s" in rb.build_hardware_report_markdown(sample)
    for change in ({"sampling": "greedy"}, {"temp": 0}, {"temp": None}, {"top_k": 1}, {"top_p": 0},
                   {"top_k": False}, {"top_k": -1}, {"top_p": True}, {"top_p": None}, {"top_p": 1.1}):
        invalid = dict(sample, config=dict(sample["config"], **change))
        public = rb.sanitize_receipt_for_public(invalid)
        assert public["scenarios"]["S2_mtp_sampled"] == {"status": "ok"}
        for report in (rb.build_hardware_report_markdown(invalid), rb.build_comparison_markdown(invalid, sample),
                       rb.build_comparison_markdown(sample, invalid)):
            assert "Real Sampling" not in report and "tok/s" not in report and "122.1" not in report


if __name__ == "__main__":
    test_parse_cli_metrics()
    test_estimate_qwen4_vram_capacity_b70()
    test_percentiles_and_delta()
    test_stream_usage_and_errors()
    test_http_scenarios_require_evidence()
    test_comparison_markdown()
    test_prefill_comparison_by_slice()
    test_long_prompt_deterministic()
    test_greedy_extra_args()
    test_version_tuple_ordering()
    test_hardware_report_and_sanitization()
    print("test_xe_release_bench: ALL PASSED")
