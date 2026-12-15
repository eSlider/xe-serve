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
        with patch.object(sys, "argv", argv), patch.object(sys, "stdout", io.StringIO()), patch.dict(rb.os.environ):
            for var in ("XE_VRAM_CAP_GIB", "XE_MTP_WEIGHTS"):   # refused by cmd_run; restored by patch.dict
                rb.os.environ.pop(var, None)
            assert rb.main() == 0
        receipt = json.loads(out.read_text())
        assert run.call_args.args[5] == ["--greedy"] and "--greedy" not in run.call_args.args[1]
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


def test_public_report_keeps_tp_acceptance_and_sweep() -> None:
    sweep = _sweep(1000.0, 61.5)
    sweep["modes"]["mtp_k3"]["points"].append(
        {"target_tokens": 262144, "status": "error", "error": "server log: /srv/private/model failed"})
    sweep["modes"]["/srv/private/mode"] = {"status": "ok", "points": []}
    sample = {
        "schema": "xe_release_bench_v1",
        "host": {"gpu_name": "Intel Arc Pro B70", "gpu_arch": "bmg_g31", "gpu_vram_gib": 30.3},
        "binary": {"version": "0.15.0"},
        "model": {"model_name": "o11y-1-flash-XeBit4", "model_type": "qwen3_5", "model_dir": "/srv/private/model"},
        "config": {**_SAMPLED, "tp": 2, "devices": "2,3", "mtp_k": 3},
        "scenarios": {"S2_mtp_sampled": {"status": "ok", "decode_tps_median": 80.0, "avg_tok_per_step": 2.6,
                                         "accept_rate_pct_median": 52.5},
                      "S8_ctx_sweep": sweep},
    }
    md = rb.build_hardware_report_markdown(sample)
    assert "TP=2 over GPUs 2,3" in md and "accept 52.5 %" in md
    assert "Context-Depth Sweep" in md and "| `mtp_k3` | 65,536 | 65466 | 1000.0 | 50.00 | 61.5 |" in md
    assert "| `mtp_k3` | 262,144 | n/a | error |" in md
    assert "/srv/private" not in md
    public = rb.sanitize_receipt_for_public({**sample, "config": {**sample["config"], "mtp_weights": True}})
    assert public["config"]["mtp_weights"] is True
    mode = public["scenarios"]["S8_ctx_sweep"]["modes"]["mtp_k3"]
    sweep["modes"]["mtp_k3"]["max_seq"] = 67584
    assert rb.sanitize_receipt_for_public(sample)["scenarios"]["S8_ctx_sweep"]["modes"]["mtp_k3"]["max_seq"] == 67584
    assert mode["points"][0] == {"status": "ok", "target_tokens": 4096, "prompt_tokens": 4026, "prefill_tps": 1000.0,
                                 "decode_tps": 50.0, "accept_rate_pct": 61.5}
    assert mode["points"][-1] == {"status": "error", "target_tokens": 262144}
    full = {"target_tokens": 4096, "status": "ok", "prompt_tokens": 4052, "cached_tokens": 0, "gen_tokens": 256,
            "prefill_tps": 5322.2, "decode_tps": 80.5, "spec_drafted": 273, "spec_accepted": 161,
            "accept_rate_pct": 59.0, "wall_s": 9.1, "budget_tokens": 4096, "error": "local only"}
    one = {**sample, "scenarios": {"S8_ctx_sweep": {"status": "ok", "modes": {"mtp_k3": {"status": "ok", "points": [full]}}}}}
    exported = rb.sanitize_receipt_for_public(one)["scenarios"]["S8_ctx_sweep"]["modes"]["mtp_k3"]["points"][0]
    assert exported == {k: v for k, v in full.items() if k not in ("wall_s", "budget_tokens", "error")}
    sample["config"]["devices"] = "/srv/private"
    assert "/srv/private" not in rb.build_hardware_report_markdown(sample)
    for leak in ("gpu-node-04.example.invalid", "203.0.113.7", "2,3 secret"):
        sample["config"]["devices"] = leak
        md_leak = rb.build_hardware_report_markdown(sample)
        assert leak not in md_leak and "TP=2 over GPUs ?" in md_leak
    for odd in ("2,02", "2,2", "2"):
        sample["config"]["devices"] = odd
        assert "devices" not in rb.sanitize_receipt_for_public(sample)["config"]
        assert "TP=2 over GPUs ?" in rb.build_hardware_report_markdown(sample)
    sample["config"].update(devices="2,3", tp=True)
    assert "tp" not in rb.sanitize_receipt_for_public(sample)["config"]
    sample["config"]["tp"] = 2
    sample["config"]["mtp_k"] = True
    assert "mtp_k" not in rb.sanitize_receipt_for_public(sample)["config"]
    sample["config"]["mtp_k"] = 3
    sample["scenarios"]["S8_ctx_sweep"] = {"status": "error", "modes": ["not", "a", "dict"]}
    assert "No measured points" in rb.build_hardware_report_markdown(sample)
    sample["scenarios"]["S8_ctx_sweep"] = {"status": "partial", "modes": {
        "plain": {"status": "ok", "points": [{"target_tokens": 4096, "status": "ok", "prompt_tokens": 4026,
                                              "prefill_tps": 900.0, "decode_tps": 50.0}]},
        "mtp_k3": {"status": "error", "points": [], "error": "server failed to start: /srv/private/log"}}}
    md_partial = rb.build_hardware_report_markdown(sample)
    assert "| `mtp_k3` | — | n/a | error | error | error |" in md_partial and "/srv/private" not in md_partial
    assert rb._fmt_point({"status": "ok"}, "accept_rate_pct", 1) == "n/a"
    greedy = dict(sample, config={**sample["config"], "sampling": "greedy"})
    assert rb.sanitize_receipt_for_public(greedy)["scenarios"]["S8_ctx_sweep"] == {"status": "partial"}
    assert "Context-Depth Sweep" not in rb.build_hardware_report_markdown(greedy)
    assert rb.topology_label({"tp": "2"}) == "single GPU"


def test_parse_spec_accept_rate_formats() -> None:
    # Qwen3Hybrid MTP decode line (src/main.cpp run_qwen3_hybrid_session printf format).
    qwen3 = (
        "[prefill] 301 tokens in 100.00 ms (3010.0 tok/s), first_tok=1\n"
        "\n[decode] 255 tokens (90 steps) in 3500.00 ms -> 72.86 tok/s [mtp-K3: drafted=270 accepted=165 "
        "accept_rate=61.1% avg_tok_per_step=2.83 | draft=1.00ms verify=2.00ms commit=0.10ms | by_d: d0=85% d1=68%]\n"
    )
    m = rb.parse_cli_metrics(qwen3)
    assert m["decode_steps"] == 90 and abs(m["decode_tps"] - 72.86) < 1e-6
    assert m["spec_drafted"] == 270 and m["spec_accepted"] == 165
    assert abs(m["accept_rate_pct"] - 61.1) < 1e-6
    # Qwen4 grouped MTP decode line.
    qwen4 = ("\n[decode] 256 tokens (52 steps) in 701.20 ms -> 365.09 tok/s [mtp-g4-K3: drafted=156 accepted=104 "
             "accept_rate=66.7% tau=4.92 tok/step | draft=0.50ms verify=1.20ms ingest=0.10ms per step]\n")
    assert abs(rb.parse_cli_metrics(qwen4)["accept_rate_pct"] - 66.7) < 1e-6
    # Plain decode carries no speculative stats.
    plain = rb.parse_cli_metrics("\n[decode] 255 tokens (255 steps) in 7000.00 ms -> 36.43 tok/s\n")
    assert "accept_rate_pct" not in plain and abs(plain["decode_tps"] - 36.43) < 1e-6


def test_detect_qwen3_hybrid_native_mtp() -> None:
    with tempfile.TemporaryDirectory() as td:
        cfg = {
            "model_type": "qwen3_5",
            "text_config": {"model_type": "qwen3_5_text", "max_position_embeddings": 262144, "mtp_num_hidden_layers": 1,
                            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"]},
        }
        (Path(td) / "config.json").write_text(json.dumps(cfg))
        info = rb.detect_model_family(td)
        assert info["is_qwen3_hybrid"] and info["native_mtp_layers"] == 1
        assert info["max_position_embeddings"] == 262144 and info["num_full_attn_layers"] == 1
        cfg["text_config"].pop("mtp_num_hidden_layers")
        (Path(td) / "config.json").write_text(json.dumps(cfg))
        assert rb.detect_model_family(td)["native_mtp_layers"] == 0
    assert rb.detect_model_family("/nonexistent/model")["native_mtp_layers"] == 0


def _run_ns(**kw):
    import argparse
    base = dict(model="/m", device=0, kernels="", no_vision=True, vram_cap=0.0, moe_cache_slots="", extra_args="")
    base.update(kw)
    return argparse.Namespace(**base)


def test_build_base_args_tp() -> None:
    # Without --tp the argv is exactly the pre-TP one (existing receipts stay comparable).
    assert rb.build_base_args(_run_ns()) == ["--model", "/m", "--device", "0", "--no-vision"]
    assert rb.build_base_args(_run_ns(tp=1, devices="")) == ["--model", "/m", "--device", "0", "--no-vision"]
    assert rb.build_base_args(_run_ns(tp=2, devices="2,3", extra_args="--kv-quant bf16")) == [
        "--model", "/m", "--tp", "2", "--devices", "2,3", "--no-vision", "--kv-quant", "bf16"]
    assert rb.build_base_args(_run_ns(tp=2, devices="", device=2))[2:6] == ["--tp", "2", "--devices", "2,3"]


def test_sweep_helpers() -> None:
    assert rb.parse_depths("16k, 4096,262144,4096") == [4096, 16384, 262144]
    assert rb.parse_depths("") == []
    try:
        rb.parse_depths("0")
        raise AssertionError("depth 0 must be rejected")
    except ValueError:
        pass
    assert rb.sweep_server_max_seq([4096, 262144], 256, 262144) == 262144       # capped at the model window
    assert rb.sweep_server_max_seq([4096, 16384], 256, 262144) == 18432          # 16384 + 256 + 1024 -> next 1024
    assert rb.sweep_server_max_seq([4096], 256, 0) == 6144                       # unknown window: no cap
    assert rb.sweep_budget(262144, 262144, 256) == 262144 - 256 - 64
    assert rb.sweep_budget(4096, 262144, 256) == 4096
    # make_long_prompt() keeps its output while delegating to make_long_prompt_lines().
    assert rb.make_long_prompt(4096) == rb.make_long_prompt_lines(4096 // 18)


def test_fit_long_prompt_to_budget() -> None:
    def count(prompt: str) -> int:  # chat-template overhead + 37 tokens per log line
        return 300 + 37 * prompt.count("\n")
    for budget in (5000, 100000, 260800):
        prompt, n = rb.fit_long_prompt(count, budget)
        assert prompt is not None and n == count(prompt)
        assert budget - 2 * 37 <= n <= budget, (budget, n)
    prompt, n = rb.fit_long_prompt(count, 1024)        # a 1K point fits even with a 300-token template overhead
    assert prompt is not None and 1024 - 2 * 37 <= n <= 1024
    prompt, n = rb.fit_long_prompt(count, 300)
    assert prompt is None and n > 300


def test_parse_chat_timings() -> None:
    obj = {
        "usage": {"prompt_tokens": 65510, "completion_tokens": 256},
        "timings": {"prompt_n": 65510, "cache_n": 0, "prompt_per_second": 1834.27, "predicted_n": 256,
                    "predicted_per_second": 61.237, "spec_drafted": 300, "spec_accepted": 180, "spec_accept_rate": 60.0},
    }
    t = rb.parse_chat_timings(obj)
    assert t["prompt_tokens"] == 65510 and t["cached_tokens"] == 0 and t["gen_tokens"] == 256
    assert t["prefill_tps"] == 1834.3 and t["decode_tps"] == 61.24 and t["accept_rate_pct"] == 60.0
    plain = rb.parse_chat_timings({"usage": {"prompt_tokens": 10, "completion_tokens": 5},
                                   "timings": {"prompt_per_second": 100.0, "predicted_per_second": 30.0}})
    assert "accept_rate_pct" not in plain
    assert plain["cached_tokens"] is None                                  # no cache_n: unknown, not 0
    bad = rb.parse_chat_timings({"usage": {"prompt_tokens": "10", "completion_tokens": True},
                                 "timings": {"cache_n": 0.5, "prompt_per_second": float("nan"), "spec_drafted": 4}})
    assert bad["prompt_tokens"] is None and bad["gen_tokens"] is None and bad["cached_tokens"] is None
    assert bad["prefill_tps"] is None and bad["spec_accepted"] is None and bad["accept_rate_pct"] is None
    assert rb.parse_chat_timings({"usage": [], "timings": "x"})["prompt_tokens"] is None
    real = rb.parse_chat_timings({
        "usage": {"prompt_tokens": 4052, "completion_tokens": 256, "prompt_tokens_details": {"cached_tokens": 0}},
        "timings": {"prompt_n": 4052, "cache_n": 0, "prompt_per_second": 5322.21, "predicted_n": 256,
                    "predicted_per_second": 80.5, "spec_drafted": 273, "spec_accepted": 161, "spec_accept_rate": 58.97}})
    assert real["accept_rate_pct"] == 59.0 and rb.sweep_point_problem(real, 4052, expect_mtp=True) == ""
    usage_only = rb.parse_chat_timings({"usage": {"prompt_tokens": 9, "completion_tokens": 4,
                                                  "prompt_tokens_details": {"cached_tokens": 0}},
                                        "timings": {"prompt_per_second": 1.0, "predicted_per_second": 1.0}})
    assert usage_only["cached_tokens"] == 0
    conflict = rb.parse_chat_timings({"usage": {"prompt_tokens": 4052, "completion_tokens": 256,
                                                "prompt_tokens_details": {"cached_tokens": 45}},
                                      "timings": {"cache_n": 0, "prompt_per_second": 9.0, "predicted_per_second": 9.0}})
    assert "disagree" in rb.sweep_point_problem(conflict, 4052, expect_mtp=False)


def _sweep(prefill: float, accept: float) -> dict:
    def pts(acc):
        return [{"target_tokens": d, "status": "ok", "prompt_tokens": d - 70, "prefill_tps": prefill,
                 "decode_tps": 50.0, **({"accept_rate_pct": acc} if acc is not None else {})} for d in (4096, 65536)]
    return {"status": "ok", "depths": [4096, 65536], "gen_tokens": 256,
            "modes": {"plain": {"status": "ok", "points": pts(None)}, "mtp_k3": {"status": "ok", "points": pts(accept)}}}


_SAMPLED = {"sampling": "model-card", "temp": 1.0, "top_p": 0.95, "top_k": 20, "seed": 42}


def test_sweep_markdown() -> None:
    before = {"binary": {"version": "0.14.1-base"}, "config": _SAMPLED,
              "scenarios": {"S8_ctx_sweep": _sweep(1000.0, 1.2)}}
    after = {"binary": {"version": "0.14.1-fix"}, "config": _SAMPLED,
             "scenarios": {"S8_ctx_sweep": _sweep(1001.0, 61.5)}}
    md = rb.build_comparison_markdown(before, after)
    assert "Context-Depth Sweep" in md
    assert "| `mtp_k3` | 65,536 |" in md and "1.2 -> 61.5" in md
    assert md.index("| `plain` | 4,096 |") < md.index("| `mtp_k3` | 4,096 |")
    rep = "\n".join(rb.sweep_report_lines(_sweep(1000.0, 61.5)))
    assert "| `mtp_k3` | 4,096 | 4026 | 1000.0 | 50.00 | 61.5 |" in rep


# Stub xe-serve for the end-to-end tests: CLI runs print the real log formats; "serve" answers /health,
# /tokenize and /v1/chat/completions (JSON and SSE). Every invocation appends its argv to $STUB_ARGV_LOG.
# STUB_NO_DRAFT=1 simulates an MTP run whose head never drafts.
_STUB_BODY = r'''
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
argv = sys.argv[1:]
with open(os.environ["STUB_ARGV_LOG"], "a") as f:
    f.write(" ".join(argv) + "\n")
if "--version" in argv:
    print("xe-serve 0.14.1 (stub)"); sys.exit(0)
if "--help" in argv or "--list-devices" in argv:
    print("usage: xe-serve --tp N --devices CSV"
          + (" --kv-quant k8v4 --prefill-layer-slice N" if os.environ.get("STUB_HELP_FULL") else "")); sys.exit(0)
if os.environ.get("STUB_NO_MTP_HEAD") and "--mtp-k" in argv and argv[argv.index("--mtp-k") + 1] != "0":
    print("Error: Fail-closed: --mtp-k > 0 requires native MTP weights in --model or --mtp-weights <file_or_dir>",
          file=sys.stderr); sys.exit(1)
if "--mtp-weights" in argv and "--no-mtp" in argv:
    print("Error: --mtp-weights and --no-mtp cannot be combined", file=sys.stderr); sys.exit(2)
mtp = "--mtp-k" in argv and argv[argv.index("--mtp-k") + 1] != "0" and not os.environ.get("STUB_NO_DRAFT")
if argv and argv[0] == "serve":
    port = int(argv[argv.index("--port") + 1])
    def count(msgs):
        return 300 + 37 * msgs[0]["content"].count("\n")
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def _send(self, obj):
            body = json.dumps(obj).encode(); self.send_response(200)
            self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body)))
            self.end_headers(); self.wfile.write(body)
        def do_GET(self):
            self._send({"status": "ok"})
        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            n = count(req["messages"])
            if self.path == "/tokenize":
                return self._send({"count": n, "max_model_len": 0, "tokens": []})
            g = int(req.get("max_tokens", 16))
            if req.get("stream"):
                cached = 0
                self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
                def ev(obj):
                    self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
                for i in range(3):
                    ev({"choices": [{"delta": {"content": "x"}, "finish_reason": "stop" if i == 2 else None}]})
                ev({"choices": [], "usage": {"prompt_tokens": n, "completion_tokens": 3,
                                             "prompt_tokens_details": {"cached_tokens": cached}}})
                self.wfile.write(b"data: [DONE]\n\n")
                return
            tm = {"prompt_n": n, "cache_n": 0, "prompt_ms": n / 2.0, "prompt_per_second": 2000.0,
                  "predicted_n": g, "predicted_ms": g * 20.0, "predicted_per_second": 50.0}
            if mtp:
                tm.update(spec_drafted=3 * g, spec_accepted=2 * g, spec_accept_rate=66.7)
            self._send({"choices": [{"message": {"content": "ok"}}],
                        "usage": {"prompt_tokens": n, "completion_tokens": g}, "timings": tm})
    print("[L0] Device 2: Intel(R) Graphics [0xe223] (pci=0xe223, ip=20.2.0, arch=bmg_g31, VRAM=30.30 GiB)", flush=True)
    HTTPServer(("127.0.0.1", port), H).serve_forever()
print("[L0] Device 2: Intel(R) Graphics [0xe223] (pci=0xe223, ip=20.2.0, arch=bmg_g31, VRAM=30.30 GiB)")
print("[prefill] 301 tokens in 100.00 ms (3010.0 tok/s), first_tok=1")
if mtp:
    print("\n[decode] 255 tokens (90 steps) in 3500.00 ms -> 72.86 tok/s [mtp-K3: drafted=270 accepted=165 "
          "accept_rate=61.1% avg_tok_per_step=2.83 | draft=1.00ms verify=2.00ms commit=0.10ms | by_d: d0=85%]")
else:
    print("\n[decode] 255 tokens (255 steps) in 7000.00 ms -> 36.43 tok/s")
'''


def _run_main(argv, env=None) -> int:
    """rb.main() with sys.argv and environment variables restored afterwards. Variables that cmd_run refuses are
    cleared unless the test sets them, so a developer's own environment cannot change the outcome."""
    import os
    guarded = ("XE_VRAM_CAP_GIB", "XE_MTP_WEIGHTS")
    saved_argv, saved_env = sys.argv, {k: os.environ.get(k) for k in (*guarded, *(env or {}))}
    try:
        for k in guarded:
            os.environ.pop(k, None)
        os.environ.update(env or {})
        sys.argv = ["xe_release_bench.py", *argv]
        return rb.main()
    finally:
        sys.argv = saved_argv
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _stub_env(td: str, mtp_layers: int = 1, model_type: str = "qwen3_5"):
    stub = Path(td) / "xe-serve"
    stub.write_text(f"#!{sys.executable}\n" + _STUB_BODY)
    stub.chmod(0o755)
    model = Path(td) / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({
        "model_type": model_type,
        "text_config": {"max_position_embeddings": 262144, "mtp_num_hidden_layers": mtp_layers,
                        "layer_types": ["linear_attention"] * 3 + ["full_attention"]}}))
    return stub, model, Path(td) / "argv.log"


def test_parse_spec_anchored_to_decode_line() -> None:
    log = ("[prefill] 10 tokens in 1.00 ms (10000.0 tok/s), first_tok=1\n"
           "\n[decode] 255 tokens (255 steps) in 7000.00 ms -> 36.43 tok/s\n"
           "model text that happens to say drafted=9 accepted=9 accept_rate=99.0%\n")
    m = rb.parse_cli_metrics(log)
    assert abs(m["decode_tps"] - 36.43) < 1e-6 and "accept_rate_pct" not in m


def test_sweep_point_problem() -> None:
    good = {"prompt_tokens": 4000, "cached_tokens": 0, "gen_tokens": 256, "prefill_tps": 1000.0, "decode_tps": 50.0}
    assert rb.sweep_point_problem(good, 4000, expect_mtp=False) == ""
    assert "drafted" in rb.sweep_point_problem(good, 4000, expect_mtp=True)
    mtp = {**good, "spec_drafted": 30, "spec_accepted": 18, "accept_rate_pct": 60.0}
    assert rb.sweep_point_problem(mtp, 4000, expect_mtp=True) == ""
    assert "plain mode" in rb.sweep_point_problem(mtp, 4000, expect_mtp=False)
    assert "inconsistent" in rb.sweep_point_problem({**mtp, "spec_accepted": 31}, 4000, expect_mtp=True)
    assert "inconsistent" in rb.sweep_point_problem({**mtp, "spec_accepted": None}, 4000, expect_mtp=True)
    assert "does not match" in rb.sweep_point_problem({**mtp, "accept_rate_pct": 0.0}, 4000, expect_mtp=True)
    assert "does not match" in rb.sweep_point_problem({**mtp, "accept_rate_pct": None}, 4000, expect_mtp=True)
    assert rb.sweep_point_problem({**mtp, "spec_drafted": True}, 4000, expect_mtp=True) == "MTP mode without drafted tokens"
    assert "does not match" in rb.sweep_point_problem({**mtp, "accept_rate_pct": float("nan")}, 4000, expect_mtp=True)
    zero = {**good, "spec_drafted": 20, "spec_accepted": 0}
    assert rb.sweep_point_problem({**zero, "accept_rate_pct": 0.0}, 4000, expect_mtp=True) == ""
    assert "does not match" in rb.sweep_point_problem({**zero, "accept_rate_pct": -0.1}, 4000, expect_mtp=True)
    assert "cache count" in rb.sweep_point_problem({**good, "cached_tokens": None}, 4000, expect_mtp=False)
    assert "prefix cache" in rb.sweep_point_problem({**good, "cached_tokens": 64}, 4000, expect_mtp=False)
    assert "/tokenize" in rb.sweep_point_problem(good, 4001, expect_mtp=False)
    assert "decode step" in rb.sweep_point_problem({**good, "gen_tokens": 1, "decode_tps": 0.0}, 4000, expect_mtp=False)
    assert "prefill" in rb.sweep_point_problem({**good, "prefill_tps": 0.0}, 4000, expect_mtp=False)


def test_detect_mtp_weights_and_root_max_pos() -> None:
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "config.json").write_text(json.dumps({
            "model_type": "qwen3_5", "max_position_embeddings": 131072,
            "text_config": {"mtp_num_hidden_layers": 1}}))
        info = rb.detect_model_family(td)
        assert info["max_position_embeddings"] == 131072 and info["mtp_weights_present"] is None
        idx = Path(td) / "model.safetensors.index.json"
        idx.write_text(json.dumps({"weight_map": {"model.layers.0.mlp.gate_proj.weight": "a.safetensors"}}))
        assert rb.detect_model_family(td)["mtp_weights_present"] is False
        idx.write_text(json.dumps({"weight_map": {"mtp.fc.weight": "a.safetensors"}}))
        assert rb.detect_model_family(td)["mtp_weights_present"] is True
        idx.write_text("{not json")
        broken = rb.detect_model_family(td)
        assert broken["mtp_weights_present"] is False and broken["shard_index_error"] is True
        assert broken["max_position_embeddings"] == 131072


def test_topology_and_old_receipt_compare() -> None:
    old = {"binary": {"version": "0.14.0"}, "config": _SAMPLED,
           "scenarios": {"S2_mtp_sampled": {"status": "ok", "decode_tps_median": 100.0, "avg_tok_per_step": 2.5},
                         "S8_ctx_sweep": _sweep(1000.0, 1.2)}}
    new = {"binary": {"version": "0.14.1"},
           "config": {**_SAMPLED, "tp": 2, "devices": "2,3"},
           "scenarios": {"S2_mtp_sampled": {"status": "ok", "decode_tps_median": 120.0, "avg_tok_per_step": 2.8,
                                            "accept_rate_pct_median": 61.0},
                         "S8_ctx_sweep": _sweep(1001.0, 61.5)}}
    md = rb.build_comparison_markdown(old, new)
    assert "single GPU -> TP=2 over GPUs 2,3" in md and "accept: n/a -> 61.0 %" in md
    assert "Context-Depth Sweep" in md
    md_greedy = rb.build_comparison_markdown(old, {**new, "config": {**new["config"], "sampling": "greedy"}})
    assert "Throughput comparison omitted" in md_greedy and "Context-Depth Sweep" not in md_greedy
    assert rb.topology_label({"tp": 2, "devices": "2"}) == \
        "TP=2 over GPUs ? (throughput is the whole group, VRAM is per GPU)"
    assert rb.topology_label({"tp": True, "devices": "host.lan"}) == "single GPU"
    # One side never started its MTP server: its cells say so instead of "n/a" or invented numbers.
    failed = {**new, "scenarios": {"S8_ctx_sweep": {"status": "partial", "gen_tokens": 256, "modes": {
        "plain": _sweep(1001.0, None)["modes"]["plain"], "mtp_k3": {"status": "error", "points": []}}}}}
    md_failed = rb.build_comparison_markdown(old, failed)
    empty = {"status": "error", "modes": {}}
    assert rb.sweep_comparison_lines(empty, empty, "a", "b")[-1] == \
        "No measured points (sweep status: `error` -> `error`)."
    assert "| `mtp_k3` | 4,096 | 4026 / n/a | 1000.0 -> error | 50.00 -> error | 1.2 -> error |" in md_failed


def test_cmd_run_rejects_bad_topology() -> None:
    with tempfile.TemporaryDirectory() as td:
        stub, model, argv_log = _stub_env(td)
        base = ["run", "--bin", str(stub), "--model", str(model), "--profile", "quick", "--out", str(Path(td) / "r.json")]
        env = {"STUB_ARGV_LOG": str(argv_log)}
        assert _run_main(base + ["--devices", "2"], env) == 2                      # --devices needs --tp > 1
        assert _run_main(base + ["--tp", "0"], env) == 2
        assert _run_main(base + ["--tp", "2", "--devices", "2"], env) == 2         # count mismatch
        assert _run_main(base + ["--tp", "2", "--devices", "2,3", "--extra-args", "--devices 0,1"], env) == 2
        assert _run_main(base + ["--tp", "2", "--devices", "2,3", "--extra-args=--kv-quant bf16 --tp=4"], env) == 2
        assert _run_main(base + ["--tp", "2", "--devices", "2,,3"], env) == 2      # empty entry
        assert _run_main(base + ["--tp", "2", "--devices", "2,2"], env) == 2       # duplicate GPU
        assert _run_main(base + ["--tp", "2", "--devices", "2,x"], env) == 2       # not an index
        assert _run_main(base + ["--tp", "2", "--devices", "2,02"], env) == 2      # same GPU twice
        assert _run_main(base + ["--device", "-1"], env) == 2
        assert _run_main(base + ["--mtp-k", "-1"], env) == 2
        assert _run_main(base + ["--extra-args=--vram-cap 11.2"], env) == 2       # would hide a VRAM-cap sim
        assert _run_main(base + ["--extra-args=--mtp-weights=w.safetensors"], env) == 2
        assert _run_main(base + ["--ctx-sweep", ",,"], env) == 2
        assert _run_main(base + ["--tp", "2", "--devices", ""], env) == 2         # never falls back to GPUs 0,1
        assert _run_main(base + ["--tp", "2", "--devices", "  "], env) == 2
        assert _run_main(base + ["--ctx-sweep", ""], env) == 2
        assert _run_main(base + ["--mtp-weights", "w.safetensors", "--mtp-k", "0"], env) == 2
        assert _run_main(base + ["--mtp-weights", "w.safetensors", "--extra-args=--no-mtp"], env) == 2
        assert _run_main(base + ["--extra-args=--pp 2"], env) == 2                # xe-serve would pick GPUs 0,1
        assert _run_main(base + ["--extra-args=--pp-split 30,34"], env) == 2
        assert _run_main(base + ["--extra-args=--model /other/ckpt"], env) == 2
        assert _run_main(base, {**env, "XE_VRAM_CAP_GIB": "11.2"}) == 2
        assert _run_main(base, {**env, "XE_MTP_WEIGHTS": "w.safetensors"}) == 2
        assert not argv_log.exists() or not [c for c in argv_log.read_text().splitlines() if "--model" in c]
        assert _run_main(base + ["--ctx-sweep", "4096", "--ctx-sweep-tokens", "1"], env) == 2
        assert not (Path(td) / "r.json").exists()


def test_cmd_run_tp_mtp_sweep_end_to_end() -> None:
    with tempfile.TemporaryDirectory() as td:
        stub, model, argv_log = _stub_env(td)
        out = Path(td) / "rec.json"
        rc = _run_main(["run", "--bin", str(stub), "--model", str(model), "--profile", "quick",
                        "--tp", "2", "--devices", "2, 03", "--mtp-k", "3", "--ctx-sweep", "4096,20000,300000",
                        "--ctx-sweep-tokens", "64", "--out", str(out)], {"STUB_ARGV_LOG": str(argv_log)})
        assert rc == 0
        rec = json.loads(out.read_text())
        sc = rec["scenarios"]
        assert rec["config"]["tp"] == 2 and rec["config"]["devices"] == "2,3"
        assert rec["config"]["ctx_sweep"] == [4096, 20000, 300000]
        assert sc["S1_serial_sampled"]["status"] == "ok" and "accept_rate_pct_median" not in sc["S1_serial_sampled"]
        assert sc["S2_mtp_sampled"]["status"] == "ok" and sc["S2_mtp_sampled"]["accept_rate_pct_median"] == 61.1
        sweep = sc["S8_ctx_sweep"]
        assert sweep["status"] == "ok" and set(sweep["modes"]) == {"plain", "mtp_k3"}
        for mode, res in sweep["modes"].items():
            # Sized from the deepest point that runs (20000 + 64 + 1024 -> 21504), not from the skipped 300000.
            assert res["status"] == "ok" and res["max_seq"] == 21504
            pts = {p["target_tokens"]: p for p in res["points"]}
            assert set(pts) == {4096, 20000, 300000}
            assert pts[300000]["status"] == "skipped" and "max_position_embeddings" in pts[300000]["note"]
            for depth in (4096, 20000):
                p = pts[depth]
                assert p["status"] == "ok" and p["cached_tokens"] == 0
                assert depth - 2 * 37 <= p["prompt_tokens"] <= p["budget_tokens"] == depth
                assert ("accept_rate_pct" in p) == (mode == "mtp_k3")
        calls = argv_log.read_text().splitlines()
        runs = [c for c in calls if "--model" in c]
        assert runs and all("--tp 2 --devices 2,3" in c and "--device " not in c for c in runs)
        serves = [c for c in runs if c.startswith("serve ")]
        assert len(serves) == 2 and all("--no-prefix-cache" in c and "--max-concurrent 1" in c for c in serves)
        assert "TP=2 over GPUs 2,3" in rb.build_hardware_report_markdown(rec)


def test_cmd_run_standard_profile_without_mtp_drafts() -> None:
    with tempfile.TemporaryDirectory() as td:
        stub, model, argv_log = _stub_env(td)
        out = Path(td) / "rec.json"
        rc = _run_main(["run", "--bin", str(stub), "--model", str(model), "--profile", "standard",
                        "--tp", "2", "--devices", "2,3", "--mtp-k", "3", "--ctx-sweep", "4096",
                        "--ctx-sweep-tokens", "64", "--out", str(out)],
                       {"STUB_ARGV_LOG": str(argv_log), "STUB_NO_DRAFT": "1"})
        assert rc == 0
        sc = json.loads(out.read_text())["scenarios"]
        assert sc["S2_mtp_sampled"]["status"] == "error" and "no drafted tokens" in sc["S2_mtp_sampled"]["error"]
        assert "decode_tps_median" not in sc["S2_mtp_sampled"]
        assert sc["S5a_serve_plain_concurrent"]["status"] == "unsupported"
        assert sc["S7_prefix_cache_return"]["status"] == "unsupported"     # strict live-slot reuse only
        modes = sc["S8_ctx_sweep"]["modes"]
        assert modes["plain"]["status"] == "ok"
        assert modes["mtp_k3"]["status"] == "error" and "without drafted" in modes["mtp_k3"]["points"][0]["error"]
        serves = [c for c in argv_log.read_text().splitlines() if c.startswith("serve ")]
        assert serves and all("--max-concurrent 1" in c for c in serves)    # no --max-concurrent 2 on qwen3_5


def test_cmd_run_external_mtp_weights() -> None:
    with tempfile.TemporaryDirectory() as td:
        stub, model, argv_log = _stub_env(td, mtp_layers=0)
        env = {"STUB_ARGV_LOG": str(argv_log)}
        base = ["run", "--bin", str(stub), "--model", str(model), "--profile", "quick", "--mtp-k", "2",
                "--ctx-sweep", "4096", "--ctx-sweep-tokens", "64"]
        assert _run_main(base + ["--out", str(Path(td) / "plain.json")], env) == 0
        sc = json.loads((Path(td) / "plain.json").read_text())["scenarios"]
        assert "S2_mtp_sampled" not in sc and set(sc["S8_ctx_sweep"]["modes"]) == {"plain"}
        argv_log.write_text("")
        assert _run_main(base + ["--mtp-weights", "w.safetensors", "--out", str(Path(td) / "ext.json")], env) == 0
        rec = json.loads((Path(td) / "ext.json").read_text())
        assert rec["scenarios"]["S2_mtp_sampled"]["status"] == "ok" and rec["config"]["mtp_weights"] is True
        assert rec["scenarios"]["S8_ctx_sweep"]["modes"]["mtp_k2"]["status"] == "ok"
        runs = [c for c in argv_log.read_text().splitlines() if "--model" in c]
        with_w = [c for c in runs if "--mtp-weights w.safetensors" in c]
        assert len(with_w) == 2 and all("--mtp-k 2" in c and "--no-mtp" not in c for c in with_w)
        assert any("--no-mtp" in c for c in runs)


def test_declared_mtp_head_without_weights_is_unsupported() -> None:
    with tempfile.TemporaryDirectory() as td:
        stub, model, argv_log = _stub_env(td)                     # declares a head, no shard index to check
        out = Path(td) / "rec.json"
        rc = _run_main(["run", "--bin", str(stub), "--model", str(model), "--profile", "quick", "--mtp-k", "3",
                        "--ctx-sweep", "4096", "--ctx-sweep-tokens", "64", "--out", str(out)],
                       {"STUB_ARGV_LOG": str(argv_log), "STUB_NO_MTP_HEAD": "1"})
        assert rc == 0
        sc = json.loads(out.read_text())["scenarios"]
        assert sc["S2_mtp_sampled"] == {"status": "unsupported",
                                        "note": "checkpoint has no native MTP weights; pass --mtp-weights"}
        assert set(sc["S8_ctx_sweep"]["modes"]) == {"plain"} and sc["S8_ctx_sweep"]["status"] == "ok"


def test_single_slot_s7_is_unsupported() -> None:
    with tempfile.TemporaryDirectory() as td:
        stub, model, argv_log = _stub_env(td, mtp_layers=0, model_type="gemma4")
        out = Path(td) / "rec.json"
        assert _run_main(["run", "--bin", str(stub), "--model", str(model), "--profile", "standard",
                          "--out", str(out)], {"STUB_ARGV_LOG": str(argv_log)}) == 0
        sc = json.loads(out.read_text())["scenarios"]
        assert sc["S5a_serve_plain_concurrent"]["status"] == "unsupported" and "S2_mtp_sampled" not in sc
        # S7 needs two slots (and INT8 KV): unsupported here, and no server is started for it.
        assert sc["S7_prefix_cache_return"]["status"] == "unsupported"
        assert not [c for c in argv_log.read_text().splitlines() if c.startswith("serve ")]


def test_qwen4_tp2_skips_single_gpu_scenarios() -> None:
    with tempfile.TemporaryDirectory() as td:
        stub, model, argv_log = _stub_env(td, model_type="qwen4_moe")
        out = Path(td) / "rec.json"
        assert _run_main(["run", "--bin", str(stub), "--model", str(model), "--profile", "standard",
                          "--tp", "2", "--devices", "2,3", "--out", str(out)],
                         {"STUB_ARGV_LOG": str(argv_log), "STUB_HELP_FULL": "1"}) == 0
        sc = json.loads(out.read_text())["scenarios"]
        assert sc["S4b_long_k8v4_1m"] == {"status": "unsupported", "note": "--kv-quant k8v4 requires --tp 1"}
        assert sc["S6b_tbt_stall_layer_slice2"]["status"] == "unsupported"
        calls = argv_log.read_text()
        assert "k8v4" not in calls and "--prefill-layer-slice 2" not in calls


def test_sweep_without_measurable_depth_starts_no_server() -> None:
    with patch.object(rb.subprocess, "Popen") as popen:
        res = rb.run_ctx_sweep_scenario("xe-serve", [], ["--no-mtp"], [300000], 64, 1.0, 0.95, 20, 42, 262144)
    assert not popen.called and res["status"] == "error"
    assert res["points"] == [{"target_tokens": 300000, "status": "skipped",
                              "note": "exceeds max_position_embeddings 262144"}]


def test_cli_repeats_keep_draft_counts_and_failures() -> None:
    draft = ("[prefill] 10 tokens in 1.00 ms (10000.0 tok/s), first_tok=1\n"
             "[decode] 255 tokens (90 steps) in 3500.00 ms -> 72.86 tok/s [mtp-K3: drafted=270 accepted=165 "
             "accept_rate=61.1% avg_tok_per_step=2.83]\n")
    plain = "[prefill] 10 tokens in 1.00 ms (10000.0 tok/s), first_tok=1\n[decode] 255 tokens (255 steps) in 7000.00 ms -> 36.43 tok/s\n"
    done = lambda out: rb.subprocess.CompletedProcess([], 0, out, "")
    timeout = rb.subprocess.TimeoutExpired(["xe-serve"], 300)
    with patch.object(rb.subprocess, "run", side_effect=[done(plain), done(draft)]):
        mixed = rb.run_cli_scenario("xe-serve", [], [], "p", 8, [], repeats=2)
    assert mixed["status"] == "ok" and mixed["spec_drafted_runs"] == [0, 270]   # cmd_run rejects this S2
    with patch.object(rb.subprocess, "run", side_effect=[done(draft), timeout]):
        late = rb.run_cli_scenario("xe-serve", [], [], "p", 8, [], repeats=2)
    assert late["status"] == "ok" and late["repeats"] == 1 and late["failed_runs"] == 1
    assert "timeout" in late["error"]
    assert rb.sanitize_receipt_for_public({"config": _SAMPLED, "scenarios": {"S2_mtp_sampled": late}}
                                          )["scenarios"]["S2_mtp_sampled"]["failed_runs"] == 1
    with patch.object(rb.subprocess, "run", side_effect=[timeout]):
        early = rb.run_cli_scenario("xe-serve", [], [], "p", 8, [], repeats=2)
    assert early["status"] == "error" and early["failed_runs"] == 1
    for runs in ([0, 270], [270, 0], [0]):
        bad = rb.mtp_scenario_result({**mixed, "spec_drafted_runs": runs, "failed_runs": 1, "error": "timeout"})
        assert bad["status"] == "error" and "decode_tps_median" not in bad and bad["failed_runs"] == 1
    assert rb.mtp_scenario_result({**mixed, "spec_drafted_runs": [270, 250]})["status"] == "ok"
    no_head = {"status": "error", "error": "Fail-closed: --mtp-k > 0 requires native MTP weights in --model"}
    assert rb.mtp_scenario_result(no_head)["status"] == "unsupported"
    assert rb.mtp_scenario_result(no_head, explicit_weights=True) == no_head
    public = rb.sanitize_receipt_for_public({"config": _SAMPLED, "scenarios": {"S2_mtp_sampled": bad}})
    assert public["scenarios"]["S2_mtp_sampled"] == {"status": "error", "failed_runs": 1}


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
    test_parse_spec_accept_rate_formats()
    test_detect_qwen3_hybrid_native_mtp()
    test_build_base_args_tp()
    test_sweep_helpers()
    test_fit_long_prompt_to_budget()
    test_parse_chat_timings()
    test_sweep_markdown()
    test_public_report_keeps_tp_acceptance_and_sweep()
    test_parse_spec_anchored_to_decode_line()
    test_sweep_point_problem()
    test_detect_mtp_weights_and_root_max_pos()
    test_topology_and_old_receipt_compare()
    test_cmd_run_rejects_bad_topology()
    test_cmd_run_tp_mtp_sweep_end_to_end()
    test_cmd_run_standard_profile_without_mtp_drafts()
    test_cmd_run_external_mtp_weights()
    test_cli_repeats_keep_draft_counts_and_failures()
    test_sweep_without_measurable_depth_starts_no_server()
    test_declared_mtp_head_without_weights_is_unsupported()
    test_single_slot_s7_is_unsupported()
    test_qwen4_tp2_skips_single_gpu_scenarios()
    print("test_xe_release_bench: ALL PASSED")
