#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""GPU regression for GitHub issue #55: batched DFlash-2 must match serial greedy token for token.

Compares each prompt served alone by the target only (C=1, no drafter) with the same prompts sent together
to a DFlash-2 server (C=2..4, K=7). Fails on the first divergent streamed token and requires that the batched
run verified at least one batch of 9..16 rows (the range that needs the exact-M=1 kernels).
With --qsa-boundary, also compare greedy text for 2,048-token inputs across the first sparse QSA row
on a single-slot server, then with one and two active requests on a multi-slot server. Use a Qwen4 checkpoint with the default QSA geometry.
Requires a checkpoint and a drafter. The boundary test starts a separate single-slot drafter; stop other servers on the chosen device first.
"""
import argparse
import json
import re
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.request import Request, urlopen

PROMPTS = [
    'Write a Python function that parses a CSV file and returns the rows as a list of dictionaries. '
    'Include type hints and a docstring, then explain the edge cases.',
    'Explain how a B-tree differs from a binary search tree, with a short worked example of inserting '
    'the keys 5, 8, 12, 3, 1 into an order-3 B-tree.',
    'List the first 60 prime numbers on separate lines, then write a Python function that checks primality '
    'and explain its time complexity in two sentences.',
    'Write a bash script that backs up a directory to a timestamped tar.gz, keeps the last 7 backups, and '
    'prints a summary. Explain each line briefly.',
]


@contextmanager
def serve(args, slots, dflash, log_path):
    cmd = [args.binary, 'serve', '--model', args.model, '--kernels', args.kernels, '--device', str(args.device),
           '--max-concurrent', str(slots), '--max-seq', '16384', '--kv-quant', 'int8', '--no-prefix-cache',
           '--no-vision', '--no-think', '--no-update-check', '--host', '127.0.0.1', '--port', str(args.port),
           '--ngram-residency', args.ngram_residency]
    if args.tp > 1:
        cmd += ['--tp', str(args.tp)]
    cmd += ['--dflash', args.dflash, '--dflash-k', '7'] if dflash else ['--mtp-k', '0']
    env = {**__import__('os').environ, 'XE_Q4_BATCH_STATS': '1'}
    if args.ngram_table:
        cmd += ['--ngram-table', args.ngram_table]
    if args.qsa_boundary:
        # Keep serial and paired prefill layouts identical.
        cmd += ['--prefill-chunk', '512']
        env['XE_NO_LAYER_MAJOR_PREFILL'] = '1'
    with log_path.open('w') as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            until = time.monotonic() + 240
            while time.monotonic() < until:
                assert proc.poll() is None, (cmd, proc.returncode, log_path)
                try:
                    urlopen(f'http://127.0.0.1:{args.port}/health', timeout=2).read()
                    break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError(log_path)
            yield
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def stream(args, prompt, barrier=None):
    body = json.dumps({'model': 'qwen4', 'messages': [{'role': 'user', 'content': prompt}], 'temperature': 0,
                       'top_p': 1, 'top_k': 1, 'seed': 42, 'max_tokens': args.max_tokens, 'stream': True,
                       'chat_template_kwargs': {'enable_thinking': False}}).encode()
    request = Request(f'http://127.0.0.1:{args.port}/v1/chat/completions', body, {'Content-Type': 'application/json'})
    if barrier:
        barrier.wait(timeout=30)
    pieces = []
    with urlopen(request, timeout=600) as response:
        for line in response:
            if not line.startswith(b'data: {'):
                continue
            for choice in json.loads(line[6:]).get('choices', []):
                delta = choice.get('delta', {})
                piece = (delta.get('content') or '') + (delta.get('reasoning_content') or '')
                if piece:
                    pieces.append(piece)
    return pieces


def post(args, route, payload):
    req = Request(f'http://127.0.0.1:{args.port}/{route}', json.dumps(payload).encode(),
                  {'Content-Type': 'application/json'})
    with urlopen(req, timeout=600) as response:
        return json.load(response)


def boundary_prompts(args):
    prompts = []
    for name in ('test_qwen4_multislot_exactness_cpu.cpp', 'test_qwen4_live_slot_mtp_cpu.cpp'):
        text = Path(__file__).with_name(name).read_text()
        ids = post(args, 'tokenize', {'prompt': text})['tokens'][:2048]
        assert len(ids) == 2048, name
        prompts.append(ids)
    return prompts


def boundary_completion(args, ids, barrier=None, *, target_only=False):
    if barrier:
        barrier.wait(timeout=30)
    r = post(args, 'v1/completions', dict(model='qwen4', prompt=ids, temperature=0, seed=42, max_tokens=128))
    assert r['usage']['completion_tokens'] == 128, r['usage']
    timings = r['timings']
    assert timings['cache_n'] == 0, timings
    if not target_only:
        assert timings.get('spec_drafted', 0) > 0, timings
    if barrier:
        assert timings.get('spec_batched_steps', 0) > 0, timings
    return r['choices'][0]['text']


def concurrent(args, prompts, worker=stream):
    barrier, out = threading.Barrier(len(prompts)), {}

    def work(i, prompt):
        out[i] = worker(args, prompt, barrier)

    threads = [threading.Thread(target=work, args=(i, p)) for i, p in enumerate(prompts)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    return [out[i] for i in range(len(prompts))]


def first_divergence(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', default='build/xe-serve')
    parser.add_argument('--kernels', default='kernels')
    parser.add_argument('--model', required=True)
    parser.add_argument('--dflash', required=True)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--tp', type=int, choices=(1, 2), default=1,
                        help='TP=2 supports only the single-slot QSA check')
    parser.add_argument('--port', type=int, default=18973)
    parser.add_argument('--slots', type=int, choices=(2, 3, 4), default=2)
    parser.add_argument('--max-tokens', type=int, default=192)
    parser.add_argument('--ngram-residency', default='auto')
    parser.add_argument('--ngram-table')
    parser.add_argument('--qsa-boundary', action='store_true')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.tp == 2 and not args.qsa_boundary:
        parser.error('--tp 2 requires --qsa-boundary')
    args.out.mkdir(parents=True, exist_ok=True)
    prompts = PROMPTS[:args.slots]

    with serve(args, 1, False, args.out / 'serial.log'):
        serial = [stream(args, p) for p in prompts] if args.tp == 1 else []
        if args.qsa_boundary:
            ids = boundary_prompts(args)
            expected = [boundary_completion(args, p, target_only=True) for p in ids]
    if args.qsa_boundary:
        # max_concurrent=1 dispatches to run_qwen4_dflash2_session, even over HTTP.
        with serve(args, 1, True, args.out / 'single-slot.log'):
            standalone = [boundary_completion(args, p) for p in ids]
            assert standalone == expected, 'QSA boundary mismatch on the single-slot DFlash path'
            print('QSA boundary: both single-slot completions match serial greedy text')
        if args.tp == 2:
            return  # Batched DFlash only supports one GPU.
    with serve(args, args.slots, True, args.out / 'batched.log'):
        batched = concurrent(args, prompts)
        if args.qsa_boundary:
            single = boundary_completion(args, ids[0])
            pair = concurrent(args, ids, boundary_completion)
            mismatches = [i for i in range(2) if pair[i] != expected[i]]
            assert single == expected[0] and not mismatches, (
                f'QSA boundary mismatch: single={single != expected[0]}, paired indices={mismatches}')
            print('QSA boundary: single and both paired completions match serial greedy text')
    log = (args.out / 'batched.log').read_text()
    verify_rows = [int(m) for m in re.findall(r'multi_slot_step M=(\d+)', log)]
    wide = [m for m in verify_rows if 9 <= m <= 16]
    assert wide, f'no 9..16-row batch ran; the test did not reach the exact-M kernels: {sorted(set(verify_rows))}'
    assert max(verify_rows) <= 16, f'a verify batch exceeded 16 rows: {max(verify_rows)}'
    for i, (a, b) in enumerate(zip(serial, batched)):
        div = first_divergence(a, b)
        assert div is None, f'prompt {i}: batched DFlash differs from serial at token {div}: {a[div:div+3]} vs {b[div:div+3]}'
    print(f'C={args.slots}: {len(prompts)} streams match serial greedy (ndiff = 0), '
          f'{len(wide)} verify batches of 9..16 rows, max rows {max(verify_rows)}')


if __name__ == '__main__':
    main()
