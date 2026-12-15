#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Greedy speculative-decoding parity sweep for Qwen4 (needs a checkpoint and a GPU).

Every cell starts one server, sends C requests at once (at least two distinct prompts per cell), and compares
each streamed token with the same prompt served alone by the same binary without any drafter (`--mtp-k 0`,
`--max-concurrent 1`). It reports, per cell: verify rows (from XE_Q4_BATCH_STATS=1), ndiff, accepted tokens per
verify step, and aggregate tok/s against the serial stream.

Cell syntax: MODE/K/C[/OPTION...], for example `mtp/3/4`, `dflash/7/2/noadapt`, `dflash/7/2/long/think`.
  MODE    mtp | dflash | suffix (DFlash-2 plus --suffix-draft K, C = 1 only) | plain (no drafter, batched decode only)
  OPTION  noadapt (XE_DFLASH_ADAPTIVE_K=0), json (response_format json_object + XE_STRUCTURED_SPEC=1),
          long (two ~16K-token prompts without a shared prefix, issue #83 shape), think (reasoning on),
          same (C copies of one prompt, issue #83 case A), solo (also serve prompt 0 alone on this server first)

Results append to OUT/cells.jsonl; a cell already there is skipped, so a run can stop and resume. The serial
reference of each prompt is cached in OUT/serial.json. Keep each invocation under the GPU lock time limit.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]

# Three kinds of real text prompts: code, prose explanation, structured list/data.
PROMPTS = {
    'code-csv': 'Write a Python function that parses a CSV file and returns the rows as a list of dictionaries. '
                'Include type hints and a docstring, then explain the edge cases.',
    'code-lru': 'Implement an LRU cache class in C++ with get and put in O(1), using std::list and '
                'std::unordered_map. Then write three unit tests for it with plain asserts.',
    'prose-btree': 'Explain how a B-tree differs from a binary search tree, with a short worked example of '
                   'inserting the keys 5, 8, 12, 3, 1 into an order-3 B-tree.',
    'prose-tcp': 'Explain what happens, step by step, between typing a URL into a browser and the first byte of '
                 'the page arriving. Cover DNS, TCP, TLS and HTTP in plain language.',
    'list-primes': 'List the first 60 prime numbers on separate lines, then write a Python function that checks '
                   'primality and explain its time complexity in two sentences.',
    'list-countries': 'Give a table of 25 countries with columns: country, capital, continent, and approximate '
                      'population in millions. Use Markdown table syntax, then summarise the table in one line.',
    'code-bash': 'Write a bash script that backs up a directory to a timestamped tar.gz, keeps the last 7 backups, '
                 'and prints a summary. Explain each line briefly.',
    'prose-gc': 'Compare reference counting and tracing garbage collection. Give two advantages and two '
                'disadvantages of each, and name one language that uses each approach.',
}
JSON_PROMPTS = {
    'json-person': 'Return a JSON object describing a fictional software engineer with fields name, age, '
                   'languages (array of strings), and projects (array of objects with title and year).',
    'json-inventory': 'Return a JSON object for a small shop inventory: an array "items" of 6 objects with sku, '
                      'name, price and quantity, plus a "total_value" number.',
}
LONG_QUESTIONS = ('Summarize the main points of this text in exactly 10 bullet points.',
                  'Describe the purpose and tone of this text in exactly 8 bullet points.')


def long_prompts(target_chars):
    """Two ~16K-token prompts from disjoint sets of the repository's own docs (no shared prefix)."""
    docs = sorted(p for p in (ROOT / 'docs').glob('*.md') if p.stat().st_size > 2000)
    texts = ['', '']
    for i, path in enumerate(docs):
        side = i % 2
        if len(texts[side]) < target_chars:
            texts[side] += path.read_text(errors='replace') + '\n\n'
    assert all(len(t) >= target_chars for t in texts), 'not enough docs text for the long prompts'
    return {f'long-{i}': texts[i][:target_chars] + '\n\n' + LONG_QUESTIONS[i] for i in range(2)}


def cell_prompts(cell, prompts):
    names = list(JSON_PROMPTS) if 'json' in cell['opts'] else [n for n in prompts if n.startswith('long-')] \
        if 'long' in cell['opts'] else list(PROMPTS)
    if 'same' in cell['opts']:
        return [names[0]] * cell['c']
    return [names[i % len(names)] for i in range(cell['c'])]


def parse_cell(text):
    parts = text.split('/')
    mode, k, c, opts = parts[0], int(parts[1]), int(parts[2]), set(parts[3:])
    assert mode in ('mtp', 'dflash', 'suffix', 'plain'), text
    assert opts <= {'noadapt', 'json', 'long', 'think', 'same', 'solo'}, text
    if mode == 'plain':
        assert k == 0, text
    if mode == 'suffix':
        assert c == 1, f'{text}: suffix drafting runs at --max-concurrent 1 only'
    return {'id': text, 'mode': mode, 'k': k, 'c': c, 'opts': opts}


def server_cmd(args, cell, max_seq):
    cmd = [args.binary, 'serve', '--model', args.model, '--kernels', args.kernels, '--device', str(args.device),
           '--max-seq', str(max_seq), '--kv-quant', args.kv_quant, '--no-vision', '--no-update-check',
           '--host', '127.0.0.1', '--port', str(args.port), '--max-concurrent', str(cell['c'] if cell else 1)]
    if getattr(args, 'ngram_table', None):
        cmd += ['--ngram-table', args.ngram_table]
    if args.prefill_chunk:
        cmd += ['--prefill-chunk', str(args.prefill_chunk)]
    if not args.prefix_cache:
        cmd.append('--no-prefix-cache')
    mode = cell['mode'] if cell else 'plain'
    if mode == 'mtp':
        cmd += ['--mtp-k', str(cell['k'])]
    elif mode == 'dflash':
        cmd += ['--mtp-k', '0', '--dflash', args.dflash, '--dflash-k', str(cell['k'])]
    elif mode == 'suffix':
        cmd += ['--mtp-k', '0', '--dflash', args.dflash, '--dflash-k', '7', '--suffix-draft', str(cell['k'])]
    else:
        cmd += ['--mtp-k', '0']
    return cmd


@contextmanager
def serve(args, cell, max_seq, log_path):
    env = {**os.environ, 'XE_Q4_BATCH_STATS': '1'}
    if cell and 'noadapt' in cell['opts']:
        env['XE_DFLASH_ADAPTIVE_K'] = '0'
    if cell and 'json' in cell['opts']:
        env['XE_STRUCTURED_SPEC'] = '1'
    cmd = server_cmd(args, cell, max_seq)
    with log_path.open('w') as log:
        log.write(' '.join(cmd) + '\n')
        log.flush()
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            until = time.monotonic() + 300
            while time.monotonic() < until:
                if proc.poll() is not None:
                    raise RuntimeError(f'server exited {proc.returncode}: {log_path}')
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
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def stream(args, prompt, think, json_mode, barrier=None, first_piece=None, *, sample_top_k=None):
    body = {'model': 'qwen4', 'messages': [{'role': 'user', 'content': prompt}], 'temperature': 0,
            'max_tokens': args.max_tokens, 'stream': True, 'stream_options': {'include_usage': True},
            'chat_template_kwargs': {'enable_thinking': think}}
    if sample_top_k is not None:
        body.update(temperature=1.0, top_p=0.95, top_k=sample_top_k, seed=42)
    if json_mode:
        body['response_format'] = {'type': 'json_object'}
    request = Request(f'http://127.0.0.1:{args.port}/v1/chat/completions', json.dumps(body).encode(),
                      {'Content-Type': 'application/json'})
    if barrier:
        barrier.wait(timeout=60)
    pieces, timings, t0 = [], {}, time.monotonic()
    with urlopen(request, timeout=900) as response:
        for line in response:
            if not line.startswith(b'data: {'):
                continue
            chunk = json.loads(line[6:])
            timings = chunk.get('timings', timings)
            for choice in chunk.get('choices', []):
                delta = choice.get('delta', {})
                piece = (delta.get('reasoning_content') or '') + (delta.get('content') or '')
                if piece:
                    pieces.append(piece)
                    if first_piece is not None and len(pieces) == 1:
                        first_piece.set()
    return {'pieces': pieces, 'timings': timings, 'wall_s': time.monotonic() - t0}


def run_concurrent(args, prompt_texts, think, json_mode):
    barrier, out = threading.Barrier(len(prompt_texts)), {}

    def work(i, text):
        try:
            out[i] = stream(args, text, think, json_mode, barrier)
        except Exception as exc:  # reported per stream, never treated as a match
            out[i] = {'error': repr(exc)}

    threads = [threading.Thread(target=work, args=(i, t)) for i, t in enumerate(prompt_texts)]
    t0 = time.monotonic()
    [t.start() for t in threads]
    [t.join() for t in threads]
    return [out[i] for i in range(len(prompt_texts))], time.monotonic() - t0


def compare(ref, got):
    """ndiff = positions whose streamed piece differs, plus the length difference; first = first such position."""
    a, b = ref['pieces'], got.get('pieces')
    if b is None:
        return {'ndiff': None, 'first': None, 'error': got.get('error')}
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    ndiff = len(diff) + abs(len(a) - len(b))
    first = diff[0] if diff else (None if len(a) == len(b) else min(len(a), len(b)))
    return {'ndiff': ndiff, 'first': first,
            'ref_tail': ''.join(a[first:first + 4]) if first is not None else '',
            'got_tail': ''.join(b[first:first + 4]) if first is not None else ''}


def tokens_per_step(timings):
    n, acc = timings.get('predicted_n', 0), timings.get('spec_accepted', 0)
    steps = n - 1 - acc  # each verify step emits 1 + accepted tokens; the first token comes from prefill
    return round((n - 1) / steps, 3) if steps > 0 else None


def verify_rows(log_text):
    rows = [int(m) for m in re.findall(r'multi_slot_step M=(\d+)', log_text)]
    hist = {}
    for r in rows:
        hist[r] = hist.get(r, 0) + 1
    return {'max': max(rows) if rows else None, 'hist': dict(sorted(hist.items()))}


def key_of(text, args, think, json_mode):
    h = hashlib.sha256(f'{text}|{args.max_tokens}|{think}|{json_mode}|{args.kv_quant}'.encode()).hexdigest()
    return h[:16]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--binary', default='build/xe-serve')
    parser.add_argument('--kernels', default='kernels')
    parser.add_argument('--model', required=True)
    parser.add_argument('--dflash', help='DFlash-2 drafter directory (needed by dflash and suffix cells)')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--port', type=int, default=18975)
    parser.add_argument('--kv-quant', default='int8')
    parser.add_argument('--prefill-chunk', type=int, default=0, help='0 = server auto')
    parser.add_argument('--prefix-cache', action='store_true', help='keep the prefix cache on (default off)')
    parser.add_argument('--max-tokens', type=int, default=256)
    parser.add_argument('--long-chars', type=int, default=60000)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--force', action='store_true', help='re-run cells already in cells.jsonl')
    parser.add_argument('cells', nargs='+', help='MODE/K/C[/OPTION...]')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cells = [parse_cell(c) for c in args.cells]
    assert all(c['mode'] in ('mtp', 'plain') or args.dflash for c in cells), '--dflash is required'

    prompts = {**PROMPTS, **JSON_PROMPTS}
    if any('long' in c['opts'] for c in cells):
        prompts.update(long_prompts(args.long_chars))
    max_seq = 32768 if any('long' in c['opts'] for c in cells) else 8192

    serial_path, cells_path = args.out / 'serial.json', args.out / 'cells.jsonl'
    serial = json.loads(serial_path.read_text()) if serial_path.exists() else {}
    done = set()
    if cells_path.exists() and not args.force:
        done = {json.loads(line)['cell'] for line in cells_path.read_text().splitlines() if line.strip()}

    # Serial reference: one server, no drafter, one slot, every needed (prompt, think, json) once.
    need = {}
    for cell in cells:
        think, json_mode = 'think' in cell['opts'], 'json' in cell['opts']
        for name in cell_prompts(cell, prompts):
            key = key_of(prompts[name], args, think, json_mode)
            if key not in serial:
                need[key] = (name, think, json_mode)
    if need:
        with serve(args, None, max_seq, args.out / 'serial.log'):
            for key, (name, think, json_mode) in need.items():
                serial[key] = {'name': name, **stream(args, prompts[name], think, json_mode)}
                serial_path.write_text(json.dumps(serial))
                print(f'serial {name} think={think} json={json_mode}: {len(serial[key]["pieces"])} pieces', flush=True)

    for cell in cells:
        if cell['id'] in done:
            print(f'skip {cell["id"]} (already in {cells_path})', flush=True)
            continue
        think, json_mode = 'think' in cell['opts'], 'json' in cell['opts']
        names = cell_prompts(cell, prompts)
        log_path = args.out / ('server-' + cell['id'].replace('/', '_') + '.log')
        record = {'cell': cell['id'], 'prompts': names}
        try:
            with serve(args, cell, max_seq, log_path):
                if 'solo' in cell['opts']:
                    solo = stream(args, prompts[names[0]], think, json_mode)
                    record['solo'] = compare(serial[key_of(prompts[names[0]], args, think, json_mode)], solo)
                results, wall = run_concurrent(args, [prompts[n] for n in names], think, json_mode)
        except Exception as exc:
            record['error'] = repr(exc)
            results, wall = [], 0.0
        log_text = log_path.read_text(errors='replace')
        streams = []
        for name, got in zip(names, results):
            ref = serial[key_of(prompts[name], args, think, json_mode)]
            t = got.get('timings', {})
            streams.append({'prompt': name, **compare(ref, got), 'n': t.get('predicted_n'),
                            'tok_s': t.get('predicted_per_second'), 'drafted': t.get('spec_drafted', 0),
                            'accepted': t.get('spec_accepted', 0), 'batched_steps': t.get('spec_batched_steps', 0),
                            'tok_per_step': tokens_per_step(t),
                            'serial_tok_s': ref['timings'].get('predicted_per_second')})
        total = sum(s['n'] or 0 for s in streams)
        serial_tps = [s['serial_tok_s'] for s in streams if s['serial_tok_s']]
        record.update({
            'streams': streams,
            'ndiff': None if any(s['ndiff'] is None for s in streams) or not streams else sum(s['ndiff'] for s in streams),
            'verify_rows': verify_rows(log_text),
            'decode_batch': (re.findall(r'decode_batch=(\d+)', log_text) or [None])[0],
            'agg_tok_s': round(total / wall, 1) if wall else None,
            'serial_tok_s': round(sum(serial_tps) / len(serial_tps), 1) if serial_tps else None,
        })
        if record['agg_tok_s'] and record['serial_tok_s']:
            record['vs_serial'] = round(record['agg_tok_s'] / record['serial_tok_s'], 2)
        with cells_path.open('a') as f:
            f.write(json.dumps(record) + '\n')
        div = [f"{s['prompt']}@{s['first']}" for s in streams if s['ndiff']]
        print(f"{cell['id']}: ndiff={record['ndiff']} rows={record['verify_rows']} agg={record['agg_tok_s']} tok/s "
              f"vs_serial={record.get('vs_serial')} tok/step={[s['tok_per_step'] for s in streams]} "
              f"diverged={div or '-'} {record.get('error', '')}", flush=True)


if __name__ == '__main__':
    main()
