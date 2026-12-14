#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check MTP live-slot boundaries on a fresh Qwen4 server.

Run with --mtp-k 3 --prefix-cache-mb 2048 and --max-concurrent 1, then 2.
For each server run python3 tests/test_mtp_live_prefix.py --port PORT.
"""
import argparse
import json
import urllib.request


def check(port):
    def request(path, data=None):
        body = json.dumps(data).encode() if data is not None else None
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as response:
            return json.load(response), response.headers

    def complete(ids, limit, **opts):
        return request("/v1/completions", dict(prompt=ids, temperature=0, max_tokens=limit, **opts))

    caps, _ = request("/v1/capabilities")
    if not caps["prefix_cache"] or caps["drafter"] != "mtp":
        raise RuntimeError("Enable both MTP and the prefix cache")
    for limit in (2, 1, 3, 7, 16):
        for change in (False, True):
            # Keep the prompt below the minimum snapshot length. Logprobs
            # disable drafting and give us exact IDs without retokenizing text.
            prompt = f"Sequence {limit}{'a' if change else 'b'}: 1 2 3 4 5 6 7 8"
            tokens = request("/tokenize", {"prompt": prompt})[0]["tokens"]
            ref, _ = complete(tokens, limit, logprobs=1)
            ids = ref["choices"][0]["logprobs"]["token_ids"]
            if len(tokens) >= 32 or len(ids) != limit or (limit == 2 and ids[0] == ids[1]):
                raise RuntimeError(f"Unusable fixture for {limit} output tokens")
            prime, _ = complete(tokens, limit)
            if (prime["choices"][0]["text"] != ref["choices"][0]["text"] or
                    prime["timings"]["cache_n"] or (limit >= 7 and not prime["timings"].get("spec_drafted"))):
                raise RuntimeError(f"Failed to prime a fresh, matching MTP slot at limit {limit}")

            # The last emitted token is the lookahead for the committed rows.
            # At limit 2 the stale prefill lookahead was the first output token.
            prefix = tokens + ids[:-1]
            wrong = ids[0] if ids[0] != ids[-1] else int(ids[-1] == 0)
            result, headers = complete(prefix + [wrong if change else ids[-1]], 8)
            t = result["timings"]
            if change:
                reason = "live_mtp_lookahead_mismatch"
                if (t["cache_n"] or t["cache_status"] != "miss" or t.get("cache_miss_pos") != len(prefix) or
                        t.get("cache_miss_reason") != reason or headers.get("X-Xe-Cache-Miss-Reason") != reason):
                    raise RuntimeError(f"Expected a lookahead miss at limit {limit}, got {t}")
            elif t["cache_n"] != len(prefix) or t["cache_status"] != "live":
                raise RuntimeError(f"Expected a full live hit at limit {limit}, got {t}")
        print(f"PASS live hit and changed lookahead at max_tokens={limit}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    check(parser.parse_args().port)
