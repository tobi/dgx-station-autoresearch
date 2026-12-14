#!/usr/bin/env python3
"""Cross-mode serving equivalence & isolation verification against live ds serve.

Checks:
  1. Cold vs warm full-prefix cache reuse (greedy exact match + cached_tokens > 0)
  2. Streaming SSE vs non-streaming JSON exact text & usage equivalence
  3. C=1 baseline vs C=4 concurrent mixed-length batching (zero cross-slot bleed,
     exact/near-exact greedy match + unique per-request nonce/answer verification)
  4. Partial shared-prefix reuse across distinct tails (cached_tokens > 0 + exact answers)
  5. Multi-turn tool-result continuation (prefix reuse across turns + exact answer)

Run through ./scripts/run_test_cycle.sh so execution stays strictly <=300s.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from typing import Any


def http_json(url: str, payload: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_sse_responses(url: str, payload: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
    body = dict(payload)
    body["stream"] = True
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    text_chunks: list[str] = []
    completed: dict[str, Any] | None = None
    event_types: list[str] = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            ev = json.loads(data_str)
            etype = ev.get("type", "")
            event_types.append(etype)
            if etype == "response.output_text.delta":
                text_chunks.append(ev.get("delta", ""))
            elif etype == "response.completed":
                completed = ev.get("response", {})
    if completed is None:
        raise RuntimeError(f"SSE stream ended without response.completed (events={event_types[-5:]})")
    return {
        "text": "".join(text_chunks),
        "completed_text": extract_response_text(completed),
        "usage": completed.get("usage", {}),
        "events": event_types,
    }


def extract_response_text(resp: dict[str, Any]) -> str:
    parts: list[str] = []
    for item in resp.get("output", []):
        if item.get("type") == "message":
            for c in item.get("content", []):
                if c.get("type") in ("output_text", "text"):
                    parts.append(c.get("text", ""))
    return "".join(parts)


def get_cached_tokens(usage: dict[str, Any]) -> int:
    details = usage.get("input_tokens_details") or {}
    return int(details.get("cached_tokens", 0) or 0)


def make_filler(seed_tag: str, n_lines: int) -> str:
    lines = []
    for i in range(n_lines):
        v = (i * 2654435761 + 97) % 1000003
        lines.append(
            f"[{seed_tag} rec-{i:04d}] module=worker_{i % 19} latency_us={(v % 4096) + 12} "
            f"checksum={v:06x} region=zone_{(i * 7) % 11} status=ok"
        )
    return "\n".join(lines)


def call_responses(
    base_url: str,
    model: str,
    input_data: Any,
    *,
    instructions: str = "Be concise and exact.",
    max_output_tokens: int = 48,
    stream: bool = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "instructions": instructions,
        "input": input_data,
        "temperature": 0.0,
        "max_output_tokens": max_output_tokens,
        "reasoning": {"effort": "none"},
    }
    url = f"{base_url.rstrip('/')}/v1/responses"
    if stream:
        return http_sse_responses(url, payload)
    resp = http_json(url, payload)
    return {
        "text": extract_response_text(resp),
        "usage": resp.get("usage", {}),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Cross-mode serving equivalence verification")
    ap.add_argument("--url", default="http://127.0.0.1:8002", help="Base server URL")
    ap.add_argument("--model", default="current", help="Model ID")
    args = ap.parse_args()

    t_start = time.monotonic()
    run_id = uuid.uuid4().hex[:8]
    failures: list[str] = []

    with urllib.request.urlopen(f"{args.url.rstrip('/')}/health", timeout=10) as h:
        health = json.loads(h.read().decode("utf-8"))
    print(f"=== Cross-mode equivalence gate (run={run_id}, engine={health.get('engine_mode')}, max_num_seqs={health.get('max_num_seqs')}) ===")

    # 1. Cold vs Warm full-prefix cache reuse + SSE vs JSON equivalence
    shared_block = make_filler(f"eq-{run_id}", 140)
    prompt_a = (
        f"Reference log ({run_id}):\n{shared_block}\n\n"
        f"Question: Compute 37 * 43 and reply in the exact format: RESULT=<number>, TAG={run_id}."
    )
    r_cold = call_responses(args.url, args.model, prompt_a, max_output_tokens=32, stream=False)
    r_warm_json = call_responses(args.url, args.model, prompt_a, max_output_tokens=32, stream=False)
    r_warm_sse = call_responses(args.url, args.model, prompt_a, max_output_tokens=32, stream=True)

    cold_cached = get_cached_tokens(r_cold["usage"])
    warm_json_cached = get_cached_tokens(r_warm_json["usage"])
    warm_sse_cached = get_cached_tokens(r_warm_sse["usage"])
    in_toks = int(r_cold["usage"].get("input_tokens", 0))

    print(
        f"[1] Cold vs Warm & SSE vs JSON: in_toks={in_toks}, cached=(cold:{cold_cached}, warm_json:{warm_json_cached}, warm_sse:{warm_sse_cached})"
    )
    if cold_cached != 0:
        failures.append(f"cold request unexpectedly reported cached_tokens={cold_cached}")
    if warm_json_cached <= 0 or warm_sse_cached <= 0:
        failures.append(f"warm requests missed prefix cache: json={warm_json_cached}, sse={warm_sse_cached}")
    if r_cold["text"] != r_warm_json["text"]:
        failures.append(f"cold vs warm JSON mismatch:\n  cold={r_cold['text']!r}\n  warm={r_warm_json['text']!r}")
    if r_warm_sse["text"] != r_warm_sse["completed_text"]:
        failures.append("SSE delta concatenation != response.completed text")
    if r_cold["text"] != r_warm_sse["text"]:
        failures.append(f"cold JSON vs warm SSE mismatch:\n  json={r_cold['text']!r}\n  sse ={r_warm_sse['text']!r}")
    if "1591" not in r_cold["text"] or run_id not in r_cold["text"]:
        failures.append(f"check [1] answer unexpected: {r_cold['text']!r}")
    if not failures:
        print(f"    PASS exact text match ({len(r_cold['text'])} chars): {r_cold['text'].strip()!r}")

    # 2. Partial shared-prefix reuse across distinct tails
    prompt_b = (
        f"Reference log ({run_id}):\n{shared_block}\n\n"
        f"Question: Compute 19 * 29 and reply in the exact format: RESULT=<number>, TAIL=BETA_{run_id}."
    )
    r_partial = call_responses(args.url, args.model, prompt_b, max_output_tokens=32, stream=False)
    partial_cached = get_cached_tokens(r_partial["usage"])
    print(f"[2] Partial prefix reuse: in_toks={r_partial['usage'].get('input_tokens')}, cached={partial_cached}")
    if partial_cached < int(in_toks * 0.85):
        failures.append(f"partial prefix reuse too low: {partial_cached} / {in_toks}")
    if "551" not in r_partial["text"] or f"BETA_{run_id}" not in r_partial["text"]:
        failures.append(f"check [2] partial-prefix answer unexpected: {r_partial['text']!r}")
    else:
        print(f"    PASS partial cache hit ({partial_cached}/{in_toks} toks) + exact answer: {r_partial['text'].strip()!r}")

    # 3. C=1 baseline vs C=4 concurrent mixed-length batching (cross-slot isolation + equivalence)
    cases = [
        ("short", f"c4-s-{run_id}", 10, "Compute 123 + 456. Reply ONLY: ANS=<number> CODE=ALPHA.", "579", "ALPHA"),
        ("med", f"c4-m-{run_id}", 60, "Compute 24 * 25. Reply ONLY: ANS=<number> CODE=BRAVO.", "600", "BRAVO"),
        ("long", f"c4-l-{run_id}", 160, "Compute 1000 - 273. Reply ONLY: ANS=<number> CODE=CHARLIE.", "727", "CHARLIE"),
        ("shared", f"eq-{run_id}", 140, "Compute 81 * 9. Reply ONLY: ANS=<number> CODE=DELTA.", "729", "DELTA"),
    ]
    prompts_c4 = []
    for name, tag, n_lines, q, exp_num, exp_code in cases:
        body = shared_block if tag == f"eq-{run_id}" else make_filler(tag, n_lines)
        prompts_c4.append((name, f"Reference log ({tag}):\n{body}\n\n{q}", exp_num, exp_code))

    # Sequential C=1 reference
    seq_outputs: dict[str, str] = {}
    for name, prompt, exp_num, exp_code in prompts_c4:
        r = call_responses(args.url, args.model, prompt, max_output_tokens=24, stream=False)
        seq_outputs[name] = r["text"]
        if exp_num not in r["text"] or exp_code not in r["text"]:
            failures.append(f"C=1 baseline {name} wrong: {r['text']!r}")

    # Concurrent C=4 with fresh unique cold salts on a second set AND exact-same prompts on the warm set
    conc_outputs: dict[str, str] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = {
            pool.submit(call_responses, args.url, args.model, prompt, max_output_tokens=24, stream=True): name
            for name, prompt, _, _ in prompts_c4
        }
        for fut in concurrent.futures.as_completed(futs):
            name = futs[fut]
            conc_outputs[name] = fut.result()["text"]

    exact_matches = 0
    for name, _, exp_num, exp_code in prompts_c4:
        s_txt = seq_outputs[name]
        c_txt = conc_outputs[name]
        if exp_num not in c_txt or exp_code not in c_txt:
            failures.append(f"C=4 concurrent {name} wrong/contaminated: {c_txt!r}")
        if s_txt == c_txt:
            exact_matches += 1
        else:
            failures.append(f"C=1 vs C=4 greedy divergence on {name}:\n  C=1={s_txt!r}\n  C=4={c_txt!r}")
    print(f"[3] C=1 vs C=4 concurrent isolation: exact_matches={exact_matches}/4")
    if exact_matches == 4:
        print("    PASS all 4 concurrent mixed-length streams bit-exact with C=1 baseline")

    # 4. Multi-turn conversation / tool-output continuation prefix reuse
    turn1_input = [
        {"role": "user", "content": f"Context ({run_id}):\n{shared_block}\n\nAcknowledge with OK."},
    ]
    r_t1 = call_responses(args.url, args.model, turn1_input, max_output_tokens=16, stream=False)
    turn2_input = [
        {"role": "user", "content": f"Context ({run_id}):\n{shared_block}\n\nAcknowledge with OK."},
        {"role": "assistant", "content": r_t1["text"]},
        {"role": "user", "content": f"Now compute 17 * 17 and reply ONLY: SQ=<number> RUN={run_id}."},
    ]
    r_t2 = call_responses(args.url, args.model, turn2_input, max_output_tokens=24, stream=False)
    t2_cached = get_cached_tokens(r_t2["usage"])
    t2_in = int(r_t2["usage"].get("input_tokens", 0))
    print(f"[4] Multi-turn continuation: in_toks={t2_in}, cached={t2_cached}")
    if t2_cached < int(in_toks * 0.80):
        failures.append(f"multi-turn prefix cache reuse too low: {t2_cached}/{t2_in}")
    if "289" not in r_t2["text"] or run_id not in r_t2["text"]:
        failures.append(f"multi-turn answer unexpected: {r_t2['text']!r}")
    else:
        print(f"    PASS multi-turn cache hit ({t2_cached}/{t2_in} toks) + exact answer: {r_t2['text'].strip()!r}")

    elapsed = time.monotonic() - t_start
    print(f"\nElapsed: {elapsed:.2f}s")
    if failures:
        print(f"=== Cross-mode equivalence gate FAILED ({len(failures)} failures) ===", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1
    print("=== Cross-mode equivalence gate PASSED (4/4 suites clean) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
