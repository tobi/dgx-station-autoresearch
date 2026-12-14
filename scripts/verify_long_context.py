#!/usr/bin/env python3
"""Real-weight long-context multi-depth retrieval & prefix-reuse verification.

Tests the live GB300 server at arbitrary target context lengths (default 505,000
tokens, above the 500,000-token non-negotiable per-request floor) by:
  1. Calibrating exact tokens/record against the live tokenizer (~50 ms).
  2. Building a high-entropy deterministic haystack of >= target_tokens.
  3. Embedding three distinct 6-digit passcodes at 10% (early), 50% (middle),
     and 90% (late) depth to verify YaRN RoPE, Lightning Indexer, compressed MLA,
     and HBM3e <-> Grace UVA demand-paged KV across the full sequence.
  4. Asserting exact input_tokens >= target_tokens (zero silent truncation) and
     verbatim retrieval of all 3 passcodes.
  5. Optionally sending a warm follow-up over the same haystack to verify
     long-context prefix-cache reuse (cached_tokens >= 90% of input_tokens).

Run through ./scripts/run_test_cycle.sh so execution stays strictly <=300s.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
import uuid
from typing import Any

TOPICS = (
    "telemetry", "scheduler", "compiler", "storage", "network", "allocator",
    "indexer", "router", "kernel", "cache", "pipeline", "transport",
    "verifier", "parser", "runtime", "profiler",
)
REGIONS = ("us-east", "us-west", "eu-central", "ap-north", "ca-central", "uk-south")
STATES = ("nominal", "drained", "queued", "flushed", "verified", "synced", "sealed")


def make_record(i: int, salt: str) -> str:
    h = (i * 2654435761 + 0x9E3779B9) & 0xFFFFFFFF
    t = TOPICS[h % len(TOPICS)]
    r = REGIONS[(h >> 5) % len(REGIONS)]
    s = STATES[(h >> 9) % len(STATES)]
    v1 = (h >> 13) % 9973
    v2 = ((h * 40503) >> 16) % 99991
    return (
        f"Log {salt}-{i:06d}: subsystem={t} cluster={r} state={s} "
        f"latency={v1}us sequence={v2} digest={h:08x}\n"
    )


def stream_response(
    base_url: str,
    model: str,
    prompt: str,
    *,
    max_output_tokens: int = 96,
    timeout: float = 260.0,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "instructions": "Extract the exact requested passcodes from the log. Reply concisely.",
        "input": prompt,
        "temperature": 0.0,
        "max_output_tokens": max_output_tokens,
        "reasoning": {"effort": "none"},
        "stream": True,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/responses",
        data=data,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    t0 = time.monotonic()
    first_tok_t: float | None = None
    chunks: list[str] = []
    completed: dict[str, Any] | None = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            ev = json.loads(body)
            et = ev.get("type", "")
            if et == "response.output_text.delta":
                if first_tok_t is None:
                    first_tok_t = time.monotonic()
                chunks.append(ev.get("delta", ""))
            elif et == "response.completed":
                completed = ev.get("response", {})
    t_end = time.monotonic()
    if completed is None:
        raise RuntimeError("SSE stream terminated without response.completed")
    usage = completed.get("usage") or {}
    details = usage.get("input_tokens_details") or {}
    ttft = (first_tok_t - t0) if first_tok_t is not None else (t_end - t0)
    gen_time = (t_end - first_tok_t) if first_tok_t is not None else 0.0
    return {
        "text": "".join(chunks),
        "input_tokens": int(usage.get("input_tokens", 0)),
        "output_tokens": int(usage.get("output_tokens", 0)),
        "cached_tokens": int(details.get("cached_tokens", 0) or 0),
        "ttft_s": ttft,
        "total_s": t_end - t0,
        "gen_s": gen_time,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Long-context multi-depth needle retrieval gate")
    ap.add_argument("--url", default="http://127.0.0.1:8002", help="Base server URL")
    ap.add_argument("--model", default="current", help="Model ID")
    ap.add_argument("--target-tokens", type=int, default=505000, help="Minimum input_tokens target (default: 505000)")
    ap.add_argument("--no-warm-followup", action="store_true", help="Skip warm prefix-reuse follow-up")
    args = ap.parse_args()

    t_overall = time.monotonic()
    salt = uuid.uuid4().hex[:6]

    with urllib.request.urlopen(f"{args.url.rstrip('/')}/health", timeout=10) as h:
        health = json.loads(h.read().decode("utf-8"))
    print(
        f"=== Long-context retrieval gate (target>={args.target_tokens} toks, salt={salt}, "
        f"engine={health.get('engine_mode')}, node0_free={health.get('flight', {}).get('node0_ram_free_gib')} GiB) ==="
    )

    # 1. Calibrate exact tokens/record on live tokenizer
    cal_n = 100
    cal_prompt = "".join(make_record(i, salt) for i in range(cal_n)) + "\nReply OK."
    cal_res = stream_response(args.url, args.model, cal_prompt, max_output_tokens=4, timeout=60.0)
    toks_per_rec = max(1.0, (cal_res["input_tokens"] - 40) / cal_n)
    # Add 2.5% safety margin so input_tokens strictly exceeds target_tokens
    n_records = max(30, int((args.target_tokens * 1.025) / toks_per_rec))
    print(f"[cal] {cal_n} records -> {cal_res['input_tokens']} toks (~{toks_per_rec:.2f} toks/rec) => generating {n_records} records")

    # 2. Construct deterministic haystack with 3 passcodes at 10%, 50%, 90% depth
    # Deterministic unique 6-digit passcodes derived from salt
    seed_int = int(salt, 16)
    code_early = 100000 + ((seed_int * 7919 + 131) % 899999)
    code_mid = 100000 + ((seed_int * 104729 + 419) % 899999)
    code_late = 100000 + ((seed_int * 224737 + 911) % 899999)

    pos_early = max(1, int(n_records * 0.10))
    pos_mid = max(pos_early + 1, int(n_records * 0.50))
    pos_late = max(pos_mid + 1, int(n_records * 0.90))

    needle_early = f"\n>>> CRITICAL AUDIT RECORD EARLY ({salt}): The ALPHA_PASSCODE is {code_early}. <<<\n"
    needle_mid = f"\n>>> CRITICAL AUDIT RECORD MIDDLE ({salt}): The BETA_PASSCODE is {code_mid}. <<<\n"
    needle_late = f"\n>>> CRITICAL AUDIT RECORD LATE ({salt}): The GAMMA_PASSCODE is {code_late}. <<<\n"

    parts: list[str] = [f"Begin audit log {salt}:\n"]
    for i in range(n_records):
        if i == pos_early:
            parts.append(needle_early)
        elif i == pos_mid:
            parts.append(needle_mid)
        elif i == pos_late:
            parts.append(needle_late)
        parts.append(make_record(i, salt))
    haystack = "".join(parts)

    prompt_cold = (
        haystack
        + f"\nEnd audit log {salt}.\n"
        + "List the three critical passcodes from the audit log in the exact format:\n"
        + "ALPHA=<6 digits>\nBETA=<6 digits>\nGAMMA=<6 digits>\n"
    )

    print(
        f"[cold] Sending prompt ({len(prompt_cold) / 1e6:.2f} MB) with needles at "
        f"10% ({code_early}), 50% ({code_mid}), 90% ({code_late})..."
    )
    res_cold = stream_response(args.url, args.model, prompt_cold, max_output_tokens=64, timeout=260.0)
    prefill_tps = res_cold["input_tokens"] / max(res_cold["ttft_s"], 1e-6)
    print(
        f"[cold] Done: input_tokens={res_cold['input_tokens']}, cached={res_cold['cached_tokens']}, "
        f"out_tokens={res_cold['output_tokens']}, TTFT={res_cold['ttft_s']:.2f}s "
        f"({prefill_tps:.0f} tok/s), total={res_cold['total_s']:.2f}s"
    )
    print(f"[cold] Response: {res_cold['text'].strip()!r}")

    failures: list[str] = []
    if res_cold["input_tokens"] < args.target_tokens:
        failures.append(f"input_tokens {res_cold['input_tokens']} < target {args.target_tokens} (possible truncation or calibration underflow)")

    found_nums = set(re.findall(r"\b\d{6}\b", res_cold["text"]))
    for label, code in [("EARLY (10%)", code_early), ("MIDDLE (50%)", code_mid), ("LATE (90%)", code_late)]:
        ok = str(code) in found_nums
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}: expected={code}")
        if not ok:
            failures.append(f"missed {label} needle {code} in response {res_cold['text']!r}")

    # 3. Optional warm prefix-reuse follow-up over the exact same >=500k haystack
    if not args.no_warm_followup and not failures:
        prompt_warm = (
            haystack
            + f"\nEnd audit log {salt}.\n"
            + "Repeat the three passcodes in reverse order: GAMMA=<6 digits>, BETA=<6 digits>, ALPHA=<6 digits>."
        )
        res_warm = stream_response(args.url, args.model, prompt_warm, max_output_tokens=64, timeout=120.0)
        reuse_pct = 100.0 * res_warm["cached_tokens"] / max(res_warm["input_tokens"], 1)
        print(
            f"[warm] Done: input_tokens={res_warm['input_tokens']}, cached={res_warm['cached_tokens']} "
            f"({reuse_pct:.1f}%), TTFT={res_warm['ttft_s']:.2f}s, resp={res_warm['text'].strip()!r}"
        )
        warm_nums = set(re.findall(r"\b\d{6}\b", res_warm["text"]))
        if reuse_pct < 90.0:
            failures.append(f"warm long-context prefix reuse too low: {reuse_pct:.1f}% ({res_warm['cached_tokens']}/{res_warm['input_tokens']})")
        for label, code in [("WARM EARLY", code_early), ("WARM MIDDLE", code_mid), ("WARM LATE", code_late)]:
            if str(code) not in warm_nums:
                failures.append(f"warm follow-up missed {label} needle {code} in {res_warm['text']!r}")

    elapsed = time.monotonic() - t_overall
    print(f"\nElapsed: {elapsed:.2f}s")
    if failures:
        print(f"=== Long-context retrieval gate FAILED ({len(failures)} failures) ===", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1
    print(f"=== Long-context retrieval gate PASSED (input_tokens={res_cold['input_tokens']}, 3/3 depths exact) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
