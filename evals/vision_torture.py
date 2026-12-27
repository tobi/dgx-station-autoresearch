# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow>=11,<13", "httpx>=0.28,<0.29"]
# ///
"""./scripts/run_test_cycle.sh --command uv run --script evals/vision_torture.py

One sequential client. Exit nonzero on protocol, cache or visual misses;
inspect the per-case scores and HTTP failures in the receipt. No service changes.
"""

import argparse
import base64
import hashlib
import io
import json
import random
import re
import secrets
import time
from pathlib import Path

import httpx
from PIL import Image, ImageDraw, ImageFont

RUN = time.strftime("%Y%m%d-%H%M%S")
OUT = Path("evals/logs") / ("vision-torture-" + RUN)
COLORS = {
    "red": "#ff0000",
    "green": "#00ff00",
    "blue": "#0000ff",
    "yellow": "#ffff00",
    "orange": "#ff8000",
    "purple": "#8000c0",
    "pink": "#ff80bd",
    "cyan": "#00ffff",
    "black": "#000000",
    "white": "#ffffff",
}
QUESTION = (
    "Read only the new cards in this turn, in order. For each, give its five-digit "
    "number and its BACKGROUND color (not the ink). Use one of: "
    + ", ".join(COLORS)
    + ". Reply with exactly one line per card: five digits, a space, then the color. "
    "No labels or punctuation."
)
FORMATS = [
    ("PNG", "1"),
    ("PNG", "L"),
    ("PNG", "I;16"),
    ("PNG", "RGBA"),
    ("GIF", "P"),
    ("JPEG", "CMYK"),
    ("BMP", "RGB"),
    ("WEBP", "RGB"),
    ("JPEG", "RGB"),
    ("PNG", "RGB"),
]


def card(number, color, size=(384, 256), fmt="PNG", mode="RGB"):
    # Center the actual ink bounds (including font bearings), even on wide/tall cards.
    im = Image.new("RGB", size, COLORS[color])
    draw = ImageDraw.Draw(im)
    text = str(number)
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 100)
    x, y, r, b = font.getbbox(text)
    scale = min(0.86 * size[0] / (r - x), 0.58 * size[1] / (b - y))
    font = font.font_variant(size=int(100 * scale))
    x, y, r, b = font.getbbox(text)
    ink = "white" if color in ("blue", "purple", "black") else "black"
    draw.text(
        ((size[0] - x - r) // 2, (size[1] - y - b) // 2), text, font=font, fill=ink
    )
    if mode == "I;16":
        im = im.convert("L").point(lambda p: p * 257, mode="I").convert("I;16")
    elif mode == "1":
        im = im.convert(mode, dither=Image.Dither.NONE)
    else:
        im = im.convert(mode)
    buf = io.BytesIO()
    im.save(buf, fmt)
    data = buf.getvalue()
    meta = {
        "number": number,
        "color": color,
        "size": size,
        "format": fmt,
        "mode": mode,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    url = "data:" + Image.MIME[fmt] + ";base64," + base64.b64encode(data).decode()
    return {"type": "input_image", "image_url": url}, meta


def question(turn, count):
    return f"Turn {turn}. This turn has {count} images. " + QUESTION


def user(batch, turn=1):
    return {
        "role": "user",
        "content": [
            {"type": "input_text", "text": question(turn, len(batch))},
            *(part for part, _ in batch),
        ],
    }


def score(text, batch):
    # A wrong pairing, swapped order, extra answer, or unparseable line is a miss.
    lines = [line.strip().lower() for line in text.splitlines() if line.strip()]
    pairs = [re.fullmatch(r"([0-9]{5})\s+([a-z]+)", line) for line in lines]
    scores = []
    for i, (_, meta) in enumerate(batch):
        pair = pairs[i] if i < len(pairs) else None
        number = bool(pair and pair[1] == str(meta["number"]))
        color = bool(pair and pair[2] == meta["color"])
        scores.append({"number": number, "color": color, "paired": number and color})
    return scores, len(lines) == len(batch) and all(s["paired"] for s in scores)


def headroom(client, quick):
    deadline = time.monotonic() + 60
    while True:
        lines = client.get("/metrics").raise_for_status().text.splitlines()
        stats = {
            k: float(next(s for s in lines if s.startswith(k + "{")).split()[-1])
            for k in [
                "vllm:num_requests_running",
                "vllm:num_requests_waiting",
                "vllm:kv_cache_usage_perc",
                "ds_node0_ram_free_bytes",
                "ds_node1_hbm_free_bytes",
            ]
        }
        # Existing server uses preallocated vision scratch and Grace RAM, no new GPU context.
        if not (
            stats["vllm:num_requests_waiting"]
            or stats["vllm:num_requests_running"] > 3
            or stats["vllm:kv_cache_usage_perc"] > 0.7
            or stats["ds_node0_ram_free_bytes"] < (8 if quick else 12) * 2**30
        ):
            return stats
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Insufficient live headroom: {stats}")
        time.sleep(2)


def run(client, seed, quick):
    path = OUT / "requests.jsonl"
    prior = (
        [json.loads(line) for line in path.read_text().splitlines()]
        if path.exists()
        else []
    )
    # An explicit resume may retry unanswered transport attempts, never substitute
    # an expected answer. Keep all attempts in the receipt and fail the reliability gate.
    failed_attempts = [r for r in prior if r.get("http") is None and r.get("error")]
    prior = [r for r in prior if r not in failed_attempts]
    rows = []
    checks = {"no_transport_errors": not failed_attempts}
    start = time.monotonic()
    rng = random.Random(seed)
    numbers = iter(rng.sample(range(10000, 100000), 85))
    (OUT / "run.json").write_text(json.dumps({"seed": seed, "quick": quick}))
    headroom(client, quick)

    def ask(name, inputs, batch, salt, n_images):
        expected = "\n".join(f"{m['number']} {m['color']}" for _, m in batch)
        req = client.build_request(
            "POST",
            "/v1/responses",
            json={
                "model": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
                "input": inputs,
                "temperature": 0,
                "reasoning": {"effort": "none"},
                "max_output_tokens": 64,
                "stream": False,
                "cache_salt": RUN + "-" + salt,
            },
        )
        if len(req.content) > 64 * 2**20:
            raise ValueError("Body exceeds server limit")
        if len(rows) < len(prior):
            row = prior[len(rows)]
            if not (
                row.get("valid")
                and row["name"] == name
                and row["expected"] == expected
                and row["request_sha256"] == hashlib.sha256(req.content).hexdigest()
            ):
                raise RuntimeError(
                    "Cannot resume: invalid response or different request"
                )
            rows.append(row)
            return row
        row = {
            "request_sha256": hashlib.sha256(req.content).hexdigest(),
            "name": name,
            "time": time.time(),
            "images": n_images,
            "salt": salt,
            "added": [m for _, m in batch],
            "expected": expected,
            "request_bytes": len(req.content),
            "resources": headroom(client, quick),
            "correct": False,
            "reply": None,
        }
        t = time.monotonic()
        try:
            res = client.send(req)
            row.update(seconds=time.monotonic() - t, http=res.status_code)
            if res.is_success:
                obj = res.json()
                text = "".join(
                    p["text"]
                    for o in obj.get("output", [])
                    if o["type"] == "message"
                    for p in o["content"]
                    if p["type"] == "output_text"
                )
                row.update(
                    id=obj.get("id"),
                    status=obj.get("status"),
                    usage=obj.get("usage", {}),
                    reply=text,
                )
                row["valid"] = (
                    res.status_code == 200
                    and obj.get("status") == "completed"
                    and not obj.get("error")
                    and bool(text.strip())
                    and obj.get("usage", {}).get("input_tokens", 0) > 0
                )
                row["scores"], matched = score(text, batch)
                row["correct"] = row["valid"] and (not batch or matched)
                if obj.get("error"):
                    row["error"] = str(obj["error"])[:300]
            else:
                row["error"] = res.text[:300]
        except httpx.HTTPError as exc:
            row.update(seconds=time.monotonic() - t, error=str(exc))
            raise  # no overlapping retries on timeout
        finally:
            rows.append(row)
            with (OUT / "requests.jsonl").open("a") as f:
                print(json.dumps(row), file=f)
            print(
                name,
                n_images,
                row.get("http"),
                expected,
                repr(row["reply"]),
                row.get("error", ""),
                flush=True,
            )
        return row

    def tokens(row):
        return row.get("usage", {}).get("input_tokens", 0)

    def cached(row):
        return (
            row.get("usage", {})
            .get("input_tokens_details", {})
            .get("cached_tokens", -1)
        )

    # No-image prompt bounds the text tokens that can safely match before the first image.
    plain = {
        "role": "user",
        "content": [{"type": "input_text", "text": question(1, 1)}],
    }
    text = ask("text-only", [plain], [], "text", 0)
    for i, color in enumerate(rng.sample(list(COLORS)[:8], 3)):
        batch = [card(next(numbers), color)]
        warm = ask(f"swap-{i}", [user(batch)], batch, "swap", 1)
        repeat = ask(f"repeat-{i}", [user(batch)], batch, "swap", 1)
        checks[f"repeat-{i}"] = (
            cached(repeat) >= tokens(warm) - 2 > 100
            and repeat["reply"] == warm["reply"]
        )
        cold = ask(f"cold-{i}", [user(batch)], batch, f"cold-{i}", 1)
        checks[f"cold-{i}"] = cached(cold) == 0
        checks[f"swap-{i}"] = (
            tokens(warm) == tokens(cold) > tokens(text) + 100
            and 0 <= cached(warm) <= tokens(text)
            and warm["reply"] == cold["reply"]
        )
    batch = [card(next(numbers), color) for color in rng.sample(list(COLORS)[:8], 2)]
    label = {"type": "input_text", "text": "Captured frames in order:"}
    tool = [
        {"role": "user", "content": "Call get_images. " + question(1, len(batch))},
        {
            "type": "function_call",
            "name": "get_images",
            "call_id": "call_1",
            "arguments": "{}",
        },
        {"type": "function_call_output", "call_id": "call_1", "output": [label]},
    ]
    baseline = ask("tool-text-only", tool, [], "tool-text", 0)
    tool[-1]["output"].extend(p for p, _ in batch)
    result = ask("tool-output", tool, batch, "tool", 2)
    direct = ask("direct-control", [user(batch)], batch, "direct", 2)
    # Allow for text separators and grid rounding on the two cards.
    checks["tool-image-spans"] = (
        tokens(result) - tokens(baseline) >= 360 and tokens(direct) >= 360
    )
    history = []
    count = 0
    for turn in range(1, 7 if quick else 33):
        batch = []
        for j in range(1 + (turn - 1) // (3 if quick else 8)):
            fmt, mode = FORMATS[(count + j) % len(FORMATS)]
            size = rng.choice([(320, 240), (384, 256), (512, 384), (448, 448)])
            if j == 0 and turn in (1, 8, 16, 24, 32):
                size = {
                    1: (384, 256),
                    8: (4096, 512),
                    16: (1024, 4096),
                    24: (3840, 2160),
                    32: (8192, 8192),
                }[turn]
                fmt, mode = "PNG", "RGB"
            if turn == 32 and j == 1:
                size, fmt, mode = (3600, 3600), "BMP", "RGB"
            color = rng.choice(
                ["white", "black"] if mode in ("1", "L", "I;16") else list(COLORS)[:8]
            )
            batch.append(card(next(numbers), color, size, fmt, mode))
        count += len(batch)
        history.append(user(batch, turn))
        answer = ask(f"replay-{turn:02}", history, batch, "replay", count)
        if turn in (6, 16):
            cold = ask(f"history-cold-{turn}", history, batch, f"history-{turn}", count)
            latest = ask(
                f"latest-only-{turn}", history[-1:], batch, f"latest-{turn}", len(batch)
            )
            checks[f"history-{turn}"] = (
                cached(cold) == cached(latest) == 0
                and tokens(answer) == tokens(cold)
                and answer["reply"] == cold["reply"]
            )
        if not answer.get("valid"):
            raise RuntimeError("No assistant text to replay; see receipt")
        history.append({"role": "assistant", "content": answer["reply"]})
    elapsed = time.time() - prior[0]["time"] if prior else time.monotonic() - start
    total_out = sum(r.get("usage", {}).get("output_tokens", 0) for r in rows)
    visual = [r for r in rows if r["added"]]
    replay = [r for r in rows if r["name"].startswith("replay-")]
    summary = {
        "seed": seed,
        "quick": quick,
        "transport_errors": [r["name"] for r in failed_attempts],
        "visual_cases": len(visual),
        "visual_correct": sum(r["correct"] for r in visual),
        "replay_cards": sum(len(r["added"]) for r in replay),
        "replay_hits": {
            field: sum(s[field] for r in replay if r.get("valid") for s in r["scores"])
            for field in ["number", "color", "paired"]
        },
        "elapsed_s": elapsed,
        "output_tokens": total_out,
        "aggregate_tokens_s": total_out / elapsed,
        "checks": checks,
        "cases": len(rows),
        "correct": sum(r["correct"] for r in rows),
        "misses": [r["name"] for r in rows if not r["correct"]],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)
    return int(bool(summary["misses"]) or not all(checks.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Six replay turns plus cache and tool checks, no huge images",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=secrets.randbits(48),
        help="Reproduce the numbers and colors in run.json",
    )
    parser.add_argument(
        "--resume",
        help="Resume an interrupted run by timestamp; replay recorded assistant text, verify request hashes",
    )
    args = parser.parse_args()
    if args.resume:
        if not re.fullmatch(r"[0-9]{8}-[0-9]{6}", args.resume):
            parser.error("expected YYYYMMDD-HHMMSS")
        RUN = args.resume
        OUT = Path("evals/logs") / ("vision-torture-" + RUN)
        if (OUT / "summary.json").exists():
            parser.error("run already complete")
        saved = json.loads((OUT / "run.json").read_text())
        args.seed, args.quick = saved["seed"], saved["quick"]
    else:
        OUT.mkdir(parents=True)
    print(OUT, flush=True)
    with httpx.Client(
        base_url="http://127.0.0.1:8002", trust_env=False, timeout=150
    ) as c:
        raise SystemExit(run(c, args.seed, args.quick))
