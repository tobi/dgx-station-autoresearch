# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow>=11,<13", "httpx>=0.28,<0.29"]
# ///
"""Live, sequential Responses regression. Records calls only, never executes a tool.

./scripts/run_test_cycle.sh --command uv run --script evals/additional_tools.py
"""

import base64
import io
import json
import time
import uuid
from pathlib import Path

import httpx
from PIL import Image


def declaration(name, purpose, key):
    return {
        "type": "additional_tools",
        "role": "developer",
        "tools": [
            {
                "type": "function",
                "name": name,
                "description": purpose,
                "parameters": {
                    "type": "object",
                    "properties": {key: {"type": "string"}},
                    "required": [key],
                    "additionalProperties": False,
                },
            }
        ],
    }


def main(client):
    out = Path("evals/logs") / time.strftime("additional-tools-%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    print(out, flush=True)
    card = client.get("/v1/models/current").raise_for_status().json()
    compat = card["compat"]
    assert (
        compat["supportsAdditionalTools"] and compat["supportsMidConvoSystemMessages"]
    )
    assert not compat["supportsToolSearch"]
    assert "image" in card["input"]
    history = [
        {
            "role": "developer",
            "content": "Always use exactly one matching tool. Do not answer in prose. Use the latest schema for each tool.",
        }
    ]
    salt = uuid.uuid4().hex
    cached = []
    passed = []
    for i, (update, prompt, expected, args) in enumerate(
        [
            (
                declaration("shelf_lookup", "Look up a book by title.", "title"),
                "Find the book named Aurora.",
                "shelf_lookup",
                {"title": "Aurora"},
            ),
            (
                declaration(
                    "rail_lookup", "Look up a train by its station code.", "station"
                ),
                "Find trains at station code LAX.",
                "rail_lookup",
                {"station": "LAX"},
            ),
            (None, "Find the book named Zephyr.", "shelf_lookup", {"title": "Zephyr"}),
            (
                declaration(
                    "shelf_lookup",
                    "Look up a book using its inventory code only.",
                    "inventory_code",
                ),
                "Find the book with inventory code BK932.",
                "shelf_lookup",
                {"inventory_code": "BK932"},
            ),
        ]
    ):
        if update:
            if i:
                history.append(
                    {
                        "role": "developer",
                        "content": "This is an incremental tools update. Previously declared tools remain available unless explicitly marked unavailable. A tool declared again here is available again, and its latest definition replaces the earlier one.",
                    }
                )
            history.append(update)
        history.append({"role": "user", "content": prompt})
        payload = {
            "model": "current",
            "input": history,
            "stream": False,
            "temperature": 0,
            "max_output_tokens": 128,
            "reasoning": {"effort": "none"},
            "cache_salt": salt,
        }
        response = client.post("/v1/responses", json=payload)
        obj = response.json()
        calls = [
            item for item in obj.get("output", []) if item["type"] == "function_call"
        ]
        (out / f"{i}.json").write_text(
            json.dumps({"request": payload, "response": obj}, indent=2)
        )
        response.raise_for_status()
        assert len(calls) == 1, obj
        call = calls[0]
        cached.append(obj["usage"]["input_tokens_details"]["cached_tokens"])
        ok = (
            obj["status"] == "completed"
            and call["name"] == expected
            and json.loads(call["arguments"]) == args
        )
        print(i, call["name"], call["arguments"], cached[-1], ok, flush=True)
        passed.append(ok)
        history.extend(
            [
                call,
                {
                    "type": "function_call_output",
                    "call_id": call["call_id"],
                    "output": "Synthetic result: found.",
                },
            ]
        )
    initial = declaration(
        "record_color", "Record the background as a lowercase English color.", "color"
    )
    conflict = {
        **payload,
        "tools": initial["tools"],
        "input": [initial, {"role": "user", "content": "test"}],
    }
    assert client.post("/v1/responses", json=conflict).status_code == 400
    buf = io.BytesIO()
    Image.new("RGB", (256, 256), "blue").save(buf, format="PNG")
    history[-1]["output"] = [
        {
            "type": "input_image",
            "image_url": "data:image/png;base64,"
            + base64.b64encode(buf.getvalue()).decode(),
        }
    ]
    history.extend(
        [
            initial,
            {
                "role": "user",
                "content": "Record the background color of the image from the most recent inventory lookup.",
            },
        ]
    )
    obj = client.post("/v1/responses", json=payload).raise_for_status().json()
    (out / "4.json").write_text(
        json.dumps({"request": payload, "response": obj}, indent=2)
    )
    (call,) = [item for item in obj["output"] if item["type"] == "function_call"]
    print(4, call["name"], call["arguments"], flush=True)
    assert call["name"] == "record_color" and json.loads(call["arguments"]) == {
        "color": "blue"
    }
    assert all(passed), passed
    assert cached[0] == 0 and all(n > 0 for n in cached[1:]), cached


if __name__ == "__main__":
    with httpx.Client(
        base_url="http://127.0.0.1:8002", timeout=90, trust_env=False
    ) as c:
        main(c)
