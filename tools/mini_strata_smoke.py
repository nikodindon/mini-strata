#!/usr/bin/env python3
"""Qualify the real API, without running any actual model-requested tools."""
import argparse
import json
import os
import time
from urllib.request import Request, urlopen

MODEL = "ornith-1.5-35b-iq3_xxs"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8080)
    args = p.parse_args()
    base = f"http://127.0.0.1:{args.port}/v1"
    key = os.environ.get("STRATA_API_KEY", "").split(",")[0].strip()
    headers = {"Content-Type": "application/json"}
    if key and key.lower() != "none":
        headers["Authorization"] = f"Bearer {key}"

    def request(path, data=None):
        body = json.dumps(data).encode() if data is not None else None
        return urlopen(Request(base + path, data=body, headers=headers), timeout=600)

    def complete(messages, *, thinking=False, max_tokens=256, **extra):
        payload = {"model": MODEL, "messages": messages, "max_tokens": max_tokens,
                   "temperature": 0, "stream": False,
                   "chat_template_kwargs": {"enable_thinking": thinking}, **extra}
        start = time.monotonic()
        with request("/chat/completions", payload) as f:
            result = json.load(f)
        choice = result["choices"][0]
        message = choice["message"]
        print(f"  {time.monotonic()-start:.2f}s finish={choice.get('finish_reason')} "
              f"content_chars={len(message.get('content') or '')} "
              f"reasoning_chars={len(message.get('reasoning_content') or '')} "
              f"usage={result.get('usage')}", flush=True)
        return message

    def content(message):
        return message.get("content") or ""

    failed = []
    def check(name, ok):
        print(f"{name}: {'PASS' if ok else 'FAIL'}", flush=True)
        if not ok:
            failed.append(name)

    with request("/models") as f:
        ids = [m["id"] for m in json.load(f)["data"]]
    check("MODEL_ID", MODEL in ids)
    if MODEL not in ids:
        return 1
    # Short protocol probes must not consume their token budget in hidden reasoning.
    messages = [{"role": "user", "content": "Remember the code KUMORI-73925. Reply only OK."}]
    first = complete(messages)
    check("NONSTREAM", content(first).strip() == "OK")
    follow = complete(messages + [{"role": "assistant", "content": content(first)},
                                 {"role": "user", "content": "What was the code? Reply only the code."}])
    check("CONTINUATION", "KUMORI-73925" in content(follow))
    other = [{"role": "user", "content": "Reply only with NEBULA-48163."}]
    start = time.monotonic()
    chunks, done, first_token = [], False, None
    with request("/chat/completions", {"model": MODEL, "messages": other, "max_tokens": 128,
                                       "temperature": 0, "stream": True,
                                       "chat_template_kwargs": {"enable_thinking": False}}) as f:
        for line in f:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            for choice in json.loads(data).get("choices", []):
                part = choice.get("delta", {}).get("content")
                if part:
                    if first_token is None:
                        first_token = time.monotonic() - start
                    chunks.append(part)
    answer = "".join(chunks)
    print(f"  TTFT(content)={first_token}s total={time.monotonic()-start:.2f}s")
    check("STREAM_AND_RESET", done and "NEBULA-48163" in answer and "KUMORI-73925" not in answer)
    tool = {"type": "function", "function": {"name": "lookup_code", "description": "Look up code by label",
            "parameters": {"type": "object", "properties": {"label": {"type": "string"}}, "required": ["label"]}}}
    ask = [{"role": "user", "content": "Use the lookup_code tool to retrieve the label ALPHA. Do not guess."}]
    try:
        # Keep reasoning enabled for agentic tool probes, with a larger budget.
        msg = complete(ask, thinking=True, max_tokens=1024, tools=[tool], tool_choice="auto")
        calls = msg.get("tool_calls") or []
        fn = calls[0]["function"] if calls else {}
        arguments = json.loads(fn.get("arguments", "{}"))
        ok = fn.get("name") == "lookup_code" and arguments.get("label") == "ALPHA"
        check("TOOL_CALL", ok)
        if ok:
            final = complete(ask + [msg, {"role": "tool", "tool_call_id": calls[0]["id"],
                                          "content": "SAKURA-92648"}],
                             thinking=True, max_tokens=1024, tools=[tool])
            check("TOOL_RESULT", "SAKURA-92648" in content(final))
    except (ValueError, KeyError, TypeError) as err:
        print(f"Tool response error: {err}")
        check("TOOL_CALL", False)
    print("API QUALIFICATION:", "FAIL " + ", ".join(failed) if failed else "PASS")
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
