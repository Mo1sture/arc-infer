#!/usr/bin/env python3
"""Pass-2 structured-output probe: corrected cells + interaction findings.

Fixes pass-1 probe artifacts:
  - GBNF rules require '::=' in the pinned tree (llama-grammar.cpp:748), not ':'
  - /v1/completions json_schema field must be a JSON OBJECT, not a string
  - reasoning template swallows budget: disable via reasoning_effort=none
Adds:
  - T12 enum literal choices via schema
  - T13 streaming tool-call deltas
  - T14 unanchored/invalid regex pattern behavior (warning vs error)
  - T15 tool_choice as forced-function object
"""
import json
import re
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path

BASE = "http://127.0.0.1:8099"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("evidence2")
OUT.mkdir(parents=True, exist_ok=True)
RESULTS = []


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def post(path, body, timeout=240):
    data = json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data,
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()
    except Exception as e:  # noqa: BLE001
        return -1, f"{type(e).__name__}: {e}"


def cell(name, verdict, detail, req_body=None, resp_status=None, resp_body=None):
    rec = {"cell": name, "verdict": verdict, "detail": detail, "request": req_body,
           "response_status": resp_status,
           "response_body": (resp_body[:4000] if isinstance(resp_body, str) else resp_body),
           "utc": time.strftime("%FT%TZ", time.gmtime())}
    RESULTS.append(rec)
    (OUT / f"{name}.json").write_text(json.dumps(rec, indent=2))
    log(f"{name}: {verdict} — {detail[:200]}")


WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {"type": "object",
                       "properties": {"city": {"type": "string"}},
                       "required": ["city"]},
    },
}

# reasoning-off kwarg for this template family (server-common.cpp:1655-1666)
NO_THINK = {"reasoning_effort": "none"}


def main():
    # ---- T4b: GBNF literal choices with correct ::= syntax, reasoning ON ----
    g = 'root ::= "yes" | "no"'
    body = {"messages": [{"role": "user", "content": "Is the sky blue? Answer with exactly one word."}],
            "n_predict": 48, "grammar": g}
    st, txt = post("/v1/chat/completions", body)
    detail, ok = "", False
    try:
        j = json.loads(txt)
        m = j["choices"][0]["message"]
        content, reasoning = m.get("content", ""), m.get("reasoning_content", "")
        combined = (content + reasoning).strip().lower()
        ok = combined.startswith("yes") or combined.startswith("no")
        detail = (f"status={st} content={content[:80]!r} reasoning={reasoning[:80]!r} "
                  f"grammar_obeyed={ok} finish={j['choices'][0].get('finish_reason')} "
                  f"NOTE: output channel (content vs reasoning_content) recorded")
    except Exception as e:  # noqa: BLE001
        detail = f"status={st} parse-fail {e} body={txt[:200]!r}"
    cell("T4b_grammar_coloncoloneq", "PASS" if ok else "FAIL", detail, body, st, txt)

    # ---- T4c: same grammar, reasoning OFF ----
    body = dict(body)
    body.update(NO_THINK)
    st, txt = post("/v1/chat/completions", body)
    detail, ok = "", False
    try:
        j = json.loads(txt)
        m = j["choices"][0]["message"]
        content = m.get("content", "").strip().lower()
        ok = content.startswith("yes") or content.startswith("no")
        detail = f"status={st} content={content[:80]!r} in_choices={ok} reasoning={m.get('reasoning_content','')[:60]!r}"
    except Exception as e:  # noqa: BLE001
        detail = f"status={st} parse-fail {e} body={txt[:200]!r}"
    cell("T4c_grammar_no_think", "PASS" if ok else "FAIL", detail, body, st, txt)

    # ---- T9b: regex pattern with reasoning OFF, bigger budget ----
    schema9 = {"type": "object",
               "properties": {"code": {"type": "string", "pattern": "^[A-Z]{3}$"}},
               "required": ["code"], "additionalProperties": False}
    body = {"messages": [{"role": "user",
                          "content": "Invent a 3-letter uppercase airport-style code. Reply with JSON only."}],
            "response_format": {"type": "json_schema", "json_schema": {"schema": schema9, "strict": True}},
            "n_predict": 256}
    body.update(NO_THINK)
    st, txt = post("/v1/chat/completions", body)
    ok, detail = False, ""
    try:
        j = json.loads(txt)
        content = j["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        m2 = re.fullmatch(r"[A-Z]{3}", str(parsed.get("code", "")))
        ok = bool(m2)
        detail = f"status={st} code={parsed.get('code')!r} matches=***"
    except Exception as e:  # noqa: BLE001
        detail = f"status={st} parse-fail {e} body={txt[:300]!r}"
    cell("T9b_regex_pattern_no_think", "PASS" if ok else "FAIL", detail, body, st, txt)

    # ---- T9c: UNANCHORED pattern (converter requires ^...$; expect warning + any string) ----
    schema_c = {"type": "object",
                "properties": {"code": {"type": "string", "pattern": "ABC"}},
                "required": ["code"]}
    body = {"messages": [{"role": "user", "content": "Reply with JSON: {\"code\": \"...\"}"}],
            "response_format": {"type": "json_schema", "json_schema": {"schema": schema_c}},
            "n_predict": 128}
    body.update(NO_THINK)
    st, txt = post("/v1/chat/completions", body)
    ok, detail = None, ""
    try:
        j = json.loads(txt)
        content = j["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        ok = isinstance(parsed, dict) and "code" in parsed
        detail = (f"status={st} unanchored_pattern_accepted_as_any_string={ok} "
                  f"code={parsed.get('code')!r} (server.log should show conversion WARNING)")
    except Exception as e:  # noqa: BLE001
        detail = f"status={st} parse-fail {e} body={txt[:300]!r}"
    cell("T9c_unanchored_pattern", "RECORDED", detail or "see FAIL", body, st, txt)

    # ---- T9d: INVALID regex (unbalanced paren -> conversion error) ----
    schema_d = {"type": "object",
                "properties": {"code": {"type": "string", "pattern": "^(ABC$"}},
                "required": ["code"]}
    body = {"messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "json_schema", "json_schema": {"schema": schema_d}},
            "n_predict": 16}
    body.update(NO_THINK)
    st, txt = post("/v1/chat/completions", body)
    cell("T9d_invalid_pattern", "RECORDED", f"status={st} body={txt[:400]!r}", body, st, txt)

    # ---- T10b: tool_choice required, reasoning OFF, bigger budget ----
    body = {"messages": [{"role": "user", "content": "Hello!"}],
            "tools": [WEATHER_TOOL], "tool_choice": "required", "n_predict": 256}
    body.update(NO_THINK)
    st, txt = post("/v1/chat/completions", body)
    ok, detail = False, ""
    try:
        j = json.loads(txt)
        m = j["choices"][0]["message"]
        tcs = m.get("tool_calls")
        ok = bool(tcs) and tcs[0].get("function", {}).get("name") == "get_weather"
        detail = (f"status={st} forced={ok} finish={j['choices'][0].get('finish_reason')} "
                  f"tc={tcs[0].get('function') if tcs else None} content={m.get('content','')[:100]!r}")
    except Exception as e:  # noqa: BLE001
        detail = f"status={st} parse-fail {e} body={txt[:300]!r}"
    cell("T10b_tool_choice_required_no_think", "PASS" if ok else "FAIL", detail, body, st, txt)

    # ---- T15: tool_choice as forced-function object ----
    body = {"messages": [{"role": "user", "content": "What is the weather in Paris?"}],
            "tools": [WEATHER_TOOL, {
                "type": "function",
                "function": {"name": "get_time", "description": "Get current time.",
                             "parameters": {"type": "object", "properties": {}}}}],
            "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
            "n_predict": 256}
    body.update(NO_THINK)
    st, txt = post("/v1/chat/completions", body)
    ok, detail = False, ""
    try:
        j = json.loads(txt)
        m = j["choices"][0]["message"]
        tcs = m.get("tool_calls")
        ok = bool(tcs) and tcs[0].get("function", {}).get("name") == "get_weather"
        args = json.loads(tcs[0]["function"]["arguments"]) if tcs else None
        detail = f"status={st} forced_name_ok={ok} args={args} finish={j['choices'][0].get('finish_reason')}"
    except Exception as e:  # noqa: BLE001
        detail = f"status={st} parse-fail {e} body={txt[:300]!r}"
    cell("T15_tool_choice_object", "PASS" if ok else "FAIL", detail, body, st, txt)

    # ---- T11b: /v1/completions json_schema as OBJECT (pass-1 sent a string) ----
    body = {"prompt": "The capital of France is", "n_predict": 64,
            "json_schema": {"type": "object",
                            "properties": {"country": {"type": "string"}},
                            "required": ["country"]}}
    st, txt = post("/v1/completions", body)
    ok, detail = False, ""
    try:
        j = json.loads(txt)
        content = j["choices"][0]["text"]
        parsed = json.loads(content)
        ok = isinstance(parsed, dict) and "country" in parsed
        detail = f"status={st} content={content[:200]!r} parsed={parsed}"
    except Exception as e:  # noqa: BLE001
        detail = f"status={st} parse-fail {e} body={txt[:300]!r}"
    cell("T11b_completions_json_schema_object", "PASS" if ok else "FAIL", detail, body, st, txt)

    # ---- T12: enum literal choices via schema ----
    schema12 = {"type": "object",
                "properties": {"mood": {"type": "string", "enum": ["happy", "sad"]}},
                "required": ["mood"], "additionalProperties": False}
    body = {"messages": [{"role": "user", "content": "How are you? Answer in JSON."}],
            "response_format": {"type": "json_schema", "json_schema": {"schema": schema12, "strict": True}},
            "n_predict": 128}
    body.update(NO_THINK)
    st, txt = post("/v1/chat/completions", body)
    ok, detail = False, ""
    try:
        j = json.loads(txt)
        content = j["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        ok = parsed.get("mood") in ("happy", "sad")
        detail = f"status={st} mood={parsed.get('mood')!r} in_enum={ok}"
    except Exception as e:  # noqa: BLE001
        detail = f"status={st} parse-fail {e} body={txt[:300]!r}"
    cell("T12_enum_literal_choices", "PASS" if ok else "FAIL", detail, body, st, txt)

    # ---- T13: streaming tool-call deltas ----
    body = {"messages": [{"role": "user", "content": "What is the weather in Paris right now? Use the tool."}],
            "tools": [WEATHER_TOOL], "tool_choice": "auto", "stream": True, "n_predict": 256}
    body.update(NO_THINK)
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=240) as r:
            raw, st_s = r.read().decode(), r.status
    except urllib.error.HTTPError as e:
        raw, st_s = e.read().decode(), e.code
    except Exception as e:  # noqa: BLE001
        raw, st_s = f"{type(e).__name__}: {e}", -1
    ok, detail = False, ""
    try:
        arg_fragments, names, ids, chunks = [], [], [], 0
        for line in raw.splitlines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                continue
            chunks += 1
            d = json.loads(payload)
            for ch in d.get("choices", []):
                delta = ch.get("delta", {})
                for tc in delta.get("tool_calls", []) or []:
                    if tc.get("id"):
                        ids.append(tc["id"])
                    fn = tc.get("function", {})
                    if fn.get("name"):
                        names.append(fn["name"])
                    if fn.get("arguments"):
                        arg_fragments.append(fn["arguments"])
        joined_args = "".join(arg_fragments)
        parsed_args = json.loads(joined_args) if joined_args else None
        ok = bool(names) and names[0] == "get_weather" and isinstance(parsed_args, dict) and "city" in parsed_args
        detail = (f"status={st_s} sse_chunks={chunks} done={'[DONE]' in raw} names={names} "
                  f"ids={ids[:1]} arg_fragments={len(arg_fragments)} joined_args={joined_args[:120]!r} "
                  f"args_parse={parsed_args}")
    except Exception as e:  # noqa: BLE001
        detail = f"status={st_s} parse-fail {e} raw_head={raw[:300]!r}"
    (OUT / "T13_stream_raw.sse").write_text(raw)
    cell("T13_stream_tool_deltas", "PASS" if ok else "FAIL", detail, body, st_s, raw[:4000])

    summary = {"probe_utc": time.strftime("%FT%TZ", time.gmtime()), "base": BASE,
               "cells": {r["cell"]: r["verdict"] for r in RESULTS},
               "n_pass": sum(1 for r in RESULTS if r["verdict"] == "PASS"),
               "n_fail": sum(1 for r in RESULTS if r["verdict"] == "FAIL"),
               "n_recorded": sum(1 for r in RESULTS if r["verdict"] == "RECORDED")}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    log(f"DONE {summary}")


if __name__ == "__main__":
    main()
