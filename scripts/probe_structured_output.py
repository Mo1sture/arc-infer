#!/usr/bin/env python3
"""Bounded structured-output parity probe (Phase 2 item #4).

Serves against a running llama-server (UD model, MTP OFF) and exercises the
structured-output / tool-call surface with real requests. Every cell records
request + response evidence under evidence/. Cells:

  T1  json_schema valid (response_format)      -> output parses + obeys schema
  T2  json_object (response_format)            -> output is valid JSON
  T3  invalid schema (response_format)         -> recorded error behavior
  T4  GBNF grammar literal choices             -> output in {yes,no}
  T5  invalid GBNF grammar                     -> recorded error behavior
  T6  tools request (tool_choice auto)         -> parseable tool_calls
  T7  streaming + json_schema (SSE)            -> concatenated content parses
  T8a tools + grammar conflict                 -> recorded error behavior
  T8b tools + json_schema conflict             -> recorded error behavior
  T9  regex via schema "pattern"               -> output matches ^[A-Z]{3}$
  T10 tool_choice required                     -> forced tool call
  T11 /v1/completions json_schema field        -> legacy route constrained

Bounded by construction: n_predict <= 256 per cell, temp 0 (server-pinned),
single server instance, no REPS. Evidence stamped with server info.
"""
import json
import re
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path

BASE = "http://127.0.0.1:8099"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("evidence")
OUT.mkdir(parents=True, exist_ok=True)

RESULTS = []


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def post(path, body, stream=False, timeout=180):
    """POST JSON; returns (status, headers, raw_body_text)."""
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        BASE + path, data=data,
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, dict(r.headers), r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read().decode()
    except Exception as e:  # noqa: BLE001
        return -1, {}, f"{type(e).__name__}: {e}"


def get(path):
    try:
        with urllib.request.urlopen(BASE + path, timeout=10) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def cell(name, verdict, detail, req_body=None, resp_status=None, resp_body=None):
    rec = {
        "cell": name, "verdict": verdict, "detail": detail,
        "request": req_body, "response_status": resp_status,
        "response_body": (resp_body[:4000] if isinstance(resp_body, str) else resp_body),
        "utc": time.strftime("%FT%TZ", time.gmtime()),
    }
    RESULTS.append(rec)
    (OUT / f"{name}.json").write_text(json.dumps(rec, indent=2))
    log(f"{name}: {verdict} — {detail}")


def chat_body(msg, **kw):
    b = {"messages": msg, "stream": False, "n_predict": 128}
    b.update(kw)
    return b


WEATHER_SCHEMA = {
    "type": "object",
    "properties": {
        "city": {"type": "string"},
        "temp_c": {"type": "number"},
        "condition": {"type": "string", "enum": ["sunny", "cloudy", "rainy"]},
    },
    "required": ["city", "temp_c", "condition"],
    "additionalProperties": False,
}

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name"}},
            "required": ["city"],
        },
    },
}

MSG_WEATHER = [{"role": "user", "content": "What is the weather in Paris right now? Use the tool if needed."}]


def main():
    st, health = get("/health")
    log(f"health: {st} {health[:80]}")
    if st != 200:
        log("FATAL: server not healthy")
        sys.exit(1)
    st2, props = get("/props")
    (OUT / "props.json").write_text(props)

    # ---- T1: valid json_schema via response_format ----
    body = chat_body([{"role": "user",
                       "content": "Reply with the weather for Paris as JSON. Be brief."}],
                     response_format={"type": "json_schema",
                                      "json_schema": {"schema": WEATHER_SCHEMA, "strict": True}})
    st, _, txt = post("/v1/chat/completions", body)
    ok, detail = False, ""
    try:
        j = json.loads(txt)
        content = j["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        errs = []
        for k in ("city", "temp_c", "condition"):
            if k not in parsed:
                errs.append(f"missing required key {k}")
        if "temp_c" in parsed and not isinstance(parsed["temp_c"], (int, float)):
            errs.append("temp_c not a number")
        if "condition" in parsed and parsed["condition"] not in ("sunny", "cloudy", "rainy"):
            errs.append(f"condition {parsed['condition']!r} outside enum")
        if not isinstance(parsed.get("city"), str):
            errs.append("city not a string")
        extra = set(parsed) - {"city", "temp_c", "condition"}
        if extra:
            errs.append(f"additionalProperties violated: {extra}")
        ok = not errs
        detail = f"status={st} parsed_keys={sorted(parsed)} errs={errs or 'none'} content={content[:200]!r}"
    except Exception as e:  # noqa: BLE001
        detail = f"status={st} parse-fail: {type(e).__name__}: {e} body={txt[:300]!r}"
    cell("T1_json_schema_valid", "PASS" if ok else "FAIL", detail, body, st, txt)

    # ---- T2: json_object ----
    body = chat_body([{"role": "user", "content": "Say hello in JSON with a single key 'greeting'."}],
                     response_format={"type": "json_object"})
    st, _, txt = post("/v1/chat/completions", body)
    ok, detail = False, ""
    try:
        j = json.loads(txt)
        content = j["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        ok = isinstance(parsed, dict)
        detail = f"status={st} is_dict={ok} content={content[:200]!r}"
    except Exception as e:  # noqa: BLE001
        detail = f"status={st} parse-fail: {type(e).__name__}: {e} body={txt[:300]!r}"
    cell("T2_json_object", "PASS" if ok else "FAIL", detail, body, st, txt)

    # ---- T3: invalid schema ----
    bad_schema = {"type": "object", "properties": {"x": {"type": "not_a_real_type"}}}
    body = chat_body([{"role": "user", "content": "hi"}],
                     response_format={"type": "json_schema", "json_schema": {"schema": bad_schema}})
    st, _, txt = post("/v1/chat/completions", body)
    cell("T3_invalid_schema", "RECORDED", f"status={st} body={txt[:400]!r}", body, st, txt)

    # ---- T4: GBNF grammar literal choices ----
    gbnf = 'root:\n  "yes"\n| "no"\n'
    body = chat_body([{"role": "user", "content": "Is the sky blue? Answer with exactly one word."}],
                     grammar=gbnf)
    st, _, txt = post("/v1/chat/completions", body)
    ok, detail = False, ""
    try:
        j = json.loads(txt)
        content = j["choices"][0]["message"]["content"].strip().lower()
        ok = content.startswith("yes") or content.startswith("no")
        detail = f"status={st} content={content[:100]!r} in_choices={ok}"
    except Exception as e:  # noqa: BLE001
        detail = f"status={st} parse-fail: {type(e).__name__}: {e} body={txt[:300]!r}"
    cell("T4_grammar_literal", "PASS" if ok else "FAIL", detail, body, st, txt)

    # ---- T5: invalid GBNF grammar ----
    body = chat_body([{"role": "user", "content": "hi"}], grammar="root: [unclosed")
    st, _, txt = post("/v1/chat/completions", body)
    cell("T5_invalid_grammar", "RECORDED", f"status={st} body={txt[:400]!r}", body, st, txt)

    # ---- T6: tools request (auto) ----
    body = chat_body(MSG_WEATHER, tools=[WEATHER_TOOL], tool_choice="auto")
    st, _, txt = post("/v1/chat/completions", body)
    ok, detail = False, ""
    try:
        j = json.loads(txt)
        msg = j["choices"][0]["message"]
        tcs = msg.get("tool_calls")
        if tcs:
            tc = tcs[0]
            fn = tc.get("function", {})
            args = json.loads(fn.get("arguments", "{}"))
            ok = fn.get("name") == "get_weather" and isinstance(args, dict) and "city" in args
            detail = (f"status={st} finish_reason={j['choices'][0].get('finish_reason')} "
                      f"tool={fn.get('name')!r} args={args} id={tc.get('id')!r}")
        else:
            detail = (f"status={st} NO tool_calls; content={msg.get('content','')[:200]!r} "
                      f"finish_reason={j['choices'][0].get('finish_reason')}")
    except Exception as e:  # noqa: BLE001
        detail = f"status={st} parse-fail: {type(e).__name__}: {e} body={txt[:300]!r}"
    cell("T6_tools_auto", "PASS" if ok else "FAIL", detail, body, st, txt)

    # ---- T7: streaming + json_schema ----
    body = chat_body([{"role": "user",
                       "content": "Reply with the weather for Paris as JSON. Be brief."}],
                     response_format={"type": "json_schema",
                                      "json_schema": {"schema": WEATHER_SCHEMA, "strict": True}},
                     stream=True, n_predict=192)
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            raw = r.read().decode()
            st_s, ctype = r.status, r.headers.get("Content-Type", "")
    except urllib.error.HTTPError as e:
        raw, st_s, ctype = e.read().decode(), e.code, ""
    except Exception as e:  # noqa: BLE001
        raw, st_s, ctype = f"{type(e).__name__}: {e}", -1, ""
    ok, detail = False, ""
    try:
        chunks, content_parts, tool_delta_seen = 0, [], False
        for line in raw.splitlines():
            if line.startswith("data:"):
                payload = line[5:].strip()
                if payload == "[DONE]":
                    continue
                chunks += 1
                d = json.loads(payload)
                for ch in d.get("choices", []):
                    delta = ch.get("delta", {})
                    if delta.get("content"):
                        content_parts.append(delta["content"])
                    if delta.get("tool_calls"):
                        tool_delta_seen = True
        joined = "".join(content_parts)
        parsed = json.loads(joined)
        ok = isinstance(parsed, dict) and "city" in parsed
        detail = (f"status={st_s} ctype={ctype} sse_chunks={chunks} done_marker={'[DONE]' in raw} "
                     f"tool_delta_seen={tool_delta_seen} parsed_keys={sorted(parsed)} joined={joined[:200]!r}")
    except Exception as e:  # noqa: BLE001
        detail = f"status={st_s} parse-fail: {type(e).__name__}: {e} raw_head={raw[:300]!r}"
    (OUT / "T7_stream_raw.sse").write_text(raw)
    cell("T7_stream_grammar", "PASS" if ok else "FAIL", detail, body, st_s, raw[:4000])

    # ---- T8a: tools + grammar conflict ----
    body = chat_body(MSG_WEATHER, tools=[WEATHER_TOOL], grammar=gbnf)
    st, _, txt = post("/v1/chat/completions", body)
    cell("T8a_tools_grammar_conflict", "RECORDED", f"status={st} body={txt[:400]!r}", body, st, txt)

    # ---- T8b: tools + json_schema conflict ----
    body = chat_body(MSG_WEATHER, tools=[WEATHER_TOOL],
                     response_format={"type": "json_schema", "json_schema": {"schema": WEATHER_SCHEMA}})
    st, _, txt = post("/v1/chat/completions", body)
    cell("T8b_tools_schema_conflict", "RECORDED", f"status={st} body={txt[:400]!r}", body, st, txt)

    # ---- T9: regex via schema pattern ----
    schema9 = {"type": "object",
               "properties": {"code": {"type": "string", "pattern": "^[A-Z]{3}$"}},
               "required": ["code"], "additionalProperties": False}
    body = chat_body([{"role": "user", "content": "Invent a 3-letter uppercase airport-style code. JSON only."}],
                     response_format={"type": "json_schema", "json_schema": {"schema": schema9, "strict": True}})
    st, _, txt = post("/v1/chat/completions", body)
    ok, detail = False, ""
    try:
        j = json.loads(txt)
        content = j["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        m = re.fullmatch(r"[A-Z]{3}", str(parsed.get("code", "")))
        ok = bool(m)
        detail = f"status={st} code={parsed.get('code')!r} matches_regex={ok} content={content[:200]!r}"
    except Exception as e:  # noqa: BLE001
        detail = f"status={st} parse-fail: {type(e).__name__}: {e} body={txt[:300]!r}"
    cell("T9_regex_pattern", "PASS" if ok else "FAIL", detail, body, st, txt)

    # ---- T10: tool_choice required ----
    body = chat_body([{"role": "user", "content": "Hello!"}], tools=[WEATHER_TOOL], tool_choice="required")
    st, _, txt = post("/v1/chat/completions", body)
    ok, detail = False, ""
    try:
        j = json.loads(txt)
        msg = j["choices"][0]["message"]
        tcs = msg.get("tool_calls")
        ok = bool(tcs) and tcs[0].get("function", {}).get("name") == "get_weather"
        detail = (f"status={st} forced_tool_call={ok} "
                  f"tc={tcs[0].get('function') if tcs else None} content={msg.get('content','')[:100]!r}")
    except Exception as e:  # noqa: BLE001
        detail = f"status={st} parse-fail: {type(e).__name__}: {e} body={txt[:300]!r}"
    cell("T10_tool_choice_required", "PASS" if ok else "FAIL", detail, body, st, txt)

    # ---- T11: legacy /v1/completions with json_schema field ----
    body = {"prompt": "The capital of France is", "n_predict": 64,
            "json_schema": json.dumps({"type": "object",
                                       "properties": {"country": {"type": "string"}},
                                       "required": ["country"]})}
    st, _, txt = post("/v1/completions", body)
    ok, detail = False, ""
    try:
        j = json.loads(txt)
        content = j["choices"][0]["text"]
        parsed = json.loads(content)
        ok = isinstance(parsed, dict) and "country" in parsed
        detail = f"status={st} content={content[:200]!r} parsed={parsed}"
    except Exception as e:  # noqa: BLE001
        detail = f"status={st} parse-fail: {type(e).__name__}: {e} body={txt[:300]!r}"
    cell("T11_completions_json_schema", "PASS" if ok else "FAIL", detail, body, st, txt)

    # ---- summary ----
    summary = {
        "probe_utc": time.strftime("%FT%TZ", time.gmtime()),
        "base": BASE,
        "cells": {r["cell"]: r["verdict"] for r in RESULTS},
        "n_pass": sum(1 for r in RESULTS if r["verdict"] == "PASS"),
        "n_fail": sum(1 for r in RESULTS if r["verdict"] == "FAIL"),
        "n_recorded": sum(1 for r in RESULTS if r["verdict"] == "RECORDED"),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    log(f"DONE {summary}")


if __name__ == "__main__":
    main()
