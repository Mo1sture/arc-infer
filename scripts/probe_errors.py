#!/usr/bin/env python3
"""Error-behavior battery for structured-output parity (item #4).

Persists E1-E5 evidence cells: malformed input -> HTTP status + message.
Run against the probe server (UD, MTP off, port 8099).
"""
import json
import time
import urllib.request
import urllib.error
from pathlib import Path

BASE = "http://127.0.0.1:8099"
OUT = Path("~/arc-infer-probe-20261209/evidence")
OUT.mkdir(parents=True, exist_ok=True)
REC = []


def post(body, path="/v1/chat/completions"):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()
    except Exception as e:  # noqa: BLE001
        return -1, f"{type(e).__name__}: {e}"


def cell(name, expectation, body, path="/v1/chat/completions"):
    st, txt = post(body, path)
    rec = {"cell": name, "expectation": expectation, "request": body, "path": path,
           "response_status": st, "response_body": txt[:2000],
           "utc": time.strftime("%FT%TZ", time.gmtime())}
    REC.append(rec)
    (OUT / f"{name}.json").write_text(json.dumps(rec, indent=2))
    print(f"{name}: status={st} body={txt[:160]!r}", flush=True)


M = lambda: [{"role": "user", "content": "hi"}]  # noqa: E731

# E1: json_schema + grammar both present -> source says runtime_error (server-common.cpp:1525) => 500
cell("E1_schema_andGrammar_both", "500 (runtime_error path, server-common.cpp:1524-1526)",
     {"messages": M(), "n_predict": 8, "json_schema": {"type": "object"}, "grammar": 'root ::= "x"'})
# E2: invalid tool_choice value
cell("E2_invalid_tool_choice", "400 (invalid_argument, chat.cpp:375)",
     {"messages": M(), "n_predict": 8,
      "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
      "tool_choice": "maybe"})
# E3: invalid response_format type
cell("E3_invalid_response_format", "400 (invalid_argument, server-common.cpp:1543-1544)",
     {"messages": M(), "n_predict": 8, "response_format": {"type": "yaml"}})
# E4: forced tool not in supplied tools
cell("E4_unknown_forced_tool", "400 (invalid_argument, chat.cpp:383)",
     {"messages": M(), "n_predict": 8,
      "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
      "tool_choice": {"type": "function", "function": {"name": "g"}}})
# E5: tools + stream + logprobs
cell("E5_logprobs_tools_stream", "400 (invalid_argument, server-common.cpp:1704-1707)",
     {"messages": M(), "n_predict": 8, "stream": True, "logprobs": True,
      "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]})
# E6: schema type array + $ref same-document (valid subset coverage check)
cell("E6_ref_and_type_array", "200 expected ($ref same-doc supported, json-schema.cpp:111-120; type array = anyOf, :265-277)",
     {"messages": [{"role": "user", "content": "Reply JSON with key a."}], "n_predict": 64,
      "reasoning_effort": "none",
      "response_format": {"type": "json_schema", "json_schema": {"schema": {
          "$defs": {"inner": {"type": "object", "properties": {"b": {"type": "string"}}, "required": ["b"]}},
          "type": "object",
          "properties": {"a": {"oneOf": [{"type": "string"}, {"$ref": "#/$defs/inner"}]}},
          "required": ["a"]}}}})
# E7: external $ref (must fail: same-document only)
cell("E7_external_ref", "400/500 expected (unsupported $ref, json-schema.cpp:116-118)",
     {"messages": M(), "n_predict": 8,
      "response_format": {"type": "json_schema", "json_schema": {"schema": {
          "type": "object", "properties": {"a": {"$ref": "http://example.com/schemas#x"}}}}}})
# E8: over-deep nesting (> COMMON_RECURSIVE_LIMIT 128, common.h:34)
deep = {"type": "string"}
for _ in range(140):
    deep = {"type": "object", "properties": {"x": deep}}
cell("E8_deep_nesting", "400/500 expected (depth limit, json-schema-to-grammar.cpp:372 / json-schema.cpp:16)",
     {"messages": M(), "n_predict": 8, "response_format": {"type": "json_schema", "json_schema": {"schema": deep}}})
# E9: grammar with left recursion (llama-grammar.cpp:1498-1501/1603-1606 -> nullptr -> 400)
cell("E9_left_recursion_grammar", "400 expected (left recursion detected -> failed to parse grammar)",
     {"messages": M(), "n_predict": 8, "grammar": "root ::= root \"x\" | \"y\""})
# E10: tools must be array of objects
cell("E10_tools_not_array", "400 expected (invalid_argument, server-chat.cpp:8)",
     {"messages": M(), "n_predict": 8, "tools": "not-an-array"})

(OUT / "error_battery_summary.json").write_text(json.dumps(
    {"probe_utc": time.strftime("%FT%TZ", time.gmtime()), "base": BASE,
     "cells": {r["cell"]: r["response_status"] for r in REC}}, indent=2))
print("DONE")
