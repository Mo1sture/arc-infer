# Structured-output / tool-call parsing parity — Phase 2 item #4

Date: 2026-12-09 (probe window 20:04–20:21 UTC). Branch: feature/structured-output-parity
(from master @ e4b3904). Worktree: ~/arc-infer-wt/structured-parity.

Reference behavior: ninfer/arcint **as documented** in docs/RESEARCH.md (no ninfer
source on this box — per scope note, the doc sections are the cited reference):
- RESEARCH.md:227-229 (§5.2 ninfer-amd): "Full feature parity: … streaming, tools,
  structured answers (JSON/JSON-Schema/EBNF/regex/literal choices), vision, …"
- RESEARCH.md:256-259 (§5.3 arcint): "The serving layer (arcint's own) owns the HTTP
  surface, chat templates, tool calls, reasoning, sampler, named lanes, speculative
  decoding with the model's own MTP head, and context checkpoints…"
- RESEARCH.md:307-309 (§6 ninfer upstream): "text + vision + tools + constrained
  output + perplexity scoring".

Pinned surface: ~/llama.cpp_stockpin @ 0570c9701 (b12992-1) on host gpu-host.
**Every file:line below was read on the host tree during this item** (SERVING.md §10's
citations were the starting map; two needed correction — see §6 finding F6).

## Plain-English summary (the user-facing breakdown)

**What was asked:** ninfer claims five structured-answer formats (JSON, JSON-Schema,
EBNF, regex, literal choices) plus tool calling. Does the stock llama.cpp server we
pin actually deliver per-format parity, and what would OUR engine have to add?

**What was done:** (1) read the pinned server's structured-output code path end to
end on the host and wrote a per-format parity matrix with verified citations;
(2) ran a bounded live probe — one server instance (UD model, MTP off), 34 real
request cells across three passes, every request/response stamped in evidence/;
(3) stopped the server, collected evidence, wrote this record.

**What was found, in one paragraph per format:**
- **JSON** (`response_format: {"type":"json_object"}`): works — output parsed as a
  valid JSON object every time. Parity.
- **JSON-Schema**: works and is broader than expected — types, nested objects,
  required/optional keys, enums, const, oneOf/anyOf/allOf, same-document $ref,
  type-arrays, min/max bounds all convert to GBNF grammars and the emitted output
  obeys them (verified by parsing the output back and checking keys/types/enum
  membership). Deltas: `$ref` is same-document only, nesting is capped at 128
  levels, the OpenAI `strict` flag is accepted but ignored, and some client errors
  come back as HTTP 500 instead of 400 (error-classification split, see findings).
- **EBNF**: the tree has NO EBNF parser — the mapping claim ("EBNF maps onto GBNF")
  is only half-true: user grammars must be GBNF dialect, which is stricter than
  generic EBNF (rules require `::=`, left recursion is rejected, undefined rule
  references are rejected). Verified live: a `::=` literal-choice grammar constrains
  output to the choices; a left-recursive grammar is rejected with 400. So EBNF
  parity = "convert EBNF→GBNF yourself, then it works", not native EBNF intake.
- **regex**: there is no standalone regex-constraint field. Regex enters only via
  the JSON-Schema `pattern` keyword, and only an anchored (`^...$`) subset converts;
  an unanchored or unsupported pattern is silently RELAXED to "any string" with a
  stderr warning (verified live: pattern "ABC" accepted, output unconstrained);
  a malformed regex is a 400. So ninfer's "regex" answer type maps to pattern-keyword
  or hand-written GBNF, with a silent-relaxation caveat our engine should policy-gate.
- **literal choices**: works two ways — schema `enum`/`const` (verified: output
  always inside the enum) or GBNF alternation (verified: output one of the choices).
- **Tools / function calling**: request shape accepted (tools[], tool_choice
  auto/none/required/forced-function-object), model output parsed into OpenAI-shaped
  `tool_calls[{id,type,function{name,arguments}}]` with parseable JSON arguments
  (verified live, both non-streaming and SSE-streaming with incremental argument
  fragments that concatenate to valid JSON), finish_reason="tool_calls". Findings:
  `tool_choice="required"` is SOFT-enforced (the grammar allows content before the
  tool call; a chatty model can burn the token budget without ever calling —
  verified: 512 tokens of rambling, no call, finish=length; with a weather-inducing
  prompt the call comes after a short preamble and finish=tool_calls). Also:
  tools+grammar and tools+json_schema are mutually exclusive (400, by design), and
  logprobs+tools+stream is a 400.
- **Streaming + grammar interaction**: works — an SSE stream carrying a json_schema
  constraint delivered 110 chunks ending in `[DONE]`, and the concatenated delta
  content parsed AND obeyed the schema. Tool-call deltas stream correctly too.
- **Reasoning-template interaction (the sleeper finding):** this model's chat
  template preserves reasoning by default, and constrained output can land in
  `reasoning_content` with `content` empty (grammar obeyed, wrong channel for a
  naive client). `reasoning_effort:"none"` fixes it. That is a serving-policy rule,
  not an engine change.

**What it means for the engine (§8 framing):** structured output needs ZERO engine
kernel work — the whole machinery is CPU-side (GBNF parse + sampler-chain masking
in llama-grammar/sampling; nothing touches the SYCL/XMX path). The engine delta is
exactly config+policy+validation: (1) a reasoning-channel policy for constrained
requests, (2) schema pre-validation that normalizes the 400/500 error split and
surfaces the silent pattern-relaxation as an explicit decision, (3) documented
posture on soft-enforced `tool_choice=required`. That is a small, bounded delta —
consistent with SERVING.md §8's "no OpenAI-compat proxy / select-and-policy" thesis.

## 1. Method

- Source pass: read the pinned tree on host (grep + awk with line numbers) along
  the full path: request fields (server-schema.cpp, server-common.cpp) → schema
  conversion (json-schema.cpp, json-schema-to-grammar.cpp) → chat template/tool
  parsing (chat.cpp, chat-auto-parser-generator.cpp, chat-peg-parser.cpp,
  chat-diff-analyzer.cpp) → grammar compilation (llama-grammar.cpp, sampling.cpp,
  llama-sampler.cpp) → response assembly + streaming (server-chat.cpp,
  server-task.cpp, server-context.cpp) → error mapping (server.cpp ex_wrapper).
- Probe pass: one `llama-server` instance on host (UD model, MTP OFF — no
  --spec-type, verified: 0 spec/draft/mtp lines in server.log), 34 bounded request
  cells (n_predict ≤ 512, temp 0 server-pinned), three passes: functional battery,
  corrected/extended battery, error battery. Every cell stores request + response
  status + response body (≤4 KB) + UTC stamp as JSON in evidence/.
- Host discipline: idle-checked before launch (load 0.47 at launch, no chunker
  processes, no builds — ps/uptime stamp in launch_stamp.txt); server stopped with
  explicit PID kill after probes (verified STOPPED_OK, no orphan llama-server).

## 2. Probe environment stamp

| item | value |
|---|---|
| host | gpu-host (shared box; idle window, no exclusive claim) |
| server | ~/llama.cpp_stockpin/build-sycl/bin/llama-server, pin b12992-1-g0570c9701 |
| model | ~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf (UD reference) |
| argv | -ngl 99 -ot per_layer_token_embd=CPU --ctx-size 8192 -fa on -np 1 -b 2048 -ub 512 --jinja --temp 0 --seed 1234 --host 127.0.0.1 --port 8099 |
| MTP | **OFF** (no --spec-type; 0 spec/mtp log lines — the §6.1 determinism-contract config) |
| launch | 2026-12-09T20:04:13Z, host load 0.47 0.25 0.32 (launch_stamp.txt) |
| probe runs | pass1 20:05-20:06Z (evidence/), pass2 20:11Z (evidence2/), errors 20:20Z (evidence/E*) |
| scripts | scripts/probe_structured_output.py, probe_structured_output2.py, probe_errors.py (repo) |
| stop | explicit-PID kill 152776 → STOPPED_OK; evidence2/T10c NOTE for the one console-recorded cell |

## 3. Source-level parity matrix (citations VERIFIED on host tree)

Legend: **PARITY** = reference behavior delivered with no material delta;
**PARITY (subset/deltas)** = delivered with named deltas; **PARTIAL/MAPPED** =
reachable but not 1:1 with the reference format; verdicts cross-checked against
the live probe (§4).

### 3.1 Structured-answer formats (ninfer-amd §5.2 set: RESEARCH.md:227-229)

| format | pinned surface (verified file:line) | reference behavior | verdict | deltas / notes |
|---|---|---|---|---|
| JSON (free-form) | `response_format {"type":"json_object"}` → empty schema → `{"type":"object"}` any-object grammar (server-common.cpp:1532-1535, 1554-1557; server-schema.cpp:280-283) | ninfer-amd §5.2 "JSON" structured answers | **PARITY** | T2 PASS. json_object without schema = any JSON object (documented behavior). |
| JSON-Schema | `response_format {"type":"json_schema"}` or body `json_schema` field (server-common.cpp:1528-1546); conversion json_schema_to_grammar (json-schema-to-grammar.cpp:1065-1085); keyword coverage: type/type-arrays→anyOf (json-schema.cpp:265-277), properties/required/additionalProperties (:149-179), items/prefixItems/minItems/maxItems (:188-205), pattern/minLength/maxLength/format (:211-220), minimum/maximum (:226-232), oneOf/anyOf (:259-260), allOf (:309-310), const (:282-283), enum (:285-286), $ref same-document + cycles (:86-120); depth limit COMMON_RECURSIVE_LIMIT=128 (common.h:34; json-schema.cpp:16; json-schema-to-grammar.cpp:372); server-default --json-schema fallback (server-common.cpp:1548-1552) | ninfer-amd §5.2 "JSON-Schema" | **PARITY (subset)** | T1/T11b/T12/E6 PASS. Deltas: $ref same-doc only (external → 500, E7); depth>128 → 400 (E8); OpenAI `strict` flag accepted but NOT read anywhere in the server/common chat path (0 grep hits; T1 sent strict:true — grammar enforced regardless); error classification splits 400/500 (§6 F3). formats: uuid/date/time/date-time table (json-schema-to-grammar.cpp:246-260). |
| EBNF | NO EBNF parser in tree. User grammars are GBNF: `--grammar`/`--grammar-file` (arg.cpp:2259-2274), API `grammar` field (server-schema.cpp:291-303, COMMON_GRAMMAR_TYPE_USER); GBNF parser requires `::=` (llama-grammar.cpp:741-763, throw at :748-750), rejects left recursion (:1598-1611) and undefined rule refs (:1473-1483), parse failure → nullptr → "failed to parse grammar" (:1563-1566) | ninfer-amd §5.2 "EBNF" | **PARTIAL / MAPPED** | SERVING.md:497's mapping claim ("EBNF maps onto GBNF") is **half-confirmed**: works only after user-side EBNF→GBNF conversion, and GBNF dialect is stricter (colon-colon-equals mandatory, no left recursion). T4b/T4c PASS (`::=` literal choices), T4 (single-`:` form) → 400 with server-log "expecting ::= at", E9 left-recursion → 400. |
| regex | Only via JSON-Schema `pattern` keyword: anchored `^...$` subset converts to GBNF char rules (json-schema-to-grammar.cpp:417-660; anchor requirement :434-435); unsupported pattern → WARNING + "accepting any string" relaxation (:407-428, check_errors warns at :1047-1054); invalid regex → invalid_argument → 400 (:426-428). No standalone regex field on any endpoint. | ninfer-amd §5.2 "regex" | **PARTIAL / MAPPED** | T9b PASS (anchored `^[A-Z]{3}$` enforced: code="ZQX" matches); T9c RECORDED (unanchored "ABC" silently relaxed to any string — stderr WARNING confirmed in server.log); T9d RECORDED (invalid regex → 400 "unbalanced parentheses"). Maps to pattern-keyword or hand-written GBNF char classes; relaxation is silent to the API client. |
| literal choices | schema `enum`/`const` (json-schema.cpp:282-286) or GBNF alternation; enum → literal-alternate grammar | ninfer-amd §5.2 "literal choices" | **PARITY** | T12 PASS (enum: mood always ∈ {happy,sad}); T1 PASS (enum field inside weather schema); T4b/T4c PASS (GBNF `"yes" \| "no"`). |

### 3.2 Tools / function calling (ninfer §6 + arcint §5.3: RESEARCH.md:256-259, 307-309)

| feature | pinned surface (verified file:line) | verdict | deltas / notes |
|---|---|---|---|
| request shape: tools[] + tool_choice | tool_choice parse (oaicompat): auto/none/required/{type:function,function:{name}}/allowed_tools; invalid → 400 (chat.cpp:339-383, throws :375, forced-name-mismatch :383); tools must be array (server-chat.cpp:8) | **PARITY** | T6/T15/T10d PASS; E2/E4 400s recorded. |
| tool grammar generation | auto-parser template analysis picks tool_format NONE/JSON_NATIVE/TAG_WITH_JSON/TAG_WITH_TAGGED (chat-auto-parser.h:148-193; mode decided chat-diff-analyzer.cpp:853-857); grammar included when response_format present OR (tools AND (auto+trigger OR required)) (chat-auto-parser-generator.cpp:84-87); lazy grammar + WORD/PATTERN triggers on tool-section markers for auto (chat-auto-parser-generator.cpp:90, 95-106; triggers enum common.h:148-156); tool-call section parser with per-tool schema-bound args (chat-auto-parser-generator.cpp:301-370; PEG builders chat-peg-parser.cpp:651-726) | **PARITY** | Qwen4 template caps supports_tool_calls/supports_tools=true (live /props); template uses <tool_call>/<tools> markers → TAG_WITH_JSON path. T6/T13/T15 PASS. |
| tool-call parsing (output) | common_chat_session parses streamed deltas into tool_calls (chat.cpp:2006-2070 session; apply_sampling sets COMMON_GRAMMAR_TYPE_TOOL_CALLS :2060-2061, drops unused OUTPUT_FORMAT grammar :2062-2065); finish_reason="tool_calls" iff msg.tool_calls non-empty (server-task.cpp:416, 458); OAI response assembly tool_calls[{id,type,function{name,arguments}}] (server-chat.cpp:448-495 anthropic-conv path; delta conversion server-chat.cpp:690-717) | **PARITY** | T6: finish_reason=tool_calls, args {"city":"Paris"} parsed; id present. |
| streaming tool deltas | per-token tool_call_delta id/name/arguments fragments (server-task.cpp:163-220) → SSE delta.tool_calls[{index,id,type,function{name,arguments-fragment}}] (server-chat.cpp:700-715) | **PARITY** | T13 PASS: 18 SSE chunks, name+id once, 5 argument fragments concatenating to {"city":"Paris"}. |
| tool_choice=required enforcement | parser makes tool-call section non-optional under REQUIRED (chat-auto-parser-generator.cpp:337, 363-365) BUT optional content-until-marker prefix remains (:367-369) → content-first generation legal | **PARITY (soft)** | T10b/T10c FAIL-as-designed: 256/512 tokens free-form content, no call, finish=length on "Hello!"; T10d PASS: weather prompt → short preamble then call, finish=tool_calls, 37 tok. Documented posture item (§7 G3). |
| mutual exclusions | tools+grammar → 400 "Cannot use custom grammar constraints with tools." (server-common.cpp:1628-1631; also chat.cpp:1685-1687); tools+json_schema/response_format → 400 (server-common.cpp:1632-1635); logprobs+tools+stream → 400 (server-common.cpp:1704-1707) | **RECORDED (by design)** | T8a/T8b/E5 400s. ninfer reference silent on these; stock behavior is a hard 400. |
| grammar+streaming interaction | SSE framing (server-context.cpp:5455-5508: format_oai_sse :5459, text/event-stream :5462, `data: [DONE]` :5504); grammar applied in sampler chain regardless of stream mode (sampling.cpp:276-288) | **PARITY** | T7 PASS: 110 chunks + [DONE], concatenated content parses AND obeys schema. |

### 3.3 Serving-surface adjacency (mapped per scope note 3)

| feature | pinned surface (verified) | verdict |
|---|---|---|
| --jinja / chat-template tool rendering | `--jinja`/`--no-jinja` (arg.cpp:3754-3759); use_jinja default TRUE (common.h:676); template caps exposed via /props (live: supports_tool_calls/supports_tools/supports_object_arguments/supports_parallel_tool_calls/supports_preserve_reasoning/supports_reasoning_effort all true); reasoning_effort "none"/"off" disables thinking (server-common.cpp:1655-1666); enable_thinking kwarg (:1645-1653); preserve_reasoning default-on (arg.cpp:989-991; server log init warning) | **EXISTS + verified live** (probes ran with --jinja; tool path exercised through it) |
| reasoning_format field | server-schema.cpp:314-318; --reasoning-format (arg.cpp:3762-3769) | EXISTS (untested beyond effort=none) |
| error mapping | ex_wrapper: invalid_argument→400, common_json_error→400, other std::exception→500 (server.cpp:75-110); sampler-init failure → 400 "Failed to initialize samplers: …" (server-context.cpp:2051-2059) | **RECORDED** — see F3 classification split |
| server-tools.cpp (the /tools suite) | server-tools.cpp:2949-3343 + routes server.cpp:313-323: MCP/shell **tool execution suite** (tasks, subprocess), gated by --server-tools/--mcp + auth (server.cpp:274-281) | **NOT the function-call parsing path** — SERVING.md:496 citation correction (F6) |

## 4. Live probe results (all cells; evidence files in evidence/ + evidence2/)

Verdicts: PASS = behavior verified against expectation; RECORDED = error/edge
behavior stamped without a pass/fail expectation (ninfer reference silent);
FAIL = expectation not met (two are probe artifacts, corrected in pass 2 — noted).

### Pass 1 — functional battery (evidence/, 2026-12-09T20:05-20:06Z)

| cell | verdict | evidence |
|---|---|---|
| T1_json_schema_valid | PASS | T1_json_schema_valid.json — output `{"city":"Paris","temp_c":18,"condition":"cloudy"}` parses; required keys present; temp_c numeric; condition ∈ enum; no extra keys (additionalProperties:false honored) |
| T2_json_object | PASS | T2_json_object.json — content parses as JSON dict |
| T3_invalid_schema | RECORDED | T3_invalid_schema.json — **500** server_error "JSON schema error at #/properties/x: unrecognized type not_a_real_type" (F3) |
| T4_grammar_literal | FAIL→artifact | T4_grammar_literal.json — single-`:` GBNF form → 400 "Failed to parse grammar"; server.log: "expecting ::= at" (llama-grammar.cpp:748 requires `::=`). Corrected in T4b. |
| T5_invalid_grammar | RECORDED | T5_invalid_grammar.json — 400 "failed to parse grammar" on `root: [unclosed` |
| T6_tools_auto | PASS | T6_tools_auto.json — finish_reason=tool_calls; get_weather; args {"city":"Paris"} parsed; call id present |
| T7_stream_grammar | PASS | T7_stream_grammar.json + T7_stream_raw.sse — 110 SSE chunks, [DONE], concatenated content parses + obeys schema |
| T8a_tools_grammar_conflict | RECORDED | 400 "Cannot use custom grammar constraints with tools." |
| T8b_tools_schema_conflict | RECORDED | 400 "Cannot use response_format or json_schema with tools." |
| T9_regex_pattern | FAIL→artifact | T9_regex_pattern.json — reasoning channel consumed the 128-tok budget (content empty, reasoning_content full; F1). Corrected in T9b with reasoning_effort=none. |
| T10_tool_choice_required | FAIL (finding) | T10_tool_choice_required.json — no tool call, finish=length (F2 soft enforcement) |
| T11_completions_json_schema | FAIL→artifact | T11_completions_json_schema.json — 400 "schema must be an object": /v1/completions json_schema field takes an OBJECT, not a JSON string (probe bug). Corrected in T11b. |

### Pass 2 — corrected + extended battery (evidence2/, 2026-12-09T20:11-20:17Z)

| cell | verdict | evidence |
|---|---|---|
| T4b_grammar_coloncoloneq | PASS | `root ::= "yes" \| "no"` → grammar obeyed; NOTE: with reasoning ON the answer landed in reasoning_content (channel finding F1) |
| T4c_grammar_no_think | PASS | same grammar + reasoning_effort=none → content="yes" (correct channel) |
| T9b_regex_pattern_no_think | PASS | anchored `^[A-Z]{3}$` → code="ZQX", matches regex |
| T9c_unanchored_pattern | RECORDED | pattern "ABC" (unanchored) → 200, relaxed to any string (code="0"); server.log WARNING "not anchored … accepting any string" (F4) |
| T9d_invalid_pattern | RECORDED | 400 "JSON schema conversion failed: Invalid pattern ^(ABC$: unbalanced parentheses" |
| T10b_tool_choice_required_no_think | FAIL (finding F2) | 256 tok free-form, no call, finish=length |
| T10c (console-recorded) | FAIL (finding F2) | evidence2/T10c_NOTE.md — 512 tok, no call, finish=length (JSON evidence lost to heredoc quoting bug; console output stamped in NOTE) |
| T10d_tool_choice_required_weather | PASS | weather-inducing prompt + required → preamble THEN tool call, finish=tool_calls, 37 tok → required is soft-but-functional |
| T15_tool_choice_object | PASS | forced-function object → get_weather called, args {"city":"Paris"} |
| T11b_completions_json_schema_object | PASS | /v1/completions json_schema as OBJECT → "{ country : France }" parses |
| T12_enum_literal_choices | PASS | enum {happy,sad} → mood="happy" ∈ enum |
| T13_stream_tool_deltas | PASS | T13_stream_tool_deltas.json + T13_stream_raw.sse — 18 chunks, [DONE], name/id once, 5 arg fragments → {"city":"Paris"} |

### Error battery (evidence/E*, 2026-12-09T20:20:55-56Z)

| cell | status | message (stamped) |
|---|---|---|
| E1 json_schema+grammar both | **500** | "Cannot use both json_schema and grammar" (runtime_error path, server-common.cpp:1524-1526 → F3) |
| E2 invalid tool_choice | 400 | "Invalid tool_choice: \"maybe\"" (chat.cpp:375) |
| E3 invalid response_format type | 400 | "response_format type must be one of …" (server-common.cpp:1543-1544) |
| E4 forced tool not supplied | 400 | "tool_choice function name must match exactly one supplied tool: g" (chat.cpp:383) |
| E5 logprobs+tools+stream | 400 | "logprobs is not supported with tools + stream" (server-common.cpp:1704-1707) |
| E6 $ref same-doc + oneOf/type-array | **200 PASS** | valid subset: output obeys oneOf(string, $ref object) |
| E7 external $ref | **500** | "unsupported $ref …, only references into the same document are supported" (json-schema.cpp:116-118 → F3) |
| E8 nesting >128 | 400 | "JSON schema is nested more than 128 levels deep" (COMMON_RECURSIVE_LIMIT) |
| E9 left-recursion grammar | 400 | "Failed to initialize samplers: failed to parse grammar" (llama-grammar.cpp:1598-1611) |
| E10 tools not array | **500** | "Failed to parse tools: Expected 'tools' to be an array…" (F3) |

Probe totals: **34 cells executed, 0 deferred** (host idle → full battery ran;
one cell console-recorded with NOTE, §2). Counts: **13 PASS** (T1,T2,T6,T7,
T4b,T4c,T9b,T10d,T15,T11b,T12,T13,E6), **15 RECORDED** (error/edge behaviors
stamped without pass/fail expectation: T3,T5,T8a,T8b,T9c,T9d,E1-E5,E7-E10),
**6 FAIL** — of which 3 are probe artifacts corrected in-pass (T4 single-`:`
grammar form, T9 reasoning-budget starvation, T11 json_schema-as-string) and
3 are genuine pinned-behavior findings on soft-enforced tool_choice=required
(T10,T10b,T10c; T10d shows the functional side of the same behavior).

## 5. The "EBNF/regex/literal-choices map onto GBNF" claim (SERVING.md:497) — verdict

- **literal choices: CONFIRMED** (enum/const + GBNF alternation, both live-verified).
- **EBNF: HALF-CONFIRMED** — GBNF is the only grammar intake; `::=` mandatory,
  left recursion + undefined refs rejected. EBNF→GBNF conversion is the USER's job;
  no EBNF parser exists in the tree.
- **regex: HALF-CONFIRMED** — only via schema `pattern`, anchored subset only,
  unsupported patterns SILENTLY relax to any-string (stderr warning only).

## 6. Findings (numbered; feed §7 gaps)

- **F1 — reasoning-channel routing (policy delta).** With the Qwen4 template's
  default preserve-reasoning, grammar-constrained output can land in
  `reasoning_content` with `content:""` (T4b, T9-pass1). The grammar IS obeyed;
  the channel split breaks naive clients. Mitigation verified:
  `reasoning_effort:"none"` (server-common.cpp:1655-1666) → T4c/T9b pass.
  → engine delta: request-policy rule for constrained requests (G1).
- **F2 — tool_choice=required is soft-enforced (policy delta).** REQUIRED makes
  the tool-call section non-optional in the parser grammar
  (chat-auto-parser-generator.cpp:337,363-365) but the optional content-until-marker
  prefix (:367-369) keeps content-first legal; budget exhaustion → finish=length
  with no call (T10b/T10c). Functional when the model commits early (T10d).
  → engine delta: documented posture + optional retry/validation policy (G3).
- **F3 — error-classification split 400/500 (validation delta).** Client errors
  surface as BOTH 400 (invalid_argument paths: bad tool_choice, bad
  response_format, depth limit, invalid pattern, grammar parse) and 500
  (runtime_error paths: unrecognized schema type T3, external $ref E7,
  json_schema+grammar both E1, tools-not-array E10) — determined solely by which
  exception type the throw site uses (server.cpp:81-92). OAI clients expect 4xx
  for client errors. → engine delta: validation layer normalizing to 400 (G2).
- **F4 — silent pattern relaxation.** Unanchored/unsupported `pattern` → 200 with
  "accepting any string" + stderr-only warning (T9c; json-schema-to-grammar.cpp:421-428,
  1047-1054). The API client never learns the constraint was dropped.
  → engine delta: pre-validation surfacing relaxation as explicit policy (G2).
- **F5 — OpenAI `strict` flag ignored.** `response_format.json_schema.strict` is
  accepted (T1 sent strict:true, 200) but never read in the server/common chat
  path (0 grep hits across tools/server + common). Grammar enforcement happens
  regardless — so behavior is "strict-by-construction", but strict-mode extras
  (e.g. strict-specific error semantics) have no effect. Record as delta note.
- **F6 — SERVING.md:496 citation correction.** The tools row cites
  "server-tools.cpp" for tool-call parsing; that file is the MCP/shell TOOL
  EXECUTION suite (/tools, /tools/tasks routes, server.cpp:313-323, gated by
  --server-tools/--mcp + auth server.cpp:274-281). The function-call parsing path
  is chat-auto-parser-generator.cpp + chat-peg-parser.cpp + server-chat.cpp:690-717
  + server-task.cpp:163-220/416. Corrected in SERVING.md §10 by this item.

## 7. Gap list + engine-delta items (prioritized; feeds SERVING.md §8 framing)

Engine delta = config+policy+validation over the stock surface. **No engine
kernel work is required for structured output**: GBNF parse + sampler masking are
CPU-side (llama-grammar.cpp, sampling.cpp:276-288, llama-sampler.cpp:2665-2825);
nothing in the path touches SYCL/XMX. This is the cleanest possible confirmation
of §8's select-and-policy thesis.

| # | item | class | priority | rationale |
|---|---|---|---|---|
| G1 | Reasoning-channel policy: when a request carries response_format/json_schema/grammar, default `reasoning_effort:"none"` (or split content/reasoning explicitly in the response policy) | config/policy rule | **P1** | F1: constrained output lands in reasoning_content by default on this template family; breaks naive clients; one-line policy, verified mitigation |
| G2 | Schema pre-validation layer: normalize 500→400 for client errors (unknown type, external $ref, both-fields, tools-not-array); surface pattern relaxation (F4) as an explicit reject-or-warn policy decision; document depth limit + same-doc-only $ref | validation | **P1** | F3/F4: OAI clients expect 4xx; silent relaxation is a correctness trap; all rules are checkable pre-flight from the request body |
| G3 | tool_choice=required posture: document soft enforcement; optional policy = budget guard (min tokens reserve) or retry-on-no-call | policy/doc | P2 | F2: stock behavior is functional-but-soft (T10d vs T10b/c); engine can add a guard rule if product needs hard forcing |
| G4 | EBNF intake decision: accept user EBNF and convert to GBNF engine-side, or document GBNF-only with the `::=`/left-recursion constraints | config/doc | P2 | §5 verdict: no EBNF parser in tree; ninfer parity implies EBNF intake; conversion is a bounded utility (or a doc rule) |
| G5 | strict-flag note: document that `strict` is ignored (grammar is strict-by-construction) | doc | P3 | F5: no behavior change needed; prevents user confusion |
| G6 | Error-taxonomy alignment upstream candidate: the 400/500 split is a throw-site-type artifact (server.cpp:81-92) — candidate for an upstream PR (invalid_argument for client-error paths) | upstream | P3 | F3: fixing at source beats normalizing in our layer; cheap draft exists in docs/UPSTREAM-BF16-GEMV-GATE.md workflow |

Already at parity (no action): JSON, JSON-Schema (subset caveats documented),
literal choices, tools/function-calling request+parse+stream, streaming+grammar,
--jinja tool rendering, mutual-exclusion 400s, grammar error 400s.

## 8. Honesty ledger

| claim | state |
|---|---|
| Source matrix citations (§3) | VERIFIED — every file:line read on host tree this item (~30 distinct citations) |
| Per-format parity verdicts | VERIFIED live for JSON/JSON-Schema/enum-literal/tools/streaming (T1,T2,T6,T7,T11b,T12,T13,T15,T10d,T4b/T4c,T9b); EBNF/regex verdicts = source-verified + live error/edge cells (T4/T5/T9c/T9d/E9) |
| Error battery E1-E10 | VERIFIED live (stamped responses) |
| T10c cell | CONSOLE-RECORDED only (evidence JSON lost to a probe-script quoting bug; verbatim output in T10c_NOTE.md; identical finding carried by T10b with intact JSON) |
| ninfer/arcint behavior | AS DOCUMENTED (RESEARCH.md §5.2/§5.3/§6) — no ninfer source on box; per scope note the doc sections ARE the reference. Per-format error semantics of ninfer are NOT documented there → error-behavior cells are RECORDED (stock behavior), not parity-judged |
| Anthropic/Responses-API tool shapes | SOURCE-READ only (server-chat.cpp:391+ anthropic conv, :6-39 responses conv) — not live-probed (out of bounded-battery scope) |
| MTP-off config | VERIFIED (launch argv has no --spec-type; 0 spec/mtp log lines) |
| Host window | idle-checked pre/post; no exclusive claim; server stopped (STOPPED_OK) |
| Performance of grammar path | UNMEASURED (out of scope — correctness probes only; no REPS, no benchmarks) |

## 9. Reproduction (host)

```bash
# server (MTP OFF, UD model, probe port 8099) — idle-check first
scp scripts/... launch script; ssh host 'bash ~/arc-infer-probe-20261209/launch_probe_server.sh'
# batteries (each writes evidence JSON per cell + summary)
ssh host 'cd ~/arc-infer-probe-20261209 && python3 probe_structured_output.py evidence'
ssh host 'cd ~/arc-infer-probe-20261209 && python3 probe_structured_output2.py evidence2'
ssh host 'cd ~/arc-infer-probe-20261209 && python3 probe_errors.py'
# stop: explicit PID from server.pid; verify no orphan llama-server
```

Scripts committed: scripts/probe_structured_output.py, probe_structured_output2.py,
probe_errors.py; launcher: results/structured-output-parity/launch_probe_server.sh.
