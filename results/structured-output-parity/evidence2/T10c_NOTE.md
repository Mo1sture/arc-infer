# T10c evidence note (console-recorded; JSON persistence failed)

The T10c cell (`tool_choice="required"` + neutral "Hello!" prompt + n_predict=512,
reasoning_effort=none) RAN and returned, but its JSON evidence file was left
empty: the inline heredoc script crashed at the evidence-write line on a shell
quoting bug (single quotes inside the ssh-wrapped heredoc stripped the quotes
around `j['choices']` -> NameError). The request/response data below is the
verbatim console output of that run (2026-12-09T~20:16Z, same server/window as
evidence2/):

```
T10c status: 200 finish: length tc: False tokens: 512 secs: 13.7
content head: "Hello! How can I help you today? Are you looking to check the weather in a specific city, or do you have another question? ..."
```

Reading: with tool_choice="required", 512 tokens of free-form content were
generated with NO tool call and finish_reason=length — the pinned tree does NOT
hard-force an immediate tool call under "required" for this template. The
mechanism is in the parser grammar: chat-auto-parser-generator.cpp:363-369 makes
the tool-call section non-optional under REQUIRED, but the optional
`content until <tool_call>` prefix (:367-369) lets the model emit arbitrary
content first; a chatty model can exhaust n_predict before committing to a call.
Contrast T10d (weather-inducing prompt + required): content preamble THEN a
tool call, finish_reason=tool_calls, 37 tokens — PASS. The full JSON evidence
for both contrasts is in evidence2/T10b_*.json (256-token ramble, same FAIL
phenomenon) and evidence2/T10d_*.json.

No re-run was done: T10b carries identical findings with intact JSON evidence.
