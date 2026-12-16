#!/usr/bin/env python3
"""ngram_longctx_prompt.py — synthetic semi-repetitive agentic-style transcript
builder for the long-context treo-class campaign (L arms) of results/ngram-product/.

HONESTY LABEL (carried into every record that uses this workload): this is a
PROXY workload — it measures the MECHANISM (long-key n-gram matching +
verify-batch speculation at long context), NOT a real 100k-token agent trace.
The real 3-7x agentic-class claim (PR #22168's author) stays attributed to him;
this lane measures what the 16GB B50 + 16G-RAM guest budget allows.

Structure: repeating "== turn NNNNN ==" blocks of assistant-tool-call /
tool_result / observation lines with BOUNDED variation (cycling paths,
deterministic numbers, occasional exit=1 error blocks, occasional comment
lines). The skeleton repeats exactly (the n-gram map's long-key territory);
the content varies within bounded ranges (not pure verbatim echo — the class
between P2's 100%-echo and P1's diversity, per PRE-REGISTRATION.md §7).

Usage:
  python3 ngram_longctx_prompt.py --sample-k 20            # calibration sample
  python3 ngram_longctx_prompt.py --blocks 3000 --out p.txt # final prompt
  python3 ngram_longctx_prompt.py --blocks 3000            # to stdout

Token accounting: the server /tokenize endpoint is authoritative; this builder
reports a chars estimate (default 3.6 chars/token for the mixed code/prose
texture) and the campaign runner verifies + adjusts via /tokenize before each
arm (PRE-REGISTRATION.md §7). Deterministic for a given seed.
"""
import argparse
import sys

TOOLS = [
    ("read_file", "src/module_{i:02d}.py", "read"),
    ("grep_search", "", "grep"),
    ("git_diff_stat", "refs/heads/session-{i:03d}", "git"),
    ("pytest_run", "tests/test_mod_{i % 11}.py", "test"),
    ("curl_api", "/v1/status?shard={i % 5}", "api"),
]

OBS = [
    "module loaded; symbols resolved",
    "pattern matched; context window intact",
    "diff summary computed; no conflicts",
    "test suite completed; assertions stable",
    "endpoint healthy; latency nominal",
]


def block(i: int) -> str:
    """One transcript block. Deterministic in i; skeleton fixed, content varies."""
    tool, target, kind = TOOLS[i % len(TOOLS)]
    off = (i * 7) % 512
    lines = 90 + (i * 13) % 60
    sha = format((i * 2654435761) % 0xFFFFFFFF, "08x")
    err = (i % 13 == 7)  # bounded variation: occasional error block
    out = []
    out.append(f"== turn {i + 1:05d} ==")
    if kind == "read":
        tgt = f"src/module_{i:02d}.py"
        out.append(f'assistant: calling read_file {{"path": "{tgt}", "offset": {off}, "limit": {lines}}}')
        if err:
            out.append(f"tool_result: exit=1 error=partial_read sha={sha} lines={lines // 2}")
            out.append("observation: truncated read; retrying with smaller window")
        else:
            out.append(f"tool_result: exit=0 lines={lines} sha={sha}")
            out.append(f"observation: {OBS[i % len(OBS)]}")
    elif kind == "grep":
        pat = f"helper_{chr(97 + i % 7)}"
        out.append(f'assistant: calling grep_search {{"pattern": "{pat}", "scope": "src/"}}')
        n = 1 + (i % 4)
        out.append(f"tool_result: exit=0 matches={n} files={1 + (i % 3)}")
        out.append("observation: references located; symbol graph extended")
    elif kind == "git":
        tgt = f"refs/heads/session_{i:03d}"
        out.append(f'assistant: calling git_diff_stat {{"ref": "{tgt}"}}')
        ins = 10 + (i * 3) % 90
        dele = (i * 5) % 40
        out.append(f"tool_result: exit=0 files={1 + (i % 6)} insertions={ins} deletions={dele}")
        out.append("observation: working tree consistent with plan")
    elif kind == "test":
        tgt = f"tests/test_mod_{i % 11}.py"
        out.append(f'assistant: calling pytest_run {{"path": "{tgt}", "seed": {1234 + i % 100}}}')
        passed = 12 + (i * 7) % 40
        out.append(f"tool_result: exit=0 passed={passed} skipped={i % 3} duration_s={1 + (i % 9)}")
        out.append("observation: regressions absent; coverage stable")
    else:
        tgt = f"/v1/status?shard={i % 5}"
        out.append(f'assistant: calling curl_api {{"url": "{tgt}", "method": "GET"}}')
        ms = 3 + (i * 11) % 40
        out.append(f"tool_result: exit=0 status=200 latency_ms={ms}")
        out.append("observation: service responsive; no retries needed")
    if i % 17 == 5:  # bounded variation: occasional planner comment
        out.append(f"comment: checkpoint at turn {i + 1:05d}; plan step {(i // 17) % 6 + 1} of 6")
    return "\n".join(out)


def build(blocks: int) -> str:
    parts = [block(i) for i in range(blocks)]
    # continuation trigger: the model completes the next turn's pattern
    parts.append(f"== turn {blocks + 1:05d} ==")
    parts.append("assistant: ")
    return "\n".join(parts) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-k", type=int, default=0, help="emit a k-block calibration sample")
    ap.add_argument("--blocks", type=int, default=0, help="emit a prompt of k blocks")
    ap.add_argument("--out", default=None, help="write to file instead of stdout")
    ap.add_argument("--chars-per-token", type=float, default=3.6, help="estimate only")
    args = ap.parse_args()

    if args.sample_k:
        text = build(args.sample_k)
    elif args.blocks:
        text = build(args.blocks)
    else:
        ap.error("need --sample-k or --blocks")

    n_chars = len(text)
    est = n_chars / args.chars_per_token
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
        print(f"blocks={'sample' if args.sample_k else args.blocks} chars={n_chars} est_tokens={est:.0f} out={args.out}", file=sys.stderr)
    else:
        sys.stdout.write(text)
        print(f"\n# chars={n_chars} est_tokens={est:.0f}", file=sys.stderr)


if __name__ == "__main__":
    main()
