# inferzero engine update: .04/fc1d1a84 -> 2026.12.31.02/a79b15e8 — ADOPTED (probe-verified ~2x at every shape)

Directive: user, verbatim "update inferzero" (2027-01-01 ~01:2xZ; the request arrived while the .04
server was running, and the update ran into a crash + GPU hang + host freeze along the way).
Record: 2027-01-01. Host lane: ~/chunk8192-ab-20261229/ (serve-screen.sh) + ~/inferzero-serve-20270101/.

## Sequence of events (2027-01-01)
1. ~01:01Z — the .04 server (pid 986289, up since 12-30 01:24Z, ~2 days) took a 209,247-token
   conversation (99.9% expert hits, client .241), saved the session cache (210,149 tok / 2632 MB),
   then died: SIGABRT, "Abort was called at 864 line in ./shared/source/direct_submission/direct_submission_hw.inl"
   (Xe driver direct-submission path; core dumped). NOT the .31.02 headline fix (that one is A770/A750
   linear_stream.h:94; B-series does not take that path) — if it recurs on .31.02 it is a new upstream data point.
2. 01:28Z — first .31.02 launch attempt died at init: "Level Zero error 0x78000001 (not initialized:
   the Level Zero driver did not start) ... zeInit(1)". The GPU was left forcewake-dead by the crash:
   dmesg "Force wake ... MMIO unreliable (forcewake register returns 0xFFFFFFFF)" + "energy read from
   pmt failed, ret -19"; card1 re-registered at 01:01 (crash time).
3. 01:33Z — sysfs GPU reset (echo 1 > /sys/class/drm/card1/device/reset) got STUCK (tee in D state);
   nvtop spun ~88% CPU on the dead GPU adding forcewake WARNING spam; the platform hard-locked
   (network stack died: ARP incomplete, ping 100% loss; two brief partial recoveries, then frozen ~4h).
4. ~05:33Z — user rebooted the VM via console. Host back 05:34:44Z (up 1 min); GPU re-enumerated clean
   (card0/card1/renderD128 present, dmesg MMIO errors = 0).
5. 05:35:05Z — serve-screen.sh --ctx 262144 launched .31.02 successfully: first start compiled kernels
   (console: "kernels compiled by OpenCL platform Intel(R) OpenCL Graphics (discrete) — Intel(R) Arc(TM)
   Pro B50 Graphics"; "loaded in 65.9 s" — the release-notes' one-time cost class), auto plan chose
   chunk 4096, expert plan RAM tier 1.9 GiB / GPU misses 1.4 GiB (vs .04-era 2048 plan: 1.8/1.3 —
   negligible squeeze; nowhere near the chunk-8192 collapse 3.6/3.1).
6. Verified: health ok (webui true), props n_ctx 262144 / chunk 4096 / w8-just-in-time, script smoke 200
   (697 ms), LAN / -> 200 text/html + /metrics -> 200, screen session serve-inferzero (Detached),
   pidfile 2322 == live, serving note rewritten (version line fixed to .31.02/a79b15e8 + --mode fast).
   Session cache intact: 4 saved conversations / 6.9G at ~/.inferzero/zero/sessions/...-std (the 209K
   conversation's dir mtime = 01:01 crash-time save; .31.02 lazy-loads per request — it logs
   "session cache: <dir>, 4 saved conversations" instead of the .04-era startup restore line).

## Update mechanics
- Tarball: inferzero-2026.12.31.02-a79b15e8-linux-x64.tar.gz, sha256 6bffd39a9e5a4e3f979505a023adee747fdb135eb94cad572a9bcbe933c9078f (9,020,392 B; kernels compile at first start — hence the lean tarball).
- Tree: ~/inferzero-serve-20270101/inferzero-2026.12.31.02-a79b15e8-linux-x64/ · rollback: ~/inferzero-xunpack-20261221/inferzero-2026.12.21.04-fc1d1a84-linux-x64 (kept).
- Launcher flag migration: --no-opt fn_precise is deprecated -> "the option fn_precise is now --mode
  fast, balanced or precise". serve-screen.sh BASE now uses --mode fast (= the same FAST mode,
  ARC_FN_PRECISE=0 confirmed on the start line). All other flags unchanged (--model/--host/--port/
  --no-browser/--yes/--ctx). Host + local scratch copies in sync; repo raws = as-run history.
- Release highlights across .28.01 -> .31.02 (bodies consulted): faster long prompts on Arc cards;
  several-chats-at-once gains; kernel compiles "much faster than before"; first-start 62s vs 245s
  (B580 reference); A770/A750 MoE crash fix (.31.02, not our path); Gemma-4 caveat (irrelevant — Qwen4).

## Probe vs the arm-A reference (cold, cache-busted, unique zq prefixes, real 800KB text)
Reference = arm A of the chunk-8192 A/B (2026-12-29): .04 engine, chunk 2048, ctx 262144.
| shape (tokens) | .31.02 auto-4096 (t/s, TTFT, gen) | .04 ref-2048 (t/s, TTFT, gen) | delta |
|---|---|---|---|
| 4K it0 (4740) | 1291.0, 3.67s, gen8 39.77 — FIRST request on the new engine: JIT-warm cell, labeled | 657.2, 7.2s, 29.86 (JIT) | +96% |
| 4K it1 (4735) | 1549.7, 3.06s, gen8 51.59 | 725.6, 6.5s, 45.37 | +114% / TTFT -53% / gen +13.7% |
| 36K (36436) | 1610.2, 22.64s, gen8 39.35 | 744.0, 48.99s, 38.72 | +116% / TTFT -54% / gen +1.6% |
| 106K (106539) | 1274.1, 83.67s, gen64 46.60 | 660.2, 161.42s, 39.72 | +93% / TTFT -48% / gen +17.3% |
Also beats the old chunk-8192 champion (.04 arm B): 106K 1274.1 vs 805.5 (+58%), 36K 1610.2 vs 906.8 (+78%) —
without its gen collapse (4096's expert squeeze is negligible: misses 1.4 vs 1.3 GiB).
Gen at 106K (46.60) exceeds the .04-era best-ever (S1's 45.89) — the prefill-vs-gen chunk tradeoff that
forced the chunk-8192 REJECT is substantially alleviated in the new engine.
NOT measured on .31.02: the 155K capacity region (probe.py shapes end at 106K) — expected to scale
similarly; run the S5-shape battery if depth numbers are ever needed.

## Verdict + standing state
- UPDATE ADOPTED as the serving standard. Auto chunk 4096 KEPT (no --chunk pin — the probe proves the
  new engine's plan beats the old pinned reference everywhere). Config of record now: .31.02/a79b15e8,
  --mode fast, --ctx 262144, chunk 4096 (auto), webui ON (/ + /metrics), screen session serve-inferzero,
  session-cache 8G, :8080.
- Launch command (user-requested, 2027-01-01): ssh in -> `bash ~/chunk8192-ab-20261229/serve-screen.sh
  --ctx 262144` (screen path) or raw: `cd ~/inferzero-serve-20270101/inferzero-2026.12.31.02-a79b15e8-linux-x64
  && ./zero-launcher.sh --model ~/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
  --host 0.0.0.0 --port 8080 --mode fast --no-browser --yes --ctx 262144`.
- Watchdog window closed (the 01:41Z freeze block); serving UP; disk ~271G free.

## Raw inventory (raw/)
- update3102-probe.out — full probe output (MARK stamps + per-request engine LOG lines)
- tarball-sha256.txt — download checksum
- launch-console-3102.log — full first-start console (version line, mode, OpenCL kernel compile, expert plan, load line)
Host working copies: ~/chunk8192-ab-20261229/ (serve-screen.sh + probe out) · ~/inferzero-serve-20270101/ (tree + tarball + sha256).
