# PRE-REGISTRATION — inferzero 2026.12.20.02 benchmark lane (host gpu-host)

Lane: results/inferzero-bench-20261220. Branch: results/inferzero-bench-20261220.
Committed BEFORE any benchmark data on 2026-12-20 (UTC timestamps below are lane-clock, not bench-clock).

## 0. Lane declaration

This is a REPORTING lane: the deliverable is a community benchmark record + an
upstream issue draft (hardware-results template) + a cross-comment draft for
rizagp/inferzero issue #124. It is NOT an internal GO/NO-GO verdict lane; the
bars below are MEASUREMENT-QUALITY bars (quiet windows, rep counts, honest
cold/warm separation), not product thresholds. Nothing here gates any arc-infer
decision. No GitHub posting happens in this lane — drafts only, parent signs off.

## 1. Software under test (pinned)

- Engine: inferzero (https://github.com/rizagp/inferzero), Apache-2.0, default branch main.
- Release tag: 2026.12.20.02; tag commit (resolved via GitHub API
  /repos/rizagp/inferzero/git/ref/tags/2026.12.20.02, type=commit):
  822d6d6d8b2ced017a9b10c8b173bee343eec016 (short 822d6d6d; release asset names carry 822d6d6d).
- Release published_at (API): 2026-12-20T15:20:04Z.
- Tarballs downloaded to host ~/inferzero-bench-20261220/dl/, sha256 recorded
  in raw/run-20261220/tarball-sha256.txt (also restated in the env stamp):
  - inferzero-2026.12.20.02-822d6d6d-linux-x64.tar.gz (8,245,732 B)
    sha256 c65f24003ed474e9c5612d7f0fc89ce028e149c5a5ac2dc82f715506835e8395
  - inferzero-2026.12.20.02-822d6d6d-kit-linux-x64.tar.gz (7,467,862 B)
    sha256 bd680b6097f22722fcfa5f612fa67a887b0ba9c17ce150d9d41c63dd8bf4565f
- Unpacked on host: engine/ (bin/runz, bin/serverz, bin/gpu_bench, bin/clinfo,
  zero-launcher.sh) and kit/ (bench/, tests/, tools/, bin/ incl. membw_probe).
- Prebuilt stamp (engine/bin/PREBUILT.txt): "inferzero 2026.12.20.02-822d6d6d
  (built 2026-12-20 22:19, commit 822d6d6d, g++ (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0)"
  — note the release binaries are g++-built, not icx.
- zero-launcher.sh --check: rc=0, all checks ok (output recorded verbatim in
  raw/zero-launcher-check.txt): Linux ok, bin/serverz built ok, CPU AVX2/FMA/F16C ok,
  Level Zero loader ok, OpenCL ICD loader ok, libgomp ok, Intel OpenCL driver ok,
  GPU render node ok, render-node access ok, RAM 15 GB ok.
- KNOWN-GOOD baseline for the engine on this exact card+model exists upstream:
  catduckgnaf's 4xB50 numbers on issue #124 (2026-12-20T04:07Z) — different host
  (Unraid, PCIe 3.0 x8), same model family/file naming. Cited, never re-measured.

## 2. Host + environment (summary; full stamps in raw/run-20261220/env-stamp.txt)

- KVM guest (QEMU/Q35-class) of an ASRock N100M-class Proxmox box; B50 VFIO-passed-through.
- Ubuntu 26.04.1 LTS, kernel 7.0.0-48-generic; 3 vCPU (Intel N100 passthrough model name);
  15 GiB RAM (~13 GiB available at stamp); / 501 G volume, 35 G free (93% used), virtualized storage.
- GPU: Intel Arc Pro B50 16 GB (Xe2 Battlemage, device 8086:e212 at 01:00.0, drm card1, renderD128),
  driver xe. L0 loader libze_loader.so.1.34.0. compute-runtime / intel-opencl-icd + intel-ocloc
  26.40.40196.15-1~26.04~ppa1. oneAPI 2026.1 at /opt/intel/oneapi.
- PCIe: docs/HOST.md record = physical negotiated link PCIe 3.0 x2 (~2.0 GB/s theoretical,
  ~1.6-1.8 effective); slot electrical-x2 per ASRock N100M manual; user asserts x4 wiring
  — UNRESOLVED, record stands until measured. In-guest lspci LnkSta = QEMU emulation floor
  (2.5 GT/s x1) — NOT cited as fact. Empirical host<->GPU bandwidth: derived from the
  engine's own model-load log lines (load bytes / load seconds) during this lane, and
  cross-checked against kit/bin/membw_probe GPU-read-bandwidth output (a READ-bandwidth
  probe, not an H2D copy test — labeled as such wherever quoted).
- VRAM sysfs: this kernel/driver combo exposes NO mem_info_vram_used (neither
  /sys/class/drm/card1/device/ nor /sys/kernel/debug/dri/1/ — verbatim "No such file
  or directory" recorded). VRAM-free verification after serving stop therefore uses:
  (a) llama-server process gone (explicit-PID check), (b) /dev/dri/renderD128 holder
  check (sudo fuser -v) showing no remaining GPU client, (c) the engine's own load
  succeeding (an OOM would fail the load). Documented deviation from the brief's
  sysfs read, with the verbatim evidence of the file's absence.

## 3. Model fallback chain (P1 > P2 > P3)

Models on host ~/models/ (sizes re-verified by ls -l at stamp time):

- P1 (primary, the serving model): Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
  (11,876,524,128 B) + sibling -00002-of-00002.gguf (11,520,258,240 B).
  GGUF metadata (parsed on host, raw kept): general.architecture=qwen4exp,
  block_count=41, embedding_length=2048, nextn_predict_layers=1 (MTP block PRESENT),
  split.no=0 / split.count=2 / split.tensors.count=912, quantized_by=Unsloth
  (imatrix Qwen4-35B-A3B-GGUF/imatrix_unsloth.gguf), file_type=19 (split part).
- P2 (fallback): Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf (13,386,391,840 B, pair present).
- P3 (fallback): Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf (11,425,259,648 B) + drafter
  dspark-Inkling-2-Mini-Q8_0.gguf (404,128,576 B).
- Not touched: Qwen4-35B-A3B-ngram-BF16.gguf (40 GB), Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3.gguf (26 GB).

FALLBACK-TRIGGER RULE: a model is dropped ONLY on a verbatim engine error that
indicates a MODEL-side rejection (unknown/unsupported tensor, type, split handling,
arch). The full stderr + the engine's log lines around the failure are captured
verbatim into raw/ before moving to the next model. GPU/runtime/driver failures
(OOM with the server still resident, wedge, timeout) are NOT model rejections and
never trigger a fallback — they are anomalies (section 9). Every rejection (or the
absence of one) is documented, including the success path.

## 4. Bench matrix

Tool: engine/bin/runz (release prebuilt). All runs single-GPU, no --gpus flag.
Prompt source: the engine's default --bench-pp prompt (made-up tokens) for cells
A/B/C — this matches the community standard command and keeps our rows
comparable to catduckgnaf's; cell D adds the real-text sensitivity variant.
KNOWN COMPARABILITY CAVEAT (stated in the report, not hidden): runz's own help
notes made-up tokens "use few of a MoE model's experts"; llama.cpp anchors use
llama-bench's synthetic prompt. Both synthetic — deltas across engines carry this
caveat; cell D quantifies the text-routing sensitivity on OUR side only.

Cells (commands verbatim; MODEL = the P1 part-00001 path):

- A: `./bin/runz MODEL --bench-pp 512 --n 128`
  - A-cold: the FIRST such run in a fresh environment (kernel JIT class, issue #226) —
    recorded separately as COLD, never merged into warm stats.
  - A-warm: n>=3 further runs (warm reps 1..3).
- B: `./bin/runz MODEL --bench-pp 4096 --n 256` (community standard shape; catduckgnaf-comparable)
  - B-cold4k: first 4096-shaped run (may JIT additional kernel forms — recorded as-run,
    cold-class if it shows first-run compile behavior).
  - B-warm: n>=3 further runs.
- C: `./bin/runz MODEL --bench-pp 4096 --n 128 --prof` (the issue-template hand path;
    time-to-first-token + per-kernel prompt profile) — n=1 primary + 1 repeat if quiet.
- D: `./bin/runz MODEL --bench-pp 4096 --n 256 --text-file KIT/tests/draft_prompt_code.txt`
  (real-text prompt; MoE expert routing as in use) — n=1, labeled sensitivity cell.
- E (GDN_SPEC_FUSE arm — ELIGIBLE: P1 carries qwen4exp.nextn_predict_layers=1):
  4 runs in the order requested upstream (issue #124, rizagp 2026-12-20T03:38Z):
  off, on, on, off — `ARC_GDN_SPEC_FUSE=0|1` env on each, `--mtp`, `--n 128`,
  15 s apart. Primary form: `ARC_GDN_SPEC_FUSE=$V ./bin/runz MODEL --bench-pp 512 --n 128 --mtp`
  IF the engine accepts --mtp together with --bench-pp; otherwise the pre-registered
  fallback form `ARC_GDN_SPEC_FUSE=$V ./bin/runz MODEL "<fixed literal prompt>" --n 128 --mtp`
  with the literal prompt recorded verbatim (decided at run time, recorded either way;
  the same form is used for all 4 runs — consistency is the measurement).
- F (contamination remedy): for ANY cell whose reps violate (rel-sd > 20% within a
  cell, or a single rep > 2x the cell median, or a non-QUIET window class), run 2
  EXTRA reps of that cell and report both the all-reps median and the clean-set
  median; contaminated readings are KEPT in the record (never laundered).
- G (bandwidth stamps, inside a GPU-exclusive window, before bench cells):
  `kit/bin/membw_probe --gib 1 --seconds 3` (CPU/GPU read bandwidth; labeled as a
  read probe). PCIe H2D empirical number = engine load-time derivation (section 2).

Statistics per cell (warm set): median, min, max, rel-sd (= sd/mean*100) for the
prompt tok/s and gen tok/s lines the engine reports, plus wall time and the engine's
own load-time line. n>=3 per warm cell. Cold runs reported beside warm, never blended.
Prompt lengths are NEVER mixed in a delta (pp512 compares to pp512 anchors; pp4096
to pp4K rows).

## 5. Cold vs warm protocol

- Cold = first runz invocation in the fresh unpacked environment. The driver JITs
  kernel forms at first use (issue #226 class: "First launch times out while
  compiling kernels"; up to ~20 min allowed per fresh environment). The cold run is
  timed wall-clock (start to result line) and its per-phase lines captured.
- Warm = subsequent invocations (kernel cache state as-is; the engine's cache dir is
  recorded at first run). A warm rep that shows first-run-compile behavior (huge
  rel-sd / outlier wall) is treated under section 4-F, not re-classified silently.
- The cold/warm distinction is reported in the issue draft as-is; no laundering.

## 6. Quiet-window definition (measurement quality bar)

- Probe battery (the campaign-standard command, so readings stay band-comparable):
  `probe() { /usr/bin/time -f "%e" bash -c "head -c 1G /dev/urandom | sha256sum >/dev/null" 2>&1 | tail -1; }`
- Bands (scripts/w4ext_frontier.sh classify()): QUIET <= 6.2 s, MARGINAL <= 8.7 s,
  DEGRADED <= 13.0 s, CONTENDED > 13.0 s.
- A measurement window OPENS after 2 CONSECUTIVE probes <= 6.2 s (QUIET). Every
  probe reading is stamped with its UTC time + class into window_class.txt AS RUN.
- Sibling ps-check (bracket patterns, own pid excluded) before the window and before
  EVERY arm: patterns cover arc-infer lane signatures ([i]matrix|[c]onvert_hf|[l]lama-|
  [s]parse_fa|[f]ep2|[k]nob_ab|[w]4_) plus the shared-host neighbors ([d]ocker|[w]ine|
  [n]inja|[t]ask_run) and our own engine ([r]unz|[s]erverz|[m]embw). sibling_active
  stamped per arm (yes/no + the matching pids). Overlap is RECORDED, not auto-voiding —
  the probe band decides (the bar is the decider, per lane discipline).
- Every bench run is bracketed by probe stamps (pre/post) where the window allows;
  window_class for each cell = the acquisition class + any post-violation.

## 7. Serving stop/restore + downtime budget

- Serving of record: screen session serve-longctx, llama-server PID at lane start
  304837 (pidfile ~/arc-infer-serving/server-longctx-max.pid), 0.0.0.0:8080, model P1.
- STOP (per window): `screen -S serve-longctx -X quit` + explicit-PID kill from the
  pidfile (kill -0 verified gone, never pkill); then verify: process absent, port 8080
  free (ss -ltn), renderD128 holder absent (fuser), + the section-2 VRAM-deviation evidence.
- RESTORE (trap-guarded on EVERY exit path of each window script): the established
  script `bash ~/arc-infer-serving/redeploy-longctx-max-r2.sh` — console-mode screen
  relaunch of launch-longctx-max.sh (exact captured cmdline, tee -a to the log, no
  exec), bounded wait-for-APPEARANCE, health poll (dead = two consecutive misses),
  pidfile write, /health 200 + smoke completion verification. The window script carries
  an EXIT trap that runs the restore + records restore-verification output.
- Downtime: recorded as-run per window (stop timestamp -> /health ok timestamp);
  target ~45 min TOTAL across all windows; as-run downtime reported in the record
  whether or not it hits target.

## 8. Windows

- W1 (cold + core): GPU-exclusive window. Order: serving stop -> quiet acquisition
  -> membw_probe stamp (G) -> A-cold -> A-warm x3 -> B-cold4k -> B-warm x3 -> C ->
  serving restore. If cold JIT consumes > 20 min, the remaining cells move to W2
  (recorded, not forced).
- W2 (warm extras): serving stop -> quiet acquisition -> D -> E (4 runs, 15 s apart)
  -> F (any contamination remedy) -> serving restore.
- Each window = one trap-guarded script invocation on the host (the r1/r2 lane
  pattern), logs under raw/run-20261220/.

## 9. Prohibitions + anomaly protocol

- FORBIDDEN: `runz --kernel-kit` on this B-series card (rizagp, issue #124 comment
  2026-12-20T05:45:42Z: "Please don't run runz --kernel-kit on B-series cards
  (B50, B60, B70, B580) for now" — it loses the GPU on every 16-lane card). Standard
  --bench-pp runs are the supported path. Not run in this lane.
- HANG protocol: any run exceeding 20 min wall -> capture markers (engine log tail,
  dmesg tail, ps process state, fuser on renderD128), record as ANOMALY verbatim,
  move on. No endless retries (one bounded retry max per cell, recorded).
- Contaminated runs: kept, never laundered (section 4-F).
- The llama.cpp serving tree (~/llama.cpp_mainline) is READ-ONLY for this lane: no
  rebuilds, no worktree changes.

## 10. Comparison anchors (cited from committed records, not re-measured)

Same card (B50), same P1 model file, llama.cpp SYCL anchors (llama-bench shape
-pp 512 -n 128 / -p 512 -n 128, from ~/arc-infer committed records):

- Serving anchor (engine tree, gate-up-merge 3fa2d131d): pp512 741.44 +/- 8.73,
  tg128 45.16 +/- 0.08 (docs/PLAN.md + results/engine-ab-20261218/ +
  results/prefill-bisect-20261218/; provenance strings grepped at record time).
- Bisect-lane, same model: engine tree W1b2 in-window baseline pp512 730.99 +/- 18.62;
  upstream e2dd959de full tree pp512 1032.88 +/- 3.20 / tg128 32.53 +/- 0.65;
  T1 XMX/GEMM series (e07f2c6cb+6e782a1e6+399702005+ef7927ca1) pp512 1065.02 +/- 4.66
  / tg128 46.90 +/- 0.58 (results/prefill-bisect-20261218/).
- External B50 rows (different host — Unraid Docker, PCIe 3.0 x8 — marked as such):
  catduckgnaf on #124/#131: Qwen3.8 27B dense pp4K 1089-1093 / tg 13.7; Qwen4-35B-A3B
  UD-IQ4_XS 2-shard pp4K precise 742 / fast 1226, tg 40.9-43.0 / 43.3-43.6;
  3xB50 (#131): Qwen4 UD-IQ4_XS pp4096 ~311 single-card / tg ~30.2; 2xB50 27B
  Heretic Q4_K_M pp 975 (16.5K ctx) / tg 19.3-19.6 vs "llama.cpp SYCL ~290 / ~11"
  same cards. Results page: https://rizagp.github.io/inferzero/results.html.

Environment deltas to state explicitly in the report: KVM guest + Gen3 x2 negotiated
(x2-vs-x4 unresolved) + virtualized storage vs catduckgnaf's bare-metal Unraid x8.

## 11. Reporting rules (issue draft)

- Follow the hardware-results.yml field structure (title '[Results] <GPU> on <OS>',
  labels 'hardware results', fields gpu/system/release/models/output).
- ASCII-ONLY prose; SHA-pinned permanent links (release tag, commit
  822d6d6d8b2ced017a9b10c8b173bee343eec016, issue #124, results page).
- Long tables in <details> blocks; system block complete; models block = exact GGUF
  filenames + sizes; output block = runz outputs trimmed to informative lines, VERBATIM.
- Environment-differences-vs-existing-B50-rows section; last line EXACTLY
  '_Written with Hermes_'; postable body wrapped between DRAFT-BEGIN / DRAFT-END
  markers in docs/INFERZERO-BENCH-20261220-POST.md (and the same markers, shorter
  body, in docs/INFERZERO-124-COMMENT-DRAFT.md). Parent extracts verbatim; the lane
  never hand-types into the API.

## 12. Record structure

results/inferzero-bench-20261220/
  PRE-REGISTRATION.md        (this file — first commit, pre-data)
  README.md                  (lane record: env stamp summary, matrix results, anchors table, anomalies)
  raw/run-20261220/          (env-stamp.txt, tarball-sha256.txt, zero-launcher-check.txt,
                              w1/*.log, w2/*.log, window_class.txt, probes, stamps)
docs/INFERZERO-BENCH-20261220-POST.md    (issue draft, DRAFT markers)
docs/INFERZERO-124-COMMENT-DRAFT.md      (cross-comment draft, DRAFT markers)
docs/PLAN.md OUTCOME entry appended AT EOF (OUTCOME-last-at-EOF discipline, lane-close commit).

## 13. AMENDMENTS (committed before W2 data; W1 unaffected)

Amendment 1 (2026-12-20, pre-W2) — E arm form aligned to the upstream request AS POSTED.
Provenance: issue #124 comment
https://github.com/rizagp/inferzero/issues/124#issuecomment-7879856627 (rizagp,
2026-12-20T03:38:03Z), which gives the exact Linux loop:
`for v in 0 1 1 0; do ARC_GDN_SPEC_FUSE=$v ./bin/runz "$m" --mtp --text-file tests/draft_prompt_code.txt --n 128; done`.
The E arm therefore uses, verbatim per run: `ARC_GDN_SPEC_FUSE=$v ./bin/runz $MODEL --mtp
--text-file <kit>/tests/draft_prompt_code.txt --n 128`, order 0,1,1,0, 15 s apart, a fresh
process each (the text file is the kit's 233-byte chat-formatted code prompt). This supersedes
section 4-E's bench-pp/literal-prompt forms; the E-combo-probe cell is dropped as unnecessary
(the requested form is known). Env semantics verified in the kit source before the arm:
engine_qwen.h gdn_spec_fuse_on() parses the value (atoi != 0), so =0 is a true off; the
B50's kind default is OFF (kind_defaults.h: gdn_spec_fuse defaults set only for XeHPG /
XeLPGPlus kinds; the B50 runs as Xe2HPG per the upstream sweep naming), consistent with
"off by default" in the ask. INTERPRETATION NOTE (pre-registered): the FIRST on-run may carry
first-use compile of the fused kernel form — catduckgnaf's run-2 anomaly in comment
https://github.com/rizagp/inferzero/issues/124#issuecomment-7880218564 (2026-12-20T04:07:09Z:
first on-run 26.79 t/s, second on-run 71.43 t/s, off-runs ~71.6-71.8) is the recorded precedent.
Reported as-is, class-stamped; never laundered, never dropped.

Amendment 2 (2026-12-20, pre-W2) — D cell redefined generation-only. Provenance: the kit's
draft_prompt_code.txt is 233 bytes (~53 tokens), while runz's --text-file with --bench-pp N
takes "the text's first N tokens" (runz --help) — a 4096-token bench-pp over a 53-token text
is undefined territory. D becomes the well-defined real-text routing cell:
`./bin/runz $MODEL --text-file <kit>/tests/draft_prompt_code.txt --n 256` — the same shape
website_bench.sh phase B uses (kit/bench/website_bench.sh line 495: `run -- "$m" --text-file
"$Q" --n 256`). Prompt-processing-vs-synthetic comparison stays cell B (synthetic prompt,
the community-standard shape); D measures generation tok/s with the MoE experts routed as
in real use. Both cells' outputs recorded verbatim.