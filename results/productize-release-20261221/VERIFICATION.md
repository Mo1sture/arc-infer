# VERIFICATION.md — desk-side packaging-recipe verification (§1-§8 walk)

Lane: productize/release-cut (results/productize-release-20261221/).
Method: EVERY claim below is checked against COMMITTED repo evidence only
(HOST-FREE lane — the sibling t2-confirm lane owns the host; no host build /
no host measurement / no ssh from this lane). Walk of docs/PACKAGING.md
§1-§8 + the OPERATOR.md citations, 2026-12-21 (desk-side, RPi-local).

Status vocabulary:
- **VERIFIED** — the claim matches committed evidence (digit/class-exact where numeric).
- **VERIFIED-WITH-NOTE** — the claim holds; a form/wording nuance is recorded.
- **DEFECT-FIXED-DOCS** — a docs-vs-evidence gap found; fixed docs-only in
  this PR (the fix is listed).
- **DEFECT-RECORDED** — a gap found that cannot be fixed docs-only from
  committed evidence; recorded here + named follow-up (non-blocking; reported
  in the PR body — never silent).

## §1 Product surface (PACKAGING §1)

| claim | evidence path | status |
|---|---|---|
| The 4 frozen profile YAMLs are the launch surface | scripts/data/serving_profiles/serve-product.yaml / serve-latency.yaml / serve-code.yaml / serve-longctx.yaml — all present | VERIFIED |
| serving-dev + slice-parity + the serve-batch family ship | scripts/data/serving_profiles/serving-dev.yaml + slice-parity.yaml + serve-batch-{echo,long,140k,deep,wide}.yaml — all present (11 files) | VERIFIED |
| Operator-doc set present | docs/OPERATOR.md + docs/PACKAGING.md + docs/RELEASE-GATES.md — present | VERIFIED |
| Campaign/verification toolkit ships | scripts/run_baseline.sh, eval_harness.py, serving_dev.sh, engine_slice.sh, serving_config.py, test_serving_config.py, campaign_allover_launch.sh, batch_first_campaign.sh, batch_first_verdict.py, ngram_spec_ab.sh, ngram_product_ab.sh, w4ext_*/kv_q4_* drivers (12 files), the probe-gated window pattern — all present | VERIFIED |
| Pinned-tree recipe toolchain present | scripts/convert_s1_validate.py, convert_s2_select.py, emit_split_gguf.py, test_converter_stages.py, gguf_validate.py, vet_dispatch_coverage.py, gguf_model_info.py, val_split_ple.py — all present | VERIFIED |
| kernel-lab does NOT ship (internal) | kernel-lab/ present (internal lab harness — matches the does-not-ship list) | VERIFIED |
| scripts/censor_public.sh present (the §8 mechanics) | scripts/censor_public.sh (executable, 1919 B) | VERIFIED |

## §2 Tree pin + production lineage (PACKAGING §2)

| claim | evidence path | status |
|---|---|---|
| Stock pin of record 0570c9701 = b12992-1-g0570c9701 | docs/BASELINE.md:17 (pinned-stack table row) | VERIFIED |
| Lineage stamps b2f3b8b0d / 3fa2d131d / 99b823190 / ec56d6506 + the records stamped on each | results/sparse-fa-w4-master-flip/README.md, results/kv-quant/README.md, results/ngram-spec/README.md, results/batch-first/raw/run-20261216/stack.txt, results/w4-remaining-cells/README.md, results/bf16-gemv-pr34671/README.md — all paths present | VERIFIED |
| Anchor build 653ee8573 = f16-avx2-baseline (the 45.16/741.44 anchor's build) | results/2026-12-12-host-tuning-baseline/README.md addendum (cited); engine-patches-moecore/README.md:17 (the 653ee8573 = moecore-0005 default-OFF tip identity) | VERIFIED |
| The shipping build's tree pin (the release identifier) | results/release-gate-t1sync-20261221/release-stamp.txt: tree_pin b12992-28-gcfba3269f, full sha cfba3269f0cea14405044983b115c03d853418db, branch t1-sync; lineage "stock 0570c9701 -> b2f3b8b0d -> 3fa2d131d (gate-up-merge) -> +4 T1 picks -> cfba3269f" | VERIFIED |
| The stamp's pin digit-matches the t1-sync record | results/t1-sync-20261220/README.md §2 (worktree HEAD cfba3269f0cea...; git describe b12992-28-gcfba3269f) + §1 (the 4 picks 581c2aa59/865c4b7dd/76efcc7fc/cfba3269f) | VERIFIED (digit-match) |
| **DEFECT (docs-vs-evidence)**: §2's lineage table predates the T1-sync shipping stack — it carries no row for the release's actual tree pin (cfba3269f / b12992-28), so a reader of §2 alone cannot trace the shipping build's lineage | docs/PACKAGING.md §2 (written 2026-12-17, pre-T1-sync) vs release-stamp.txt tree_pin field | **DEFECT-FIXED-DOCS** — fix: an ADDITIVE lineage row for the T1-sync shipping stack (cfba3269f, branch t1-sync, records results/t1-sync-20261220 + results/release-gate-t1sync-20261221), citing the stamp's lineage string. No existing row altered. |

## §3 Patch-series subset (PACKAGING §3)

| claim | evidence path | status |
|---|---|---|
| All 9 series dirs exist | engine-patches/ + engine-patches-{sparsefa,moecore,mtpdv,fep1,fep2,int2,fp16m,rtindexer}/ — all present | VERIFIED |
| engine-patches/ = 0001-0005 ROUTER_FUSED + 0006-0008 fusion stages, base 0570c9701, format-patch form + README | engine-patches/0001-0008 *.patch present (8 files); engine-patches/README.md:12-13 (base 0570c9701, series branch engine-op-router-fused, format-patch) | VERIFIED |
| engine-patches-sparsefa/ = W2+W3 series + README; the W4/master-flip state ships as a committed delta-diff | engine-patches-sparsefa/patches/0001 (W3) + 0002 (W2) + README.md (the series table + the W3=0001/W2=0002 order note); results/sparse-fa-w4-master-flip/evidence/master_flip.delta.diff + pre_build_shas.txt + post_build_shas.txt present | VERIFIED |
| The #90 flip's zero-config state is CERTIFIED in the release build (Gate A) | results/release-gate-t1sync-20261221/release-stamp.txt verification field: A1 zerocfg FIRES fa_total=300/fa_ns2=150 (= the #90 Z1 values); A2 sha == A1 = 4f1439e9a8220728; A3 fa_total=0 + sha==A1 | VERIFIED (the certification the §3.1 row anticipates) |
| engine-patches-moecore/ = 0001-0005 + README; tip 653ee8573 = default-OFF verdict commit | engine-patches-moecore/0001-0005 *.patch + README.md; README:17 (653ee8573 "GGML_MOE_PERSISTENT default OFF (tg128 A/B verdict NO-GO)") | VERIFIED |
| mtpdv/fep1/fep2/rtindexer series + READMEs | engine-patches-mtpdv/README.md, engine-patches-fep1/README.md, engine-patches-fep2/README.md, engine-patches-rtindexer/README.md — present | VERIFIED |
| **DEFECT**: §3's preamble claims "All series are repo-committed (format-patch form, each with a README provenance)" — FALSE for two held-off series: engine-patches-int2/ and engine-patches-fp16m/ have NO README, and the int2 patch file lacks the format-patch mail header (it starts at the diffstat — `git am` would not apply it as-is; `git apply` works; the fp16m patch DOES carry a proper format-patch header, From ec56d6506...) | engine-patches-int2/ (1 file, no README); engine-patches-fp16m/ (1 file, no README); head of engine-patches-int2/0001-*.patch vs head of engine-patches-fp16m/0001-*.patch | **DEFECT-FIXED-DOCS** (wording) + **DEFECT-RECORDED** (artifacts) — fix: §3 preamble corrected to the accurate state + both series' provenance redirected to their results records (results/int2-e2e/README.md, results/fp16-packed-2bit/README.md — both present + cited already in §3.2). Recorded follow-up (non-blocking): regenerate the int2 format-patch header from the engine tree when the host is next available — both knobs are default-OFF adoption-hold series, their patch CONTENT is committed, and neither ships in the frozen knob state, so the release is not blocked. |

## §4 Build-flag recipe (PACKAGING §4)

| claim | evidence path | status |
|---|---|---|
| Toolchain icx/icpx 2026.1.1 (build 20260724) | release-stamp.txt compiler field "Intel(R) oneAPI DPC++/C++ Compiler 2026.1.1 (2026.1.1.20260724)"; results/t1-sync-20261220/README.md §2 (the "Using oneAPI Release SYCL compiler (icpx)" banner) | VERIFIED (digit-match) |
| **The §4 flag recipe vs the SHIPPING build's recorded flags** | §4 recipe (mirrored from the bf16-gemv control CMakeCache) vs release-stamp.txt build_flags + results/t1-sync-20261220/README.md §2 | **DEFECT-FIXED-DOCS** (additive note) — the shipped set DIFFERS: it adds GGML_SYCL_SUPPORT_LEVEL_ZERO_API=ON + GGML_OPENMP=ON and sets GGML_BUILD_TESTS=OFF / GGML_BUILD_EXAMPLES=OFF / LLAMA_BUILD_TESTS=OFF / LLAMA_BUILD_EXAMPLES=OFF (the §4 recipe lists LLAMA_BUILD_TESTS=ON; the control record's LLAMA_BUILD_UI/EXAMPLES deviations are noted there). Fix: an additive note in §4 stating the release-stamp.txt build_flags field is the AUTHORITATIVE LIVE record of the shipping build's flags for this release, + the deviation class (the bisect build-unit.sh proven set; tests/examples OFF for the serving set; the one resolved test file is not compiled — t1-sync README §1 conflict note). The §4 recipe stays as the documented production recipe; the note reconciles it with the shipped instance. |
| F16=ON verified in the shipping build (the silent-FP32 trap gate) | results/t1-sync-20261220/raw/run-20261220/build-full.log:107 "GGML_SYCL_F16:BOOL=ON" + :113 "F16=ON check: 1 (must be 1 - the silent-FP32 trap)"; the gate raw arm logs carry the runtime macro "GGML_SYCL_F16: yes" (e.g. results/release-gate-t1sync-20261221/raw/run-20261221/w-c/arm-C1-reanchor-1.log:3) | VERIFIED (digit-match) |
| The §4.1 trap statement (FP32 default costs ~39% pp512, 705->432) | results/2026-12-12-host-tuning-baseline/README.md addendum (cited in §4.1); the trap is a build-flag trap not a knob (OPERATOR.md §1.2 consistent) | VERIFIED |

## §5 Model artifact recipe (PACKAGING §5)

| claim | evidence path | status |
|---|---|---|
| Model FULL sha256 (the release-stamp field) | release-stamp.txt: 514843cfeff9b3d621db01b91ede4607b8796b2a3ad84a22120914bbc1cfa295; LIVE sha256sum in results/release-gate-t1sync-20261221/raw/run-20261221/w-c/stack.txt (the same full string against the part-00001-of-00002 path) | VERIFIED (digit-match) |
| The 16-hex prefix form the records stamp | results/batch-first/raw/run-20261216/stack.txt + results/w4-remaining-cells/raw/*/stack.txt: "model_sha=514843cfeff9b3d6" | VERIFIED |
| Identity table (41 blocks / 2048 hidden / 248320 vocab; ctx 1048576; MTP nextn_predict_layers=1; PLE part-2 per_layer_token_embd) | docs/MODEL.md:16-17,25,44 | VERIFIED |
| Split accounting (part-1 ~11.06 GiB body + part-2 ~10.7 GiB PLE = 21.78 GiB full split) | results/inferzero-xunpack-20261221/README.md §1 byte counts: part-1 11,876,524,128 B (= 11.06 GiB) + part-2 11,520,258,240 B (= 10.73 GiB); docs/MODEL.md roofline section | VERIFIED (digit-match) |
| Split-topology loader contract (split.count>1 sibling expansion; UINT16/INT32 KV types; the PLE-only part's single tensor) + the validators | scripts/val_split_ple.py + scripts/gguf_validate.py + scripts/vet_dispatch_coverage.py — present; the contract text in docs/QUANT-CO-DESIGN.md Recommendations #4 (cited) | VERIFIED (presence + citation) |
| Bench topology (plain -ngl 99, no -ot) vs serving topology (-ot per_layer_token_embd=CPU + --ple) | docs/ENGINE-SLICE.md §3.4 (cited); the deployed serving command in results/t1-sync-20261220/raw/run-20261220/launch-longctx-max.sh carries "-ot per_layer_token_embd=CPU" | VERIFIED |

## §6 Operational traps (PACKAGING §6)

| claim | evidence path | status |
|---|---|---|
| Traps 1-10 each cite a record that exists | every cited path checked present (results/2026-12-07-baseline/incident_gpu_wedge_20261207/README.md, results/kv-q4/README.md, results/batch-first/PRE-REGISTRATION.md, results/ngram-product/PRE-REGISTRATION.md, results/sparse-fa-w4-master-flip/README.md, results/2026-12-08-postreboot-baseline/README.md, results/sparse-fa-w4-adopt/README.md, + the rest — zero MISSING) | VERIFIED |
| **DEFECT (completeness)**: the list is missing operator-facing trap classes recorded SINCE 2026-12-17 | (11) the redeploy-script exec-bit rc=126 class — docs/PLAN.md 2026-12-21 18:2xZ entry ("the trap-restore hit rc=126 (exec bit stripped mid-window, cause outside the lane)") + results/inferzero-xunpack-20261221/README.md STATUS + the handling in results/t2-stack-20261221/README.md §4 ("exec bit verified -rwxrwxr-x at window start AND invoked as `bash <script>` so the exec bit cannot matter"); (12) the 16-token reasoning-budget smoke artifact (the redeploy smoke's empty "reply:" is NOT a failure) — results/t1-sync-20261220/README.md §6.1 + results/release-gate-t1sync-20261221/README.md §9.6 | **DEFECT-FIXED-DOCS** — fix: two ADDITIVE trap rows (11, 12) with the citations above. |
| Observation (classed, no action): the first-use-JIT contamination class (t1-sync run1 882.37; the bisect W1 81.49% rel-sd precedent) | results/t1-sync-20261220/README.md §6.4; results/inferzero-xunpack-20261221/README.md §4 | CLASSIFIED — handled by the measurement machinery (RELEASE-GATES §3.4 violator budget + the absorber design), not a §6 operator trap; recorded here so the completeness question has an answer, not a silent hole. |

## §7 The release stamp (PACKAGING §7)

| claim | evidence path | status |
|---|---|---|
| The §7.1 schema (15 fields) is fully carried by the LIVE stamp | results/release-gate-t1sync-20261221/release-stamp.txt — every field present: date_utc (2026-12-21T06:52:45Z) / tree_pin / patch_series / build_flags / bin_sha / bench_sha / lib_sha / model_sha256 / kernel / cr / lz / compiler / acquisition_class (QUIET) / profiles / verification (the Gate A/B/C outcomes) | VERIFIED — NO GAPS (field-by-field) |
| bin/bench/lib shas digit-match the LIVE re-verification | release-stamp.txt (bin 896774fd107f090e... / bench 33f71df65fe119e7... / lib af1ba343a14a9da8...) vs results/release-gate-t1sync-20261221/raw/run-20261221/w-c/stack.txt (the live sha256sum lines, full shas) | VERIFIED (digit-match) |
| The profiles field carries the validate outcomes | release-stamp.txt profiles field: serve-product (8128) VALID / serve-latency (8129) 0 ERROR + advisory WARNs / serve-code (8133) 0 ERROR + advisory WARNs / serve-longctx (8134) VALID; suite 151/151; self-check 7/7 | VERIFIED |
| Form nuance: cr carries BOTH the short form (26.40.40196.15) and the dpkg form; lz carries the short form (1.34) while the stack-stamp precedent uses 1.34.0-1~26.04~ppa1 | release-stamp.txt cr/lz fields vs results/batch-first/raw/run-20261216/stack.txt | VERIFIED-WITH-NOTE (form difference recorded, non-blocking — the stamp is explicit about both forms where it matters) |
| **DEFECT (staleness)**: §7.4's doc-time stamp carries PENDING fields (tree_pin = the product/operator-docs merge sha; model FULL sha; verification = gate results) that the LIVE stamp has since filled — for the SHIPPING build (cfba3269f), not the product-surface merge §7.4 anticipated; release-stamp.txt's own header declares it "distinct from PACKAGING.md §7.4's doc-time product-surface stamp" | docs/PACKAGING.md §7.4 vs results/release-gate-t1sync-20261221/release-stamp.txt (header + fields) | **DEFECT-FIXED-DOCS** — fix: the §7.4 reconciliation recorded in this PR (a SUPERSEDE-with-pointer banner on §7.4 + the definitional decision: the release identifier of record = release-stamp.txt; §7.4 kept as the historical doc-time state). The decision is recorded in the PR body + the PLAN.md OUTCOME entry — never silent. |

## §8 Public narrative (PACKAGING §8)

| claim | evidence path | status |
|---|---|---|
| The censor mechanics exist | scripts/censor_public.sh present (executable) | VERIFIED |
| §8.1 action-list state | item 1 (gates) DONE — results/release-gate-t1sync-20261221/; item 2 (stamp filled) DONE — release-stamp.txt STAMPED; item 3 (post-merge censor) = PARENT post-merge step (recorded in the post-merge parent-step list); items 4-5 = the regenerated-view mechanics | VERIFIED-WITH-NOTE (a status annotation added to §8.1 in this PR) |
| §8.2's "product anchor" row is STALE (the stale-snapshot drift class) | §8.2 cites 45.16±0.08 / 741.44±8.73 as "the product anchor" — superseded by the T1-sync landing + the 2026-12-21 anchor ratification (the stamped reference pp512 1065.64 / tg128 47.37) | **DEFECT-FIXED-DOCS** — fix: the §8.2 ledger refresh (deliverable 2): the stamped reference as the anchor of record, the old anchor KEPT as stated lineage (old anchor -> the T1 XMX/GEMM lever -> the new ratified anchor; never launder), + the new honest claims (gate certification, capacity frontier, T2 status per the status-tolerant wording, the XUNPACK close, the tok/J rail, the Gate B shipping caveat). |

## OPERATOR.md citation checks (the final-pass verification items)

| claim | evidence path | status |
|---|---|---|
| §1 knob semantics — the #90 gate-chain citations are still accurate: FIRING gate GGML_SYCL_SPARSE_FA (sparse_fa_enabled() returns it ONLY, fattn-sparse.cpp:17-19; caller gate fattn-sparse.cpp:472); VARIANT selector _T (default-ON since #84); BOTH default sites (static-init ggml-sycl.cpp:163 + env-fallback :502); exactly-4-knob census | results/sparse-fa-w4-master-flip/README.md:40,44 (the gate line + the site lines — match the OPERATOR §1 citations exactly); the release-time FIRING-vs-VARIANT recording in results/release-gate-t1sync-20261221/README.md §3 ("FIRING-vs-VARIANT recorded: GGML_SYCL_SPARSE_FA = the FIRING gate (master); GGML_SYCL_SPARSE_FA_T = the VARIANT selector") | VERIFIED — no doc change needed (§1 left as-is) |
| §3 capacity map — the frontier numbers vs the records: f16 <=262,144 / q8_0 286,720 @ 20.44 t/s / q4_0 393,216 @ 17.69 t/s + the 2.0x refutation (524,288 INFEASIBLE np1/np2/np8) | results/kv-quant/README.md + results/kv-q4/README.md §(a) + results/batch-first/README.md (the OPERATOR §3.1/§3.2 cells match the records digit-for-digit — verified in the token check below) | VERIFIED — no doc change needed (§3 left as-is) |
| Form nuance: the eval_harness self-check count — the release-stamp profiles field carries 7/7 (the release-time value) while OPERATOR.md §0's suite description carries 18/18 (the 2026-12-17 lane's child-reported count; the parent repro read 7/7 — the count discrepancy was noted then, both PASS, not a gate) | results/release-gate-t1sync-20261221/release-stamp.txt profiles field; docs/PLAN.md 2026-12-17 13:5xZ-era records (the PR #118 verification note) | VERIFIED-WITH-NOTE (both forms recorded; the release notes cite the stamp's 7/7 as the release-time value) |

## Desk-side self-verification (run before the PR opened)

| check | result |
|---|---|
| Digit-match: every number in the release notes checked against its cited record | 125 (token, source) pairs checked programmatically — ALL MATCH (the one initial miss, tok/J 0.845 vs the baseline record's ~0.85 form, was a FORM split between two committed sources — fixed by attributing both forms to both sources in the release notes §3.4 + the §8.2 ledger) |
| Reference resolution: every repo-relative path reference in the five lane-touched docs | 250 references checked programmatically — ZERO unresolved in the lane's NEW content. The 12 checker flags triage to: brace/wildcard/range shorthands (serve-{...}.yaml, results/t2-*, engine-patches/*/0001-* notations), the pre-existing mid-path line-wrap convention (PACKAGING §4.1's results/2026-12-12-host-tuning-\nbaseline wrap — untouched), and one host-path ref (~/.hermes/scripts/arc-infer-watchdog-actionlog.md — verified present). The forward reference results/t2-confirm-20261221/ (sibling lane in flight) is recorded as expected-pending |
| ASCII discipline | the release notes + the refreshed ledger prose are ASCII (the ±/em-dash forms survive only where they quote existing committed records) |
| Host-free constraint | zero host build/measure/GPU/ssh commands from this lane — every claim above cites committed repo content |

## Defect summary (all found desk-side; fixes docs-only in this PR or recorded)

1. §2 lineage table missing the shipping-stack row (cfba3269f) — FIXED (additive row).
2. §3 "each series with a README provenance" false for int2/fp16m; the int2
   patch lacks the format-patch mail header — FIXED (wording) + RECORDED
   (artifact follow-up named; non-blocking).
3. §4 recipe vs the shipping build's recorded flags — FIXED (additive
   reconciliation note; the stamp's build_flags field is authoritative for
   the shipped instance).
4. §6 trap list missing two operator-facing classes recorded since 2026-12-17
   (the rc=126 exec-bit class; the reasoning-budget smoke artifact) — FIXED
   (two additive rows).
5. §7.4 PENDING fields stale vs the LIVE stamp — FIXED (supersede-with-
   pointer + the definitional decision recorded in the PR body + PLAN OUTCOME).
6. §8.2 stale "product anchor" — FIXED (the ledger refresh; the old anchor
   kept as stated lineage).
7. OPERATOR.md §0.2 port map: "8081 user service" unreconciled with the
   DEPLOYED user-facing instance on :8080 — FIXED in the OPERATOR.md final
   pass (the reconciliation + the user-decision item; see OPERATOR.md §0.2).

No host commands were run; every evidence path above is committed-repo content.