#!/usr/bin/env python3
"""verdict_calc.py — compute the D8-banded verdict block for the imatrix-retry lane.

Inputs (host t2r/ evidence, scp'd back or run on host):
  S5/ppl_t2r.json, S5/ppl_ud.json, S5/compare_t2r_vs_ud.json, S5/summary.txt,
  imatrix_resume_summary.json (coverage + blk40 + type-file decision)
Output: the verdict block (stamped numbers) for the record — Δ', band class,
spread/uniformity comparison, UD-control validity, coverage scope.

Bands (DECISION-RULES.md D8, pre-registered):
  Δ' <= +3.0%            -> CLOSED-YES
  +3.0% < Δ' <= +8.0%    -> PARTIAL-CLOSE
  Δ' > +8.0%             -> CLOSED-STRUCTURAL (coverage refuted as limiter)
  INCONCLUSIVE           -> only: measured coverage < 50%, or arms failed,
                            or UD control invalid (outside 1.100-1.110 class)
Usage: verdict_calc.py <t2r_dir>
"""
import json
import sys

ANCHORS = {
    "tier1_no_imatrix": ("1.2379", 0.04587, "+12.2% (cross-window, tier-1 §8)"),
    "t2_12pct_same_window": ("1.2448", 0.04997, "+12.76% same-window (merged #67, 12.3%/11.45% coverage)"),
    "ud_refs": ("1.1028-1.1039", None, "UD recorded refs + merged same-window control"),
}
UD_VALID = (1.100, 1.110)


def ppl_numbers(path):
    d = json.load(open(path))
    chk = [c for c in d["checks"] if c["name"] == "ppl_parse"][0]["numbers"]
    return d, chk


def main():
    root = sys.argv[1]
    out = {}
    d_t2r, n_t2r = ppl_numbers(f"{root}/s5/ppl_t2r.json")
    d_ud, n_ud = ppl_numbers(f"{root}/s5/ppl_ud.json")
    cmp_d = json.load(open(f"{root}/s5/compare_t2r_vs_ud.json"))
    cmp_c = [c for c in cmp_d["checks"] if c["name"] == "ppl_delta"][0]
    summ = json.load(open(f"{root}/imatrix_resume_summary.json"))

    p_t2r = float(n_t2r["final_ppl"])
    p_ud = float(n_ud["final_ppl"])
    delta = (p_t2r - p_ud) / p_ud * 100.0

    out["ppl_t2r"] = p_t2r
    out["ppl_t2r_unc"] = float(n_t2r["final_unc"])
    out["ppl_ud"] = p_ud
    out["ppl_ud_unc"] = float(n_ud["final_unc"])
    out["delta_pct_samewindow"] = round(delta, 2)
    out["compare_verdict"] = cmp_c["status"]
    out["compare_rel_delta"] = cmp_c["numbers"].get("rel_delta")

    # UD-control validity (D8)
    out["ud_control_valid"] = bool(UD_VALID[0] <= p_ud <= UD_VALID[1])
    out["ud_control_note"] = (f"{p_ud:.4f} inside {UD_VALID} class"
                              if out["ud_control_valid"] else
                              f"OUTSIDE {UD_VALID} class — window/protocol note + re-run judgment REQUIRED")

    # coverage scope (D8: every verdict stamp carries measured coverage)
    out["coverage_mode"] = summ.get("mode")
    out["coverage_C_final_tokens"] = summ.get("C_final_tokens")
    out["coverage_pct_corpus"] = summ.get("coverage_pct_of_corpus")
    out["walk_n"] = summ.get("walk_n")
    legs = summ.get("legs", [])
    out["legs"] = len(legs) if isinstance(legs, list) else legs  # orchestrator writes a list; tolerate int
    out["blk40"] = summ.get("blk40", {}).get("any_routed")
    out["type_file"] = summ.get("type_file_decision")

    # band classification (D8) — INCONCLUSIVE overrides on coverage<50% or invalid control
    cov = summ.get("coverage_pct_of_corpus")
    if not out["ud_control_valid"]:
        band = "INCONCLUSIVE (UD control invalid)"
    elif cov is not None and cov < 50.0:
        band = f"INCONCLUSIVE (measured coverage {cov}% < 50% floor)"
    elif delta <= 3.0:
        band = "CLOSED-YES"
    elif delta <= 8.0:
        band = "PARTIAL-CLOSE"
    else:
        band = "CLOSED-STRUCTURAL"
    out["band"] = band

    # spread / uniformity (secondary metric): per-chunk PPLs if present
    def chunks_of(n):
        ch = n.get("chunks")
        return ch
    out["t2r_chunks"] = chunks_of(n_t2r)
    out["ud_chunks"] = chunks_of(n_ud)
    out["spread_reference"] = {"t2_12pct": 0.0400, "tier1": 0.087, "ud": "0.0006-0.0011"}

    # vs anchors
    out["vs_anchors"] = {
        "tier1_no_imatrix_pct": round((p_t2r - 1.2379) / 1.1032 * 100.0, 2) if False else None,
        "note": "tier-1 anchor is cross-window (+12.2% recorded); same-window anchors: merged T2 +12.76% (1.2448 vs 1.1039)",
        "delta_change_vs_12pct_pp": round(delta - 12.76, 2),
    }

    print(json.dumps(out, indent=1))
    # human-readable verdict block
    print("\n=== VERDICT BLOCK (D8) ===")
    print(f"PPL T2R = {p_t2r:.4f} ± {out['ppl_t2r_unc']:.5f} | UD control = {p_ud:.4f} ± {out['ppl_ud_unc']:.5f}")
    print(f"Δ' same-window = {delta:+.2f}%  (merged 12.3%-coverage verdict: +12.76%; tier-1 prior: +12.2%)")
    print(f"coverage scope: mode={out['coverage_mode']} C_final={out['coverage_C_final_tokens']} "
          f"= {out['coverage_pct_corpus']}% of corpus; walks={out['walk_n']} legs={out['legs']}")
    print(f"blk.40 routed at final coverage: {out['blk40']} (type_file={out['type_file']})")
    print(f"UD control valid: {out['ud_control_valid']} ({out['ud_control_note']})")
    print(f"BAND: {band}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
