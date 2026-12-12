#!/usr/bin/env python3
"""w4ext_select.py — PIT-CHECK 1: recompute campaign cell selection from the
frontier sweep CSV (script, not eyeballs — PREREG.md §1 save point 4).

Reads <OUT>/frontier_index.csv, applies the PREREG §3 priority rules to the
FEASIBLE cells only, and prints the CELLS string for w4ext_campaign.sh in
execution order (P0 first). Time-pressure drops are the campaign script's
job (per-cell TIME-DROP rule); this selector only orders + filters.

Usage: w4ext_select.py <FRONTIER_OUT_DIR> [<FRONTIER_OUT_DIR2> ...]
Output: one line  CELLS="C_cont:2:32768 C_ext1:2:65536 ..."

ADDENDUM rule (stamped in PREREG.md §3 addendum, 2026-12-12 ~08:3xZ, post
sweep-1): when NO np8-feasible grid cell exists AND the np4@64k fallback is
infeasible, the np8+ stacking question is only answerable at the 8k class
(where the +8.6% batch-capacity finding lives) — addendum cells C_stack8
(np8@8k) + C_stack4 (np4@8k, same-window control for the stacking ledger)
are selected IFF the sweep-2 frontier dirs stamp them FEASIBLE (measured,
never extrapolated).
"""
import csv
import sys


def main():
    feas = {}
    for out in sys.argv[1:]:
        for r in csv.reader(open(f"{out}/frontier_index.csv")):
            if len(r) < 17 or r[0] == "label":
                continue
            label, np_, ctxs, verdict = r[0], r[1], r[2], r[16]
            feas[label] = (int(np_), int(ctxs), verdict.startswith("FEASIBLE"))
    print(f"# frontier classes: " + " ".join(
        f"{k}={'F' if v[2] else 'X'}" for k, v in sorted(feas.items())), file=sys.stderr)

    cells = []
    # P0 C_cont: 32k x 2 (instrument validation vs #82 C3)
    if feas.get("F32_2", (0, 0, False))[2]:
        cells.append(("C_cont", 2, 32768))
    # P1 C_ext1: 64k x 2 (primary extension cell)
    if feas.get("F64_2", (0, 0, False))[2]:
        cells.append(("C_ext1", 2, 65536))
    # P2 C_ext2: 140k x 2 (headline; only if F140_2 FEASIBLE)
    if feas.get("F140_2", (0, 0, False))[2]:
        cells.append(("C_ext2", 2, 143360))
    # P3 C_stack: np8 at the largest feasible np8 total; else np4@64k fallback;
    # else the 8k-class ADDENDUM (stamped — see module docstring)
    np8_candidates = sorted(
        (k for k in feas if k.endswith("_8") and feas[k][2] and not k.startswith("F08")),
        key=lambda k: feas[k][1], reverse=True)
    if np8_candidates:
        k = np8_candidates[0]
        cells.append(("C_stack", feas[k][0], feas[k][1]))
    elif feas.get("F64_4", (0, 0, False))[2]:
        cells.append(("C_stack", 4, 65536))
    elif feas.get("F08_8", (0, 0, False))[2]:
        cells.append(("C_stack8", 8, 8192))
        if feas.get("F08_4", (0, 0, False))[2]:
            cells.append(("C_stack4", 4, 8192))
        print("# ADDENDUM: 8k-class stacking cells selected (np8 grid cells infeasible)", file=sys.stderr)
    # P4 C_int: 96k x 2 (interpolation)
    if feas.get("F96_2", (0, 0, False))[2]:
        cells.append(("C_int", 2, 98304))

    if not cells:
        print("# NO FEASIBLE CAMPAIGN CELLS — frontier closed negative", file=sys.stderr)
        sys.exit(1)
    print(" ".join(f"{c}:{np_}:{ctx}" for c, np_, ctx in cells))


if __name__ == "__main__":
    main()
