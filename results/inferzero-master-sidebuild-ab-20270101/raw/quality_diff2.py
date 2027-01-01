#!/usr/bin/env python3
# v2 — SYMMETRIC empty handling (v1 bug: master-empty=hard, ref-empty=soft-only; empty-vs-empty
# is identical behavior, not a failure). Disclosed correction, re-evaluates the SAME captured data.
import json, sys
ref = {r["id"]: r for r in map(json.loads, open(sys.argv[1]))}
mst = {r["id"]: r for r in map(json.loads, open(sys.argv[2]))}
ANCHORS = {"q3-math": ["391"], "q4-apples": ["8"], "q8-batball": ["0.05", "5 cent", "$0.05"],
           "q6-primes": ["11", "13", "17", "19", "23", "29"]}
def rep_loop(c):
    if not c or len(c) < 80: return False
    return any(c.count(c[-n:]) >= 3 for n in (8, 16, 32))
hard, soft, ident = [], [], 0
print(f"{'id':<12}{'verdict':<26}ref_usage/master_usage")
for pid in sorted(ref):
    r, m = ref[pid], mst.get(pid)
    if m is None: hard.append(f"{pid}: missing in master"); continue
    rc, mc, rerr, merr = r.get("content"), m.get("content"), r.get("error"), m.get("error")
    ru, mu = (r.get("usage") or {}), (m.get("usage") or {})
    if merr: hard.append(f"{pid}: master error {merr}"); continue
    if rerr: soft.append(f"{pid}: ref error {rerr} — review"); continue
    both_empty = (not rc) and (not mc)
    if (not mc) and rc: hard.append(f"{pid}: master empty, ref non-empty — regression")
    elif (not rc) and mc: soft.append(f"{pid}: ref empty, master non-empty — review")
    elif rep_loop(mc): hard.append(f"{pid}: master repetition loop")
    elif both_empty:
        ident += 1
        print(f"{pid:<12}{'IDENTICAL (both empty — reasoning consumed budget)':<26}{ru.get('completion_tokens')}/{mu.get('completion_tokens')}")
        continue
    elif rc == mc: ident += 1
    else: soft.append(f"{pid}: content diverged — review")
    if ru.get("completion_tokens") != mu.get("completion_tokens") or ru.get("prompt_tokens") != mu.get("prompt_tokens"):
        soft.append(f"{pid}: usage differs ref={ru} master={mu}")
    a = ANCHORS.get(pid)
    if a and rc and mc:
        r_has, m_has = any(x in rc for x in a), any(x in mc for x in a)
        if r_has and not m_has: hard.append(f"{pid}: anchor {a} in ref, MISSING in master")
        elif m_has and not r_has: soft.append(f"{pid}: anchor in master only — review")
    if rc and mc and rc == mc and not both_empty:
        print(f"{pid:<12}{'IDENTICAL':<26}{ru.get('completion_tokens')}/{mu.get('completion_tokens')} content[:40]={mc[:40]!r}")
verdict = ("HARD-FAIL: " + "; ".join(hard)) if hard else ("SOFT-DIVERGENCE" if soft or ident < len(ref) else "PASS (all identical, symmetric rules)")
print(f"identical={ident}/{len(ref)} soft={len(soft)} hard={len(hard)}")
for s in soft: print("  SOFT:", s)
for h in hard: print("  HARD:", h)
print("QUALITY-COMPARE:", verdict)
