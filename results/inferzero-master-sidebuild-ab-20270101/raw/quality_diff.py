#!/usr/bin/env python3
import json, sys
ref = {r["id"]: r for r in map(json.loads, open(sys.argv[1]))}
mst = {r["id"]: r for r in map(json.loads, open(sys.argv[2]))}
ANCHORS = {"q3-math": ["391"], "q4-apples": ["8"], "q8-batball": ["0.05", "5 cent", "$0.05"],
           "q6-primes": ["11", "13", "17", "19", "23", "29"]}
def rep_loop(c):
    if not c or len(c) < 80: return False
    return any(c.count(c[-n:]) >= 3 for n in (8, 16, 32))
hard = []; soft = []; ident = 0
print(f"{'id':<12}{'match':<7}{'ref[:70]':<72}master[:70]")
for pid in ref:
    r, m = ref[pid], mst.get(pid)
    if m is None:
        hard.append(f"{pid}: missing in master capture"); continue
    rc, mc = r.get("content"), m.get("content")
    rerr, merr = r.get("error"), m.get("error")
    if merr or not mc: hard.append(f"{pid}: master error/empty ({merr})"); continue
    if rerr or not rc: soft.append(f"{pid}: reference error/empty — review"); continue
    if rep_loop(mc): hard.append(f"{pid}: master repetition loop")
    same = (rc == mc)
    ident += same
    a = ANCHORS.get(pid)
    if a:
        r_has = any(x in (rc or "") for x in a)
        m_has = any(x in mc for x in a)
        if m_has and not r_has: soft.append(f"{pid}: master has anchor, ref does not — review")
        if r_has and not m_has: hard.append(f"{pid}: anchor {a} present in ref, MISSING in master")
    print(f"{pid:<12}{('YES' if same else 'no'):<7}{(rc or '')[:70]!r:<72}{mc[:70]!r}")
    if not same: soft.append(f"{pid}: diverged (both non-empty) — review content")
verdict = "HARD-FAIL: " + "; ".join(hard) if hard else ("SOFT-DIVERGENCE" if soft or ident < len(ref) else "PASS (all identical)")
print(f"identical={ident}/{len(ref)} soft={len(soft)} hard={len(hard)}")
for s in soft: print("  SOFT:", s)
for h in hard: print("  HARD:", h)
print("QUALITY-COMPARE:", verdict)
