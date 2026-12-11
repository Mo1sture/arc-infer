#!/usr/bin/env python3
"""Build the Gitea PR payload JSON for the w4-impl lane (no token in this file)."""
import json

DRAFT = "results/sparse-fa-w4-impl/PR-description-draft.md"
OUT = "/tmp/w4_pr_payload.json"

body = open(DRAFT).read()
lines = body.split("\n")
if lines[0].startswith("# PR description draft"):
    body = "\n".join(lines[1:]).lstrip("\n")

title = ("sparse-fa-w4-impl: W4-class T>1-capable (multi-stream) sparse-FA selection+gather "
         "IMPLEMENTATION — Strategy A landed, WI-0 GO, WI-2(a) structural win (firing 6.25% -> ~100% "
         "of (1,ns) concurrent steps), WI-2(b) op-level -64% at 32k (no F-EP2 inversion), "
         "WI-2(c) VERDICT-GRADE E2E POSITIVE (C3 +13.44% / C4 +18.75% at 32k; 8k neutral), "
         "WI-3 PASS (4/4 determinism identity), WI-4 adoption hold (default OFF)")

payload = {"title": title, "body": body, "head": "sparse-fa/w4-impl", "base": "master"}
with open(OUT, "w") as f:
    f.write(json.dumps(payload))
print("payload built, body chars:", len(body), "title chars:", len(title))