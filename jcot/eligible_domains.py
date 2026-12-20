"""Domains in which a model passes the v3.2 eligibility rule for the bare design (EMIT accuracy > chance + 0.20),
from results_v2/bare/<tag>/summary_<domain>.json.  Prints a comma-separated list (empty if none)."""
import json, os, sys

CHANCE = {"months": 1 / 12, "letters": 1 / 22}
tag = sys.argv[1]
ok = []
for d in CHANCE:
    f = f"results_v2/bare/{tag}/summary_{d}.json"
    if os.path.exists(f):
        b = json.load(open(f))["behaviour"]
        if 0.5 * (b["EMIT/P"]["acc"] + b["EMIT/Q"]["acc"]) > CHANCE[d] + 0.20:
            ok.append(d)
print(",".join(ok))
