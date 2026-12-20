"""Pre-registered rule of addendum v3.6 for the transplant relation: among {before, two_after, two_before},
the relation with the highest minimum (over the two domains) dev-split accuracy; Part C runs only in domains
whose dev accuracy for it exceeds chance + 0.20.  Prints '<rel> <domain,domain>' or 'none'."""
import json, sys

CHANCE = {"months": 1 / 12, "letters": 1 / 22}
res = json.load(open(sys.argv[1]))
cands = [r for r in ("before", "two_after", "two_before") if all(f"{d}/{r}" in res for d in CHANCE)]
best = max(cands, key=lambda r: min(res[f"{d}/{r}"]["acc"] for d in CHANCE))
doms = [d for d in CHANCE if res[f"{d}/{best}"]["acc"] > CHANCE[d] + 0.20]
print(f"{best} {','.join(doms)}" if doms else "none")
