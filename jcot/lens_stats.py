"""Split-half reliability of restricted lens rows: per layer and domain, the median over readout
candidates of the cosine between candidate-centred rows fit on prompts [0, P/2) and [P/2, P).
Usage: python -m jcot.lens_stats <lens.pt> <out.json>"""
import json, sys
import torch
from jcot.fm2 import DOMAINS, readout_values

st = torch.load(sys.argv[1], weights_only=False)
R = st["rows"].float()
P = R.shape[0]
out = {"model": st["model"], "n_prompts": P, "domains": {}}
for dm, ids in st["token_ids"].items():
    if dm not in DOMAINS:
        continue
    sel = [st["cand_ids"].index(ids[i]) for i in readout_values(DOMAINS[dm])]
    A, B = R[: P // 2].mean(0)[:, sel], R[P // 2:].mean(0)[:, sel]
    A, B = A - A.mean(1, keepdim=True), B - B.mean(1, keepdim=True)
    c = torch.nn.functional.cosine_similarity(A, B, dim=-1).median(-1).values
    out["domains"][dm] = [round(float(x), 4) for x in c]
json.dump(out, open(sys.argv[2], "w"))
print({k: [v[len(v) // 4], v[len(v) // 2], v[3 * len(v) // 4]] for k, v in out["domains"].items()})
