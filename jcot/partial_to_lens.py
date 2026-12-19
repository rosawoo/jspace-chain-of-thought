"""Turn a fit_restricted .partial checkpoint into a (smaller-P) lens file, for pilots only."""
import sys, torch, transformers
from jcot.models import candidate_ids

part, model, vtypes, out = sys.argv[1], sys.argv[2], sys.argv[3].split(","), sys.argv[4]
st = torch.load(part, weights_only=False)
n = st["next"]
tok = transformers.AutoTokenizer.from_pretrained(model)
tid = {v: candidate_ids(tok, v) for v in vtypes}
cand = [t for v in vtypes for t in tid[v]]
assert st["rows"].shape[2] == len(cand)
torch.save(dict(model=model, token_ids=tid, cand_ids=cand, offsets=torch.zeros(len(cand)),
                norm_kind="rmsnorm", layers=list(range(st["rows"].shape[1])),
                rows=st["rows"][:n], sketch=st["sk"][:n], n_valid=st["nvalid"][:n], pilot=True), out)
print("prompts", n)
