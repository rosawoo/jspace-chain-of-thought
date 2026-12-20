"""Per-model check of the head decomposition the restricted estimator relies on:
model logits for candidate tokens at real positions must equal  (C h) / rms(h) + offsets
up to one positive scalar shared by all tokens (C, offsets from jcot.restricted.head_cotangents,
h = final block output).  Prints max relative error after fitting that single scalar."""
import sys, torch
from jcot.models import load, encode, candidate_ids
from jcot.restricted import head_cotangents
from jlens.hooks import ActivationRecorder

name = sys.argv[1]
dtype = getattr(torch, sys.argv[2]) if len(sys.argv) > 2 else torch.float32
hf, tok, lm = load(name, dtype=dtype)
L = lm.n_layers
cand = candidate_ids(tok, "months") + candidate_ids(tok, "letters")
C, off, kind = head_cotangents(lm, cand)
ids = encode(tok, "The year has twelve months. P is the month after March, so the answer is")
with torch.inference_mode(), ActivationRecorder(lm.layers, at=[L - 1]) as rec:
    logits = hf(ids).logits[0].float()
h = rec.activations[L - 1][0].float()
eps = getattr(lm._final_norm, "variance_epsilon", getattr(lm._final_norm, "eps", 1e-6))
if kind == "rmsnorm":
    scale = torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
else:
    hc = h - h.mean(-1, keepdim=True)
    scale = torch.rsqrt(hc.pow(2).mean(-1, keepdim=True) + eps)
pred = (h @ C.T) * scale + off
true = logits[:, cand]
a = float((pred * true).sum() / (pred * pred).sum())          # shared positive scalar
err = float(((a * pred - true).abs().max()) / true.abs().max())
print(f"{name} kind={kind} scalar={a:.6f} max_rel_err={err:.2e}")
assert a > 0 and err < (2e-2 if dtype == torch.bfloat16 else 1e-4), err
