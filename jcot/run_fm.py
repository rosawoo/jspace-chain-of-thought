"""FORECAST-OR-MEMORY runner: behaviour + per-position logit-lens and J-lens readouts.

For each item the four instruction formats (EMIT / COMPOSE / LATE / NONE, see jcot.tasks) are
rendered with the same values, operands, exemplar items and carrier sentences.  Every token of the
final block from the defs line onward is labelled with its segment (defs / written / carrier /
rline / cue) and, at every layer, the candidate-set z-scores under

  * the logit lens            z(norm(h) W_c^T)
  * the J-lens (restricted)   z((J_l^T W_c^T)·h / rms(J_l h) + offsets)   (exact within-candidate
                              ranks for RMSNorm models; see jcot.restricted)

are stored for every candidate value.  Nothing is aggregated here: the pre-registered analysis
(jcot/analyze_fm.py) chooses positions and layers.  Residuals (mean over carrier positions) are
cached for probe baselines.
"""
from __future__ import annotations

import argparse, json, os, time
import torch

from jcot.models import load, encode
from jlens.hooks import ActivationRecorder
from jcot.tasks import (FORMATS, make_fm_set, build_fm_prompt, CARRIERS_DEV, CARRIERS_TEST)

SEGMENTS = ("head", "defs", "written", "carrier", "rline", "cue")


def segment_spans(prompt: str, written: bool, fmt: str, d: int) -> list[tuple[str, int, int]]:
    """(label, char_start, char_end) for each line of the final block (newline belongs to the
    line it ends, so the token '\\n' after the defs is the first 'defs-complete' position)."""
    blk = prompt.rfind("\n\n") + 2
    lines = prompt[blk:].split("\n")
    labels = ["head", "defs"] + (["written"] if written else []) + ["carrier"] * d
    if fmt == "LATE":
        labels.append("rline")
    labels.append("cue")
    assert len(labels) == len(lines), (labels, lines)
    out, c = [], blk
    for lab, ln in zip(labels, lines):
        out.append((lab, c, c + len(ln) + 1))      # include the trailing newline
        c += len(ln) + 1
    return out


def token_labels(tok, prompt: str, spans, n_tokens: int) -> list[str]:
    enc = tok(prompt, add_special_tokens=True, return_offsets_mapping=True)
    shift = n_tokens - len(enc.input_ids)
    assert shift in (0, 1)
    labs = ["prefix"] * n_tokens
    for i, (a, b) in enumerate(enc["offset_mapping"]):
        if b <= a:
            continue
        for lab, s, e in spans:
            if s <= a < e:
                labs[i + shift] = lab
    return labs


class JReadout:
    """Restricted J-lens readout from a fitted file (jcot.fit_restricted)."""

    def __init__(self, path: str, vtype: str, prompts: slice | None = None):
        st = torch.load(path, weights_only=False)
        ids = st["cand_ids"]
        sel = [ids.index(t) for t in st["token_ids"][vtype]]
        rows = st["rows"].float()                       # [P, L-1, K, d]
        sk = st["sketch"].float()                       # [P, L-1, M, d]
        if prompts is not None:
            rows, sk = rows[prompts], sk[prompts]
        self.R = rows.mean(0)[:, sel]                   # [L-1, Kv, d]
        self.S = sk.mean(0)                             # [L-1, M, d]
        self.off = st["offsets"].float()[sel]
        self.kind = st["norm_kind"]
        self.layers = st["layers"]
        self.d = self.R.shape[-1]

    def scores(self, l: int, h: torch.Tensor) -> torch.Tensor:
        """Candidate logits (up to the norm's learned affine, which is folded into the rows)."""
        s = h @ self.R[l].T                             # [n, Kv]
        if self.off.abs().max() > 0 or self.kind == "layernorm":
            # shared scale 1/rms(Jh) via Gaussian sketch: E_m[(s_m . Jh)^2] = ||Jh||^2
            # (for LayerNorm the sketch cotangents are centred, so this is ||P Jh||^2)
            q = (h @ self.S[l].T).pow(2).mean(-1, keepdim=True)
            rms = (q / self.d).sqrt().clamp_min(1e-6)
            s = s / rms + self.off
        return s


def zscore(s: torch.Tensor) -> torch.Tensor:
    return (s - s.mean(-1, keepdim=True)) / s.std(-1, keepdim=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lens", required=True)
    ap.add_argument("--vtypes", default="digits,months")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--d", type=int, default=2)
    ap.add_argument("--written", action="store_true", help="also run the written control")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kshot", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    hf, tok, lm = load(args.model)
    L = lm.n_layers
    carriers = CARRIERS_DEV if args.split == "dev" else CARRIERS_TEST
    json.dump(vars(args) | {"n_layers": L, "d_model": lm.d_model},
              open(os.path.join(args.out, "meta.json"), "w"))
    norm, head = lm._final_norm, lm._lm_head
    from jcot.models import candidate_ids
    wcells = (False, True) if args.written else (False,)
    for vtype in args.vtypes.split(","):
        cand = candidate_ids(tok, vtype)
        Wc = head.weight[cand].float()
        bc = head.bias[cand].float() if getattr(head, "bias", None) is not None else 0.0
        J = JReadout(args.lens, vtype)
        assert J.R.shape[0] == L - 1
        pairs = make_fm_set(vtype, args.n, args.seed, split=args.split, k_shot=args.kshot)
        recs, store = [], []
        t0 = time.time()
        for idx, (it, ex) in enumerate(pairs):
            for written in wcells:
                for fmt in FORMATS:
                    prompt = build_fm_prompt(it, ex, fmt, written, args.d, carriers)
                    ids = encode(tok, prompt)
                    T = ids.shape[1]
                    labs = token_labels(tok, prompt, segment_spans(prompt, written, fmt, args.d), T)
                    pos = [p for p in range(T) if labs[p] not in ("prefix", "head")]
                    # block outputs via hooks (HF's hidden_states[-1] is post-final-norm)
                    with torch.inference_mode(), ActivationRecorder(lm.layers, at=list(range(L))) as rec:
                        out = hf(ids)
                    hs = [rec.activations[l] for l in range(L)]
                    logits = out.logits[0]
                    top10 = logits[pos].topk(10, -1).indices          # own next-token top-10
                    lexical = torch.tensor([[c in row for c in cand] for row in top10.tolist()])
                    zl = torch.zeros(L, len(pos), len(cand))
                    zj = torch.zeros(L, len(pos), len(cand))
                    with torch.inference_mode():
                        for l in range(L):
                            h = hs[l][0, pos].float()
                            zl[l] = zscore(norm(h) @ Wc.T + bc)
                            zj[l] = zscore(J.scores(l, h)) if l < L - 1 else zl[l]
                    car = [i for i, p in enumerate(pos) if labs[p] == "carrier"]
                    res = torch.stack([hs[l][0, [pos[i] for i in car]].float().mean(0)
                                       for l in range(L)])
                    ans = logits[-1, cand]
                    lp = ans.log_softmax(-1)
                    oth = "Q" if it.target == "P" else "P"
                    recs.append(dict(i=idx, vtype=vtype, fmt=fmt, written=written, target=it.target,
                                     xt=it.X[it.target], xo=it.X[oth], r=it.r,
                                     ans={f: it.ans[f] for f in FORMATS},
                                     pred=int(ans.argmax()), acc=int(ans.argmax() == it.ans[fmt]),
                                     lp=lp.tolist(),
                                     mass=float(logits[-1].softmax(-1)[cand].sum()),
                                     labels=[labs[p] for p in pos], T=T))
                    store.append(dict(zl=zl.half(), zj=zj.half(), lex=lexical, res=res.half()))
            if idx % 10 == 0:
                print(f"{vtype} {idx}/{len(pairs)} {time.time()-t0:.0f}s", flush=True)
        with open(os.path.join(args.out, f"{vtype}.jsonl"), "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        torch.save(store, os.path.join(args.out, f"{vtype}_z.pt"))
        import numpy as np
        for fmt in FORMATS:
            sub = [r for r in recs if r["fmt"] == fmt and not r["written"]]
            print(json.dumps(dict(model=args.model, vtype=vtype, fmt=fmt,
                                  acc=float(np.mean([r["acc"] for r in sub])),
                                  p_emit_xt=float(np.mean([r["pred"] == r["xt"] for r in sub])),
                                  mass=float(np.mean([r["mass"] for r in sub])))), flush=True)


if __name__ == "__main__":
    main()
