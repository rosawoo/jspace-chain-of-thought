"""Pilot / experiment runner for the OFFLOAD task: behaviour + logit-lens readout + residual cache.

Per (item, written, d) cell:
  acc        argmax over the value-type candidate set at the answer slot == Y
  bind_err   argmax == Y_other (answered with the unneeded variable)
  ll_mi[l]   logit-lens need-dependence at layer l: mean over readout positions of
             z(X_needed) - z(X_unneeded), z standardised over the candidate set (scale-free)
  n_pos      readout positions kept (excluding positions where either value is in the model's
             own top-10 next-token prediction)
Residual cache (fp16): per layer, mean residual over kept readout positions, and the residual at
the answer position.  Saved for probes / J-lens readouts without recomputation.
"""
from __future__ import annotations

import argparse, json, os, time
import torch

from jcot.models import load, encode, candidate_ids, char_span_to_tokens
from jcot.tasks import make_offload_set, build_prompt, CARRIERS_DEV, CARRIERS_TEST


def readout_start_char(prompt: str, written: bool) -> int:
    """Char index of the newline that ends the defs line (unwritten) or the written line."""
    blk = prompt.rfind("\n\n") + 2
    lines_start = blk
    nl = blk
    k = 2 if written else 1          # line 0 = query, 1 = defs, 2 = written line
    for _ in range(k + 1):
        nl = prompt.index("\n", nl + 1) if _ else prompt.index("\n", lines_start)
    return nl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--vtypes", default="digits,months")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--ds", default="0,2")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--qend", action="store_true")
    ap.add_argument("--kshot", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    hf, tok, lm = load(args.model)
    L = lm.n_layers
    carriers = CARRIERS_DEV if args.split == "dev" else CARRIERS_TEST
    ds = [int(x) for x in args.ds.split(",")]
    meta = {"model": args.model, "split": args.split, "seed": args.seed, "n": args.n, "ds": ds,
            "n_layers": L, "d_model": lm.d_model}
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"))
    norm, head = lm._final_norm, lm._lm_head
    for vtype in args.vtypes.split(","):
        cand = candidate_ids(tok, vtype)
        Wc = head.weight[cand].float()
        bc = head.bias[cand].float() if getattr(head, "bias", None) is not None else None
        pairs = make_offload_set(vtype, args.n, args.seed, split=args.split, k_shot=args.kshot)
        recs, cache = [], []
        t0 = time.time()
        for idx, (it, ex) in enumerate(pairs):
            for written in (False, True):
                for d in ds:
                    prompt = build_prompt(it, written, d, ex, carriers, qend=args.qend)
                    ids = encode(tok, prompt)
                    start = char_span_to_tokens(tok, prompt, readout_start_char(prompt, written))
                    with torch.inference_mode():
                        out = hf(ids, output_hidden_states=True)
                    hs = out.hidden_states            # L+1 tensors [1, T, d]; hs[l+1] = block l output
                    logits = out.logits[0]
                    T = ids.shape[1]
                    nxt = logits[:-1].topk(10, dim=-1).indices   # model's own next-token top-10
                    xn = it.X[it.needed]; xu = it.X["Q" if it.needed == "P" else "P"]
                    tn, tu = cand[xn], cand[xu]
                    pos = [p for p in range(start, T - 1)
                           if tn not in nxt[p].tolist() and tu not in nxt[p].tolist()]
                    ans = logits[-1, cand]
                    am = int(ans.argmax())
                    ll_mi = []
                    res_mean = torch.zeros(L, lm.d_model)
                    res_last = torch.zeros(L, lm.d_model)
                    for l in range(L):
                        h = hs[l + 1][0]
                        if pos:
                            hn = norm(h[pos].to(Wc.dtype))
                            s = hn @ Wc.T + (bc if bc is not None else 0)
                            z = (s - s.mean(-1, keepdim=True)) / s.std(-1, keepdim=True)
                            ll_mi.append(float((z[:, xn] - z[:, xu]).mean()))
                            res_mean[l] = h[pos].float().mean(0)
                        else:
                            ll_mi.append(float("nan"))
                        res_last[l] = h[-1].float()
                    recs.append(dict(i=idx, vtype=vtype, written=written, d=d, needed=it.needed,
                                     xn=xn, xu=xu, Y=it.Y, Yo=it.Y_other, pred=am,
                                     acc=int(am == it.Y), bind_err=int(am == it.Y_other),
                                     p_ans=float(ans.log_softmax(-1)[it.Y]),
                                     mass=float(out.logits[0, -1].softmax(-1)[cand].sum()),
                                     n_pos=len(pos), n_span=T - 1 - start, T=T, ll_mi=ll_mi))
                    cache.append(torch.stack([res_mean, res_last]).half())
            if idx % 20 == 0:
                print(f"{vtype} {idx}/{len(pairs)} {time.time()-t0:.0f}s", flush=True)
        with open(os.path.join(args.out, f"{vtype}.jsonl"), "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        torch.save(torch.stack(cache), os.path.join(args.out, f"{vtype}_resid.pt"))
        # quick summary
        import numpy as np
        for written in (False, True):
            for d in ds:
                sub = [r for r in recs if r["written"] == written and r["d"] == d]
                mi = np.nanmean([np.nanmean(r["ll_mi"][L // 3: 5 * L // 6]) for r in sub])
                print(json.dumps(dict(model=args.model, vtype=vtype, written=written, d=d,
                                      acc=np.mean([r["acc"] for r in sub]),
                                      bind_err=np.mean([r["bind_err"] for r in sub]),
                                      mass=np.mean([r["mass"] for r in sub]),
                                      ll_mi_mid=float(mi))), flush=True)


if __name__ == "__main__":
    main()
