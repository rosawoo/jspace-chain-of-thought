"""Lag decomposition of the restricted J-lens readout (uses jcot.fit_lag output).

Part A, generic text: on held-out FineWeb prompts (stream indices [28, 28+n), disjoint from the
main fit [0, 24) and the lag fit [24, 28)), for every layer and candidate set, split the centred
candidate scores c = sum_b c_b into lag bins and report
    share_b   = sum ||c_b||^2 / sum ||c||^2-style energy shares (and the cross term),
    cos0      = cosine(c, c_0) (how much of the readout direction the self/lag-0 part explains),
    top1_0    = P[argmax c == argmax c_0], top1_fut = P[argmax c == argmax (c - c_0)].
Part B, task: if --run is given, decompose the EMIT need effect at the last three cue positions
(residuals cached by run_fm2 as res_last [L, 4, d]) additively into lag bins, in units of the
per-item pooled candidate std of the full readout.
"""
from __future__ import annotations

import argparse, json, os
import numpy as np
import torch

from jcot.models import load, candidate_ids
from jcot.fm2 import DOMAINS, readout_values
from jcot.fit_restricted import fineweb_prompts
from jlens.fitting import valid_position_mask
from jlens.hooks import ActivationRecorder


def bin_rows(st, domain, tok):
    ids = st["cand_ids"]
    cand_all = candidate_ids(tok, domain)
    assert st["token_ids"][domain] == cand_all
    rv = readout_values(DOMAINS[domain])
    sel = [ids.index(cand_all[i]) for i in rv]
    R = st["rows"].float()[:, :, :, sel]              # [P, L-1, B, K, d]
    return R.mean(0), rv                               # [L-1, B, K, d]


def part_a(hf, tok, lm, st, domains, n_prompts, max_len=128):
    L = lm.n_layers
    prompts = fineweb_prompts(28 + n_prompts, seed=1234)[28:]
    out = {}
    for dm in domains:
        Rb, rv = bin_rows(st, dm, tok)
        B = Rb.shape[1]
        acc = {"E": np.zeros((L - 1, B + 1)), "cos0": [[] for _ in range(L - 1)],
               "top1_0": [[] for _ in range(L - 1)], "top1_fut": [[] for _ in range(L - 1)]}
        for pr in prompts:
            ids = lm.encode(pr, max_length=max_len)
            m = valid_position_mask(ids.shape[1], skip_first=16)
            with torch.inference_mode(), ActivationRecorder(lm.layers, at=list(range(L - 1))) as rec:
                lm.forward(ids)
            for l in range(L - 1):
                h = rec.activations[l][0][m].float()                     # [n, d]
                cb = torch.einsum("nd,bkd->bnk", h, Rb[l])                # [B, n, K]
                cb = cb - cb.mean(-1, keepdim=True)
                c = cb.sum(0)
                E_tot = float((c ** 2).sum())
                for b in range(B):
                    acc["E"][l, b] += float((cb[b] * c).sum()) / E_tot / len(prompts)   # signed share
                acc["E"][l, B] += 0.0
                c0, cf = cb[0], c - cb[0]
                cos = torch.nn.functional.cosine_similarity(c, c0, dim=-1)
                acc["cos0"][l] += cos.tolist()
                acc["top1_0"][l] += (c.argmax(-1) == c0.argmax(-1)).float().tolist()
                acc["top1_fut"][l] += (c.argmax(-1) == cf.argmax(-1)).float().tolist()
        out[dm] = dict(lag_edges=st["lag_edges"],
                       signed_share=acc["E"][:, :B].tolist(),
                       cos0=[float(np.mean(x)) for x in acc["cos0"]],
                       top1_0=[float(np.mean(x)) for x in acc["top1_0"]],
                       top1_fut=[float(np.mean(x)) for x in acc["top1_fut"]])
    return out


def part_b(run, st, tok, domains):
    from jcot.analyze_fm2 import load as load_run, item_table
    res = {}
    for dm in domains:
        if not os.path.exists(os.path.join(run, f"{dm}_z.pt")):
            continue
        meta, cells, patches, store = load_run(run, dm)
        Rb, rv = bin_rows(st, dm, tok)                                    # [L-1, B, K, d]
        by = item_table(cells, store)
        B = Rb.shape[1]
        L1 = Rb.shape[0]
        per = {back: [] for back in (1, 2, 3)}
        for i, cl in by.items():
            if ("EMIT", "P") not in cl or ("EMIT", "Q") not in cl:
                continue
            rP, sP = cl[("EMIT", "P")]
            rQ, sQ = cl[("EMIT", "Q")]
            cP, cQ = rv.index(rP["xP"]), rv.index(rP["xQ"])
            for back in (1, 2, 3):
                hP = sP["res_last"][:, 4 - back].float()[:L1]             # [L-1, d]
                hQ = sQ["res_last"][:, 4 - back].float()[:L1]
                sbP = torch.einsum("ld,lbkd->lbk", hP, Rb)
                sbQ = torch.einsum("ld,lbkd->lbk", hQ, Rb)
                sbP = sbP - sbP.mean(-1, keepdim=True)
                sbQ = sbQ - sbQ.mean(-1, keepdim=True)
                sig = 0.5 * (sbP.sum(1).std(-1) + sbQ.sum(1).std(-1))     # [L-1]
                eff = 0.5 * ((sbP[:, :, cP] - sbQ[:, :, cP]) + (sbQ[:, :, cQ] - sbP[:, :, cQ]))
                per[back].append((eff / sig[:, None]).numpy())            # [L-1, B]
        res[dm] = {f"pos-{b}": dict(mean=np.mean(v, 0).tolist(),
                                    se=(np.std(v, 0, ddof=1) / np.sqrt(len(v))).tolist(), n=len(v))
                   for b, v in per.items() if v}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lag", required=True)
    ap.add_argument("--run", default=None)
    ap.add_argument("--domains", default="months,letters")
    ap.add_argument("--n-prompts", type=int, default=8)
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--lens", default=None, help="24-prompt restricted lens, to check agreement with the lag total")
    args = ap.parse_args()
    hf, tok, lm = load(args.model, dtype=getattr(torch, args.dtype))
    st = torch.load(args.lag, weights_only=False)
    assert st["model"] == args.model
    doms = args.domains.split(",")
    res = {"model": args.model, "lag_edges": st["lag_edges"],
           "fineweb": part_a(hf, tok, lm, st, doms, args.n_prompts)}
    if args.run:
        res["task"] = part_b(args.run, st, tok, doms)
    if args.lens:
        # agreement of the lag lens (4 prompts, binned, summed over bins) with the readout lens (24 prompts):
        # per layer, median over candidates of the cosine between candidate-centred rows
        lz = torch.load(args.lens, weights_only=False)
        res["agree"] = {}
        for dm in doms:
            Rb, rv = bin_rows(st, dm, tok)
            tot = Rb.sum(1)                                                 # [L-1, K, d]
            sel = [lz["cand_ids"].index(lz["token_ids"][dm][i]) for i in rv]
            RL = lz["rows"].float().mean(0)[:, sel]                         # [L-1, K, d]
            A, B_ = tot - tot.mean(1, keepdim=True), RL - RL.mean(1, keepdim=True)
            res["agree"][dm] = torch.nn.functional.cosine_similarity(A, B_, dim=-1).median(-1).values.tolist()
            print(dm, "lag-total vs readout lens cosine (L/4, L/2, 3L/4):",
                  [round(res["agree"][dm][l], 3) for l in (len(RL) // 4, len(RL) // 2, 3 * len(RL) // 4)])
    json.dump(res, open(args.out, "w"))
    for dm, r in res["fineweb"].items():
        L = len(r["cos0"])
        print(dm, "signed share by bin (layers L/4, L/2, 3L/4):",
              [[round(x, 2) for x in r["signed_share"][l]] for l in (L // 4, L // 2, 3 * L // 4)])
        print(dm, "top1 agree lag0:", [round(r["top1_0"][l], 2) for l in range(0, L, max(1, L // 8))])
    if "task" in res:
        for dm, r in res["task"].items():
            for k, v in r.items():
                m = np.array(v["mean"])
                print(dm, k, "late-layer need by bin:", np.round(m[-4:], 2).tolist())


if __name__ == "__main__":
    main()
