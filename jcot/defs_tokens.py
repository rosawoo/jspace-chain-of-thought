"""Post hoc: readouts at the needed definition's own tokens (operand On, post-operand Pn).

For a run of jcot.run_fm2 (main/bare/copy), per item and late layers [3L/4, L):
  N_S(k) = 1/2 [ (Z_{P asked}[S_P](X_P+k) - Z_{Q asked}[S_P](X_P+k))
               + (Z_{Q asked}[S_Q](X_Q+k) - Z_{P asked}[S_Q](X_Q+k)) ]
  where S_v are the tokens S (On or Pn) of variable v's definition (same absolute positions in both
  prompts, which are token-identical there);
  D_S(k) = mean_v 1/2 [ (Z_{v}[S_v](X_v+k) - Z_{cf v}[S_v](X_v+k)) + (Z_{cf v}[S_v](X*+k) - Z_{v}[S_v](X*+k)) ]
  with v asked in both prompts (operand-counterfactual contrast).
Writes <run>/defs_tokens_<domain>.json.
"""
from __future__ import annotations

import argparse, json, os
import numpy as np
import torch
import transformers

import jcot.fm2 as fm2
from jcot.fm2 import DOMAINS, make_set, build, counterfactual, readout_values
from jcot.models import encode
from jcot.locate_fm2 import token_sets
from jcot.analyze_fm2 import load, item_table, col, boot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--domains", default="months,letters")
    args = ap.parse_args()
    meta = json.load(open(os.path.join(args.run, "meta.json")))
    fm2.STYLE = meta.get("style", "std")
    tok = transformers.AutoTokenizer.from_pretrained(meta["model"])
    L = meta["n_layers"]
    hi = (3 * L) // 4
    for domain in args.domains.split(","):
        if not os.path.exists(os.path.join(args.run, f"{domain}_z.pt")):
            continue
        _, cells, _, store = load(args.run, domain)
        by = item_table(cells, store)
        dom = DOMAINS[domain]
        rv = readout_values(dom)
        items = make_set(domain, meta["n"], meta["seed"], meta["split"], k_shot=meta["kshot"], d=meta["d"])
        res = {"model": meta["model"], "style": fm2.STYLE, "domain": domain}
        for lens in ("zj", "zl"):
            for seg in ("On", "Pn"):
                N = {k: [] for k in range(-2, 3)}
                D = {k: [] for k in range(-2, 3)}
                for i, cl in by.items():
                    p = items[i]
                    if ("EMIT", "P") not in cl or ("EMIT_CF", "P") not in cl:
                        continue
                    Z, pos = {}, {}
                    sets = {}
                    for (out, need), (r, s) in cl.items():
                        if out not in ("EMIT", "EMIT_CF"):
                            continue
                        Z[(out, need)] = s[lens].float().numpy()            # [L, n_pos, K]
                        pos[(out, need)] = {q: j for j, q in enumerate(r["pos"])}
                    ok = True
                    for v in ("P", "Q"):
                        prompt = build(p, "EMIT", v)
                        T = encode(tok, prompt).shape[1]
                        S, good = token_sets(tok, prompt, T, p.item, v, meta["d"])
                        pc, _ = counterfactual(p, v, f"{meta['split']}-{meta['seed']}-{i}")
                        Sc, _ = token_sets(tok, build(pc, "EMIT", v), T, pc.item, v, meta["d"])
                        if not good or Sc[seg] != S[seg]:
                            ok = False
                        sets[v] = S[seg]
                    if not ok:
                        continue
                    r0 = cl[("EMIT", "P")][0]
                    X = {"P": r0["xP"], "Q": r0["xQ"]}
                    Xcf = {"P": cl[("EMIT_CF", "P")][0]["xP"], "Q": cl[("EMIT_CF", "Q")][0]["xQ"]}

                    def z(cell, v, kcol):
                        js = [pos[cell][q] for q in sets[v]]
                        return Z[cell][hi:, js, kcol].mean()

                    for k in N:
                        cP, cQ = col(rv, dom, X["P"], k), col(rv, dom, X["Q"], k)
                        if cP is not None and cQ is not None:
                            N[k].append((i, 0.5 * ((z(("EMIT", "P"), "P", cP) - z(("EMIT", "Q"), "P", cP))
                                                   + (z(("EMIT", "Q"), "Q", cQ) - z(("EMIT", "P"), "Q", cQ)))))
                        dd = []
                        for v in ("P", "Q"):
                            a, b = col(rv, dom, X[v], k), col(rv, dom, Xcf[v], k)
                            if a is None or b is None:
                                break
                            dd.append(0.5 * ((z(("EMIT", v), v, a) - z(("EMIT_CF", v), v, a))
                                             + (z(("EMIT_CF", v), v, b) - z(("EMIT", v), v, b))))
                        if len(dd) == 2:
                            D[k].append((i, 0.5 * (dd[0] + dd[1])))
                for name, E in (("N", N), ("D", D)):
                    res[f"{lens}/{seg}/{name}"] = {k: dict(late=boot([x for _, x in v]),
                                                           items=[[a, float(x)] for a, x in v])
                                                   for k, v in E.items() if v}
        json.dump(res, open(os.path.join(args.run, f"defs_tokens_{domain}.json"), "w"))
        for key in ("zj/Pn/N", "zj/Pn/D", "zj/On/N", "zj/On/D", "zl/Pn/D"):
            print(domain, key, " ".join(f"k{k:+d}:{v['late'][0]:+.3f}[{v['late'][1]:+.3f},{v['late'][2]:+.3f}]"
                                       for k, v in res[key].items()))


if __name__ == "__main__":
    main()
