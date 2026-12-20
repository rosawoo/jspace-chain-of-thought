"""Analysis of NEED x OUTPUT runs (jcot.run_fm2).

Need effect of output format f at layer l, item i (P/Q symmetrised):
    need_f = 1/2 [ (Zbar_{f,P}(X_P) - Zbar_{f,Q}(X_P)) + (Zbar_{f,Q}(X_Q) - Zbar_{f,P}(X_Q)) ]
Zbar = candidate-set z-score averaged over KEPT carrier positions; a carrier position is dropped
from ALL cells of an item if, in ANY cell, the model's own next-token top-10 there contains a
surface form of any item-relevant value (X_P, X_Q, operands, value-type answers).
Offset profile: the same contrast on value succ(X, k), k = -3..3 (k=-1 is the operand).
Positions: 'carrier' (main), 'defs' (definitions line), 'cue_last' (final position; positive control).
"""
from __future__ import annotations

import argparse, json, os
import numpy as np
import torch
import transformers

from jcot.fm2 import DOMAINS, readout_values
from jcot.models import candidate_ids


def load(run, domain):
    meta = json.load(open(os.path.join(run, "meta.json")))
    recs = [json.loads(l) for l in open(os.path.join(run, f"{domain}.jsonl"))]
    cells = [r for r in recs if r.get("kind") != "patch"]
    patches = [r for r in recs if r.get("kind") == "patch"]
    store = torch.load(os.path.join(run, f"{domain}_z.pt"), weights_only=False)
    assert len(store) == len(cells)
    return meta, cells, patches, store


def surface_ids(tok, domain):
    dom = DOMAINS[domain]
    ca = candidate_ids(tok, domain)
    return {i: {ca[i]} | set(tok.encode(dom.values[i], add_special_tokens=False)[:1])
            for i in range(len(dom.values))}


def item_table(cells, store):
    by = {}
    for r, s in zip(cells, store):
        by.setdefault(r["i"], {})[(r["out"], r["need"])] = (r, s)
    return by


def zbar(by_i, lens, seg, sid, dom):
    """-> {cell: [L, K] mean z over kept positions of segment seg}, n_kept."""
    rel = set()
    for (out, need), (r, s) in by_i.items():
        rel |= {r["xP"], r["xQ"], r["opP"], r["opQ"]}
        if r["ans"] is not None:
            rel.add(r["ans"])
    bad = set().union(*(sid[v] for v in rel))
    out = {}
    if seg in ("carrier", "carrier_all"):
        idx = {c: [k for k, lab in enumerate(r["labels"]) if lab == "carrier"] for c, (r, s) in by_i.items()}
        n = {len(v) for v in idx.values()}
        assert len(n) == 1
        n = n.pop()
        keep = [m for m in range(n)
                if seg == "carrier_all" or
                not any(bad & set(s["top10"][idx[c][m]].tolist()) for c, (r, s) in by_i.items())]
        if not keep:
            return None, 0
        for c, (r, s) in by_i.items():
            z = s[lens].float()
            out[c] = z[:, [idx[c][m] for m in keep]].mean(1).numpy()
        return out, len(keep)
    for c, (r, s) in by_i.items():
        z = s[lens].float()
        if seg == "cue_last":
            out[c] = z[:, -1].numpy()
        elif seg.startswith("cue-"):
            out[c] = z[:, -int(seg[4:])].numpy()
        else:
            k = [j for j, lab in enumerate(r["labels"]) if lab == seg]
            out[c] = z[:, k].mean(1).numpy()
    return out, None


def col(rv, dom, x, k=0):
    v = dom.succ(x, k)
    if v is None or v < 0 or v >= len(dom.values) or not dom.ok(v):
        return None
    return rv.index(v)


def need_effect(Z, out, rv, dom, xP, xQ, k=0):
    cP, cQ = col(rv, dom, xP, k), col(rv, dom, xQ, k)
    if cP is None or cQ is None or (out, "P") not in Z:
        return None
    A, B = Z[(out, "P")], Z[(out, "Q")]
    return 0.5 * ((A[:, cP] - B[:, cP]) + (B[:, cQ] - A[:, cQ]))


def def_effect(Z, rv, dom, X, Xcf, k=0):
    """Operand-counterfactual contrast for the needed variable v (need held fixed):
    1/2[(Z_orig(X+k) - Z_cf(X+k)) + (Z_cf(X*+k) - Z_orig(X*+k))], averaged over v in {P, Q}."""
    out = []
    for v in ("P", "Q"):
        if ("EMIT", v) not in Z or ("EMIT_CF", v) not in Z:
            return None
        a, b = col(rv, dom, X[v], k), col(rv, dom, Xcf[v], k)
        if a is None or b is None:
            return None
        A, B = Z[("EMIT", v)], Z[("EMIT_CF", v)]
        out.append(0.5 * ((A[:, a] - B[:, a]) + (B[:, b] - A[:, b])))
    return 0.5 * (out[0] + out[1])


def boot(x, n=4000, seed=0):
    x = np.asarray(x)
    rng = np.random.default_rng(seed)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def analyze(run, domain, outs=("EMIT",), lenses=("zl", "zj", "zA", "zB"),
            segs=("carrier", "carrier_all", "defs", "cue_last", "cue-2", "cue-3"),
            ks=range(-3, 4)):
    meta, cells, patches, store = load(run, domain)
    tok = transformers.AutoTokenizer.from_pretrained(meta["model"])
    dom = DOMAINS[domain]
    rv = readout_values(dom)
    sid = surface_ids(tok, domain)
    by = item_table(cells, store)
    L = meta["n_layers"]
    lo, hi = L // 4, (3 * L) // 4
    res = {"model": meta["model"], "domain": domain, "band": [lo, hi], "n_items": len(by)}
    for lens in lenses:
        for seg in segs:
            for out in outs:
                curves = {k: [] for k in ks}
                ids_k = {}
                nk = []
                for i, cl in by.items():
                    Z, n = zbar(cl, lens, seg, sid, dom)
                    if Z is None:
                        continue
                    nk.append(n)
                    r0 = cl[("EMIT", "P")][0] if ("EMIT", "P") in cl else next(iter(cl.values()))[0]
                    for k in ks:
                        if out == "DEF":
                            if ("EMIT_CF", "P") not in cl:
                                continue
                            X = {"P": r0["xP"], "Q": r0["xQ"]}
                            Xcf = {"P": cl[("EMIT_CF", "P")][0]["xP"], "Q": cl[("EMIT_CF", "Q")][0]["xQ"]}
                            e = def_effect(Z, rv, dom, X, Xcf, k)
                        else:
                            e = need_effect(Z, out, rv, dom, r0["xP"], r0["xQ"], k)
                        if e is not None:
                            curves[k].append(e)
                            ids_k.setdefault(k, []).append(int(i))
                key = f"{lens}/{seg}/{out}"
                ent = {}
                for k in ks:
                    if not curves[k]:
                        continue
                    C = np.stack(curves[k])                       # [n_items, L]
                    band = C[:, lo:hi].mean(1)
                    bi = np.random.default_rng(1).integers(0, len(C), (2000, len(C)))
                    bm = C[bi].mean(1)                            # [2000, L] bootstrap layer means
                    ent[k] = dict(n=len(band), band=boot(band),
                                  late=boot(C[:, hi:].mean(1)),   # post hoc: layers [3L/4, L)
                                  late_items=[[a, float(b)] for a, b in zip(ids_k[k], C[:, hi:].mean(1))],
                                  layer=[float(x) for x in C.mean(0)],
                                  layer_se=[float(x) for x in C.std(0, ddof=1) / np.sqrt(len(C))],
                                  layer_lo=[float(x) for x in np.percentile(bm, 2.5, axis=0)],
                                  layer_hi=[float(x) for x in np.percentile(bm, 97.5, axis=0)])
                ent["n_kept_pos"] = float(np.mean(nk)) if nk and nk[0] is not None else None
                res[key] = ent
    # behaviour
    beh = {}
    for r in cells:
        beh.setdefault(f"{r['out']}/{r['need']}", []).append(r)
    res["behaviour"] = {k: dict(acc=float(np.mean([r["acc"] for r in v])),
                                lp=float(np.mean([r["lp_ans"] for r in v])),
                                n=len(v)) for k, v in beh.items()}
    # patching
    base = {(r["i"], r["out"], r["need"]): r for r in cells}
    # one value per item and patch kind: the two needs (P, Q) of an item are averaged first, so the
    # bootstrap resamples items (the unit of independence), not prompts
    P = {}
    for p in patches:
        b = base[(p["i"], p["out"], p["need"])]
        for src in ("other", "neither", "head_other", "cueletter_other", "carrier_cf", "defs_cf",
                    "ko", "ko_ctrl", "ko_carrier_other", "ko_carrier_cf"):
            if src in p:
                e = P.setdefault(f"{p['out']}/{src}", {}).setdefault(p["i"], {"dlp": [], "dacc": [], "flip": [], "flip0": [], "flipc": []})
                e["dlp"].append(p[src]["lp_ans"] - b["lp_ans"])
                e["dacc"].append(int(p[src]["top1"] == b["ans_tok"]) - b["acc"])
                if "other_tok" in p[src]:          # counterfactual donors: donor answer stored
                    e["flip"].append(int(p[src]["top1"] == p[src]["other_tok"]))
                    e["flip0"].append(int(b["top1"] == p[src]["other_tok"]))   # clean rate, same donor answer
                    if b["acc"]:
                        e["flipc"].append(e["flip"][-1])
                elif src in ("other", "head_other", "cueletter_other", "ko", "ko_ctrl", "ko_carrier_other"):
                    # donor = other-need prompt (for ko/ko_ctrl: rate of answering the other variable)
                    o = base[(p["i"], p["out"], "Q" if p["need"] == "P" else "P")]
                    e["flip"].append(int(p[src]["top1"] == o["ans_tok"]))
                    e["flip0"].append(int(b["top1"] == o["ans_tok"]))
                    if b["acc"]:
                        e["flipc"].append(e["flip"][-1])
    res["patch"] = {}
    for k, items in P.items():
        per = {m: [float(np.mean(v[m])) for v in items.values() if v[m]] for m in ("dlp", "dacc", "flip", "flip0", "flipc")}
        res["patch"][k] = dict(dlp=boot(per["dlp"]), dacc=boot(per["dacc"]),
                               flip_to_other=(float(np.mean(per["flip"])) if per["flip"] else None),
                               flip_ci=(boot(per["flip"]) if per["flip"] else None),
                               flip_clean=(float(np.mean(per["flip0"])) if per["flip0"] else None),
                               # pre-registered control metric: flip rate among correctly answered prompts
                               flip_correct=(float(np.mean([x for v in items.values() for x in v["flipc"]]))
                                             if any(v["flipc"] for v in items.values()) else None),
                               n_correct=sum(len(v["flipc"]) for v in items.values()),
                               n_items=len(items), n=sum(len(v["dlp"]) for v in items.values()))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--domains", default="months,letters")
    ap.add_argument("--outs", default="EMIT,DEF")
    args = ap.parse_args()
    for d in args.domains.split(","):
        if not os.path.exists(os.path.join(args.run, f"{d}_z.pt")):
            continue
        res = analyze(args.run, d, outs=tuple(args.outs.split(",")))
        json.dump(res, open(os.path.join(args.run, f"summary_{d}.json"), "w"))
        print(f"== {res['model']} {d} items={res['n_items']} band={res['band']}")
        print("behaviour:", {k: (round(v['acc'], 2), round(v['lp'], 2)) for k, v in res["behaviour"].items()})
        for key, ent in res.items():
            if "/" not in key or key in ("behaviour", "patch"):
                continue
            s = " ".join(f"k{k:+d}:{v['band'][0]:+.3f}[{v['band'][1]:+.3f},{v['band'][2]:+.3f}]"
                         for k, v in ent.items() if isinstance(k, int))
            print(f"  {key:22s} kept={ent['n_kept_pos']}  {s}")
            if 0 in ent:
                print("      k0/layer:", " ".join(f"{x:+.2f}" for x in ent[0]["layer"]))
        for k, v in res["patch"].items():
            print(f"  patch {k}: dlp={v['dlp'][0]:+.3f}[{v['dlp'][1]:+.3f},{v['dlp'][2]:+.3f}] "
                  f"dacc={v['dacc'][0]:+.3f}[{v['dacc'][1]:+.3f},{v['dacc'][2]:+.3f}] flip->other={v['flip_to_other']} n={v['n']}")


if __name__ == "__main__":
    main()
