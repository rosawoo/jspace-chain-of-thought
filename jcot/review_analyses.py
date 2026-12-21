"""Analyses requested by the external review, computed from existing result files (no model runs).

Writes results_v2/review/<tag>_<domain>.json with:
  selection  : accuracy, paired accuracy (both questions right), question sensitivity (output changes
               with the question), conditional selection accuracy (requested value among outputs that are
               one of the two computed values), first-definition rate; for the main, bare and locate runs.
  decode     : lens decoding of the needed value X from late-layer z-scores (mean over [3L/4, L)) at the
               operand token, the post-operand token(s), the carriers (mean) and the final cue position:
               top-1, top-3, mean reciprocal rank among candidates, and pairwise accuracy z(X_needed) >
               z(X_other); bare and identity-control runs, J-lens and logit lens, all prompts and by
               correctness of the model's answer.
  logodds    : per position, the counterfactual log-odds shift
               [log p_patched(X*) - log p_patched(X)] - [log p_clean(X*) - log p_clean(X)]
               for patches from the operand-counterfactual prompt (operand, post-operand, needed
               definition, carriers, whole definition line), and the change in log p(X) and accuracy
               under attention knockouts (operand, post-operand, other definition, carriers, all).
  ratio      : paired item-bootstrap differences bare minus identity control of D(0) and D(-1) separately,
               at the post-operand token and at the carriers (J-lens, late layers).
  both       : localisation, timing and relay results restricted to items answered correctly for both
               questions without intervention.
  cluster    : CIs from a bootstrap over operand pairs (clusters of items sharing {op_P, op_Q}) and the
               range over leave-one-value-out subsets, for the main localisation quantities.
  onset      : H4 onset with a persistence criterion (CI above zero for 3 consecutive layers).
"""
from __future__ import annotations

import json, os, sys
import numpy as np
import torch
import transformers

import jcot.fm2 as fm2
from jcot.fm2 import DOMAINS, make_set, build, readout_values, counterfactual
from jcot.models import encode
from jcot.locate_fm2 import token_sets

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda *a: os.path.join(ROOT, *a)
OUT = R("results_v2", "review")
TAGS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["q15", "q3", "s17"]
RNG = np.random.default_rng(0)


def jl(p):
    return [json.loads(l) for l in open(p)]


def boot_items(vals: dict, n=4000):
    """vals: item -> list of per-prompt values; mean over prompts within item, bootstrap over items."""
    x = np.array([np.mean(v) for v in vals.values()], float)
    if len(x) == 0:
        return None
    m = x[np.random.default_rng(0).integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.mean([a for v in vals.values() for a in v])), float(np.percentile(m, 2.5)),
            float(np.percentile(m, 97.5))]


def boot_clusters(vals: dict, clus: dict, n=4000):
    """Bootstrap over clusters of items (operand pairs)."""
    cl = {}
    for i, v in vals.items():
        cl.setdefault(clus[i], []).extend(v)
    keys = list(cl)
    rng = np.random.default_rng(0)
    ms = []
    for _ in range(n):
        pick = [keys[j] for j in rng.integers(0, len(keys), len(keys))]
        allv = [a for k in pick for a in cl[k]]
        ms.append(np.mean(allv))
    return [float(np.mean([a for v in vals.values() for a in v])), float(np.percentile(ms, 2.5)),
            float(np.percentile(ms, 97.5)), len(keys)]


def lovo(vals: dict, ops: dict):
    """Range of the pooled mean when all items containing a given operand value are dropped."""
    values = set(v for o in ops.values() for v in o)
    out = []
    for v in values:
        keep = [a for i, xs in vals.items() if v not in ops[i] for a in xs]
        if keep:
            out.append(float(np.mean(keep)))
    return [min(out), max(out)] if out else None


# ---------------------------------------------------------------- selection metrics
def selection(cells):
    by = {}
    for r in cells:
        if r["out"] == "EMIT":
            by.setdefault(r["i"], {})[r["need"]] = r
    acc, paired, sens, cond, first, other = [], [], [], [], [], []
    for i, d in by.items():
        if set(d) != {"P", "Q"}:
            continue
        xp, xq = d["P"]["xP"], d["P"]["xQ"]
        tp, tq = d["P"]["top1"], d["Q"]["top1"]
        aP, aQ = d["P"]["ans_tok"], d["Q"]["ans_tok"]
        acc += [tp == aP, tq == aQ]
        paired.append(tp == aP and tq == aQ)
        sens.append(tp != tq)
        for t, a, b in ((tp, aP, aQ), (tq, aQ, aP)):
            if t in (a, b):
                cond.append(t == a)
            other.append(t == b)
        f = d["P"]["first"]
        ftok = aP if f == "P" else aQ
        first += [tp == ftok, tq == ftok]
    m = lambda x: float(np.mean(x)) if x else None
    return dict(n_items=len(paired), acc=m(acc), paired=m(paired), sensitivity=m(sens), cond_select=m(cond),
                n_cond=len(cond), first_def=m(first), other_value=m(other))


def selection_locate(recs):
    by = {}
    for r in recs:
        by.setdefault(r["i"], {})[r["need"]] = r
    acc, paired, sens, cond = [], [], [], []
    for i, d in by.items():
        if set(d) != {"P", "Q"}:
            continue
        tp, tq = d["P"]["clean"]["top1"], d["Q"]["clean"]["top1"]
        aP, aQ = d["P"]["ans_tok"], d["Q"]["ans_tok"]
        acc += [tp == aP, tq == aQ]
        paired.append(tp == aP and tq == aQ)
        sens.append(tp != tq)
        for t, a, b in ((tp, aP, aQ), (tq, aQ, aP)):
            if t in (a, b):
                cond.append(t == a)
    m = lambda x: float(np.mean(x)) if x else None
    return dict(n_items=len(paired), acc=m(acc), paired=m(paired), sensitivity=m(sens), cond_select=m(cond))


# ---------------------------------------------------------------- lens decoding
def decode(run, domain):
    meta = json.load(open(os.path.join(run, "meta.json")))
    fm2.STYLE = meta.get("style", "std")
    recs = jl(os.path.join(run, f"{domain}.jsonl"))
    cells = [r for r in recs if r.get("kind") != "patch"]
    store = torch.load(os.path.join(run, f"{domain}_z.pt"), weights_only=False)
    assert len(store) == len(cells)
    tok = transformers.AutoTokenizer.from_pretrained(meta["model"])
    dom = DOMAINS[domain]
    rv = readout_values(dom)
    L = meta["n_layers"]
    hi = (3 * L) // 4
    items = make_set(domain, meta["n"], meta["seed"], meta["split"], k_shot=meta["kshot"], d=meta["d"])
    res = {}
    acc_of = {}
    for r, s in zip(cells, store):
        if r["out"] != "EMIT":
            continue
        p = items[r["i"]]
        need = r["need"]
        oth = "Q" if need == "P" else "P"
        X = {"P": r["xP"], "Q": r["xQ"]}           # successor values (also in the identity control)
        cx, co = rv.index(X[need]), rv.index(X[oth])
        prompt = build(p, "EMIT", need)
        T = encode(tok, prompt).shape[1]
        S, good = token_sets(tok, prompt, T, p.item, need, meta["d"])
        if not good:
            continue
        pos = {q: j for j, q in enumerate(r["pos"])}
        segs = {"On": [pos[q] for q in S["On"] if q in pos], "Pn": [pos[q] for q in S["Pn"] if q in pos],
                "car": [j for j, lab in enumerate(r["labels"]) if lab == "carrier"], "cue": [len(r["pos"]) - 1]}
        for lens in ("zj", "zl"):
            Z = s[lens].float().numpy()[hi:]                     # [late layers, n_pos, K]
            for seg, js in segs.items():
                if not js:
                    continue
                z = Z[:, js, :].mean((0, 1))                       # [K]
                rank = int((z > z[cx]).sum()) + 1
                e = res.setdefault(f"{lens}/{seg}", {"top1": [], "top3": [], "rr": [], "pair": [], "correct": []})
                e["top1"].append(rank == 1); e["top3"].append(rank <= 3); e["rr"].append(1.0 / rank)
                e["pair"].append(bool(z[cx] > z[co])); e["correct"].append(bool(r["acc"]))
    out = {}
    for k, e in res.items():
        c = np.array(e["correct"])
        out[k] = {m: float(np.mean(e[m])) for m in ("top1", "top3", "rr", "pair")}
        out[k]["n"] = len(c)
        for flag, nm in ((True, "on_correct"), (False, "on_incorrect")):
            sel = c == flag
            if sel.any():
                out[k][nm] = {m: float(np.mean(np.array(e[m])[sel])) for m in ("top1", "pair")}
        out[k]["chance_top1"] = 1.0 / len(rv)
    return out


# ---------------------------------------------------------------- continuous causal effects
def logodds(tag, domain):
    out = {}
    loc = R("results_v2", "locate", tag, f"{domain}.jsonl")
    if os.path.exists(loc):
        recs = jl(loc)
        for k in ("On", "Pn", "Dn"):
            v = {}
            for r in recs:
                c, p = r["clean"], r[f"patch_{k}_cf"]
                v.setdefault(r["i"], []).append((p["lp_xs"] - p["lp_ans"]) - (c["lp_xs"] - c["lp_ans"]))
            out[f"patch_{k}"] = boot_items(v)
        for k in ("ko_On", "ko_Pn", "ko_Do", "ko_Dn", "ko_all"):
            v, a = {}, {}
            for r in recs:
                v.setdefault(r["i"], []).append(r[k]["lp_ans"] - r["clean"]["lp_ans"])
                a.setdefault(r["i"], []).append(int(r[k]["top1"] == r["ans_tok"]) - int(r["clean"]["top1"] == r["ans_tok"]))
            out[f"{k}_dlp"] = boot_items(v); out[f"{k}_dacc"] = boot_items(a)
    bare = R("results_v2", "bare", tag, f"{domain}.jsonl")
    if os.path.exists(bare):
        recs = jl(bare)
        rv = readout_values(DOMAINS[domain])
        base = {(r["i"], r["out"], r["need"]): r for r in recs if r.get("kind") != "patch"}
        for src in ("carrier_cf", "defs_cf"):
            v = {}
            for p in recs:
                if p.get("kind") != "patch" or p["out"] != "EMIT" or src not in p:
                    continue
                b0 = base[(p["i"], "EMIT", p["need"])]
                cf = base[(p["i"], "EMIT_CF", p["need"])]
                lx0 = b0["cand_lp"][rv.index(cf["ans"])] + np.log(b0["mass"])
                v.setdefault(p["i"], []).append((p[src]["lp_other"] - p[src]["lp_ans"]) - (lx0 - b0["lp_ans"]))
            out[f"patch_{src}"] = boot_items(v)
        for src in ("ko_ctrl", "ko"):
            v, a = {}, {}
            for p in recs:
                if p.get("kind") != "patch" or p["out"] != "EMIT" or src not in p:
                    continue
                b0 = base[(p["i"], "EMIT", p["need"])]
                v.setdefault(p["i"], []).append(p[src]["lp_ans"] - b0["lp_ans"])
                a.setdefault(p["i"], []).append(int(p[src]["top1"] == b0["ans_tok"]) - b0["acc"])
            out[f"{src}_dlp"] = boot_items(v); out[f"{src}_dacc"] = boot_items(a)
    return out


# ---------------------------------------------------------------- ratio components
def ratio_components(tag, domain):
    out = {}
    fb, fc = R("results_v2", "bare", tag, f"defs_tokens_{domain}.json"), R("results_v2", "copy", tag, f"defs_tokens_{domain}.json")
    if os.path.exists(fb) and os.path.exists(fc):
        B, C = json.load(open(fb)), json.load(open(fc))
        for seg in ("Pn", "On"):
            for k in ("0", "-1"):
                b = {a: v for a, v in B[f"zj/{seg}/D"][k]["items"]}
                c = {a: v for a, v in C[f"zj/{seg}/D"][k]["items"]}
                common = sorted(set(b) & set(c))
                out[f"{seg}/D({k})"] = dict(bare=float(np.mean([b[a] for a in common])),
                                            copy=float(np.mean([c[a] for a in common])),
                                            diff=boot_items({a: [b[a] - c[a]] for a in common}))
    sb, sc = R("results_v2", "bare", tag, f"summary_{domain}.json"), R("results_v2", "copy", tag, f"summary_{domain}.json")
    if os.path.exists(sb) and os.path.exists(sc):
        B, C = json.load(open(sb)), json.load(open(sc))
        for k in ("0", "-1"):
            b = {a: v for a, v in B["zj/carrier/DEF"][k]["late_items"]}
            c = {a: v for a, v in C["zj/carrier/DEF"][k]["late_items"]}
            common = sorted(set(b) & set(c))
            out[f"car/D({k})"] = dict(bare=float(np.mean([b[a] for a in common])),
                                      copy=float(np.mean([c[a] for a in common])),
                                      diff=boot_items({a: [b[a] - c[a]] for a in common}))
    return out


# ---------------------------------------------------------------- both-correct subset, clusters
def both_correct(tag, domain):
    out = {}
    loc = R("results_v2", "locate", tag, f"{domain}.jsonl")
    if os.path.exists(loc):
        recs = jl(loc)
        ok = {}
        for r in recs:
            ok.setdefault(r["i"], []).append(r["clean"]["top1"] == r["ans_tok"])
        good = {i for i, v in ok.items() if len(v) == 2 and all(v)}
        sub = [r for r in recs if r["i"] in good]
        ans = {(r["i"], r["need"]): r["ans_tok"] for r in recs}
        A = lambda c: float(np.mean([r[c]["top1"] == r["ans_tok"] for r in sub])) if sub else None
        out["locate"] = dict(n_items=len(good), n_items_all=len(ok),
                             **{c: A(c) for c in ("clean", "ko_On", "ko_Pn", "ko_Do", "keep_On", "keep_Pn", "keep_Dn")},
                             ko_On_other=float(np.mean([r["ko_On"]["top1"] == ans[(r["i"], "Q" if r["need"] == "P" else "P")]
                                                        for r in sub])) if sub else None,
                             sw_On=float(np.mean([r["patch_On_cf"]["top1"] == r["xs_tok"] for r in sub])) if sub else None,
                             sw_Pn=float(np.mean([r["patch_Pn_cf"]["top1"] == r["xs_tok"] for r in sub])) if sub else None)
    rel = R("results_v2", "relation", tag, f"{domain}.jsonl")
    if os.path.exists(rel):
        recs = jl(rel)
        meta = json.load(open(R("results_v2", "relation", tag, "meta.json")))
        ok = {}
        for r in recs:
            ok.setdefault(r["i"], []).append(r["clean"]["top1"] == r["ans_tok"])
        good = {i for i, v in ok.items() if len(v) == 2 and all(v)}
        sub = [r for r in recs if r["i"] in good]
        A = lambda c: float(np.mean([r[c]["top1"] == r["ans_tok"] for r in sub])) if sub else None
        out["timing"] = dict(n_items=len(good), **{f"ge_{c}": A(f"ko_On_ge_{c}") for c in meta["cuts"]},
                             **{f"lt_{c}": A(f"ko_On_lt_{c}") for c in meta["cuts"]}, clean=A("clean"))
    bare = R("results_v2", "bare", tag, f"{domain}.jsonl")
    if os.path.exists(bare):
        recs = jl(bare)
        base = {(r["i"], r["out"], r["need"]): r for r in recs if r.get("kind") != "patch"}
        good = {i for (i, o, n), r in base.items() if o == "EMIT" and n == "P" and r["acc"] and base[(i, "EMIT", "Q")]["acc"]}
        ko = [int(p["ko"]["top1"] == base[(p["i"], "EMIT", p["need"])]["ans_tok"])
              for p in recs if p.get("kind") == "patch" and p["out"] == "EMIT" and "ko" in p and p["i"] in good]
        car = [int(p["carrier_cf"]["top1"] == p["carrier_cf"]["other_tok"])
               for p in recs if p.get("kind") == "patch" and p["out"] == "EMIT" and "carrier_cf" in p and p["i"] in good]
        out["relay"] = dict(n_items=len({p["i"] for p in recs if p.get("kind") == "patch" and p["i"] in good}),
                            ko_acc=float(np.mean(ko)) if ko else None, carrier_switch=float(np.mean(car)) if car else None,
                            n_prompts=len(ko))
    return out


def clusters(tag, domain):
    loc = R("results_v2", "locate", tag, f"{domain}.jsonl")
    if not os.path.exists(loc):
        return {}
    recs = jl(loc)
    meta_items = make_set(domain, 64, 0, "test", k_shot=3, d=4)
    ops = {r["i"]: frozenset(meta_items[r["i"]].item.op.values()) for r in recs}
    ans = {(r["i"], r["need"]): r["ans_tok"] for r in recs}
    out = {}
    q = {
        "ko_On_other": lambda r: int(r["ko_On"]["top1"] == ans[(r["i"], "Q" if r["need"] == "P" else "P")]),
        "keep_On": lambda r: int(r["keep_On"]["top1"] == r["ans_tok"]),
        "ko_Pn_dacc": lambda r: int(r["ko_Pn"]["top1"] == r["ans_tok"]) - int(r["clean"]["top1"] == r["ans_tok"]),
        "patch_On_logodds": lambda r: (r["patch_On_cf"]["lp_xs"] - r["patch_On_cf"]["lp_ans"]) - (r["clean"]["lp_xs"] - r["clean"]["lp_ans"]),
        "patch_Pn_logodds": lambda r: (r["patch_Pn_cf"]["lp_xs"] - r["patch_Pn_cf"]["lp_ans"]) - (r["clean"]["lp_xs"] - r["clean"]["lp_ans"]),
    }
    for nm, f in q.items():
        v = {}
        for r in recs:
            v.setdefault(r["i"], []).append(f(r))
        out[nm] = dict(item=boot_items(v), cluster=boot_clusters(v, ops), lovo=lovo(v, ops))
    return out


def onset_persist(tag, domain, run="main", m=3):
    f = R("results_v2", run, tag, f"summary_{domain}.json")
    if not os.path.exists(f):
        return None
    e = json.load(open(f))["zj/cue_last/EMIT"]["0"]
    lo = e["layer_lo"]
    L = len(lo)
    first = next((l for l in range(L) if lo[l] > 0), None)
    pers = next((l for l in range(L - m + 1) if all(x > 0 for x in lo[l:l + m])), None)
    return dict(L=L, first=first, first_rel=(first + 1) / L if first is not None else None,
                persist=pers, persist_rel=(pers + 1) / L if pers is not None else None,
                band_end=(3 * L) // 4)


def main():
    os.makedirs(OUT, exist_ok=True)
    for tag in TAGS:
        for domain in ("months", "letters"):
            res = {}
            for run in ("main", "bare", "copy"):
                f = R("results_v2", run, tag, f"{domain}.jsonl")
                if os.path.exists(f):
                    cells = [r for r in jl(f) if r.get("kind") != "patch"]
                    if run != "copy":
                        res[f"selection/{run}"] = selection(cells)
                    if run in ("bare", "copy") and os.path.exists(R("results_v2", run, tag, f"{domain}_z.pt")):
                        res[f"decode/{run}"] = decode(R("results_v2", run, tag), domain)
            loc = R("results_v2", "locate", tag, f"{domain}.jsonl")
            if os.path.exists(loc):
                res["selection/locate"] = selection_locate(jl(loc))
            res["logodds"] = logodds(tag, domain)
            res["ratio"] = ratio_components(tag, domain)
            res["both"] = both_correct(tag, domain)
            res["cluster"] = clusters(tag, domain)
            res["onset"] = {run: onset_persist(tag, domain, run) for run in ("main", "bare")}
            json.dump(res, open(os.path.join(OUT, f"{tag}_{domain}.json"), "w"), indent=1)
            print(tag, domain, "done", flush=True)


if __name__ == "__main__":
    main()
