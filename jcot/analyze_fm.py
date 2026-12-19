"""Analysis of FORECAST-OR-MEMORY runs (jcot.run_fm output).

Readout of value v in format f at layer l for item i:
    Lbar_f(v) = mean over kept carrier positions of z_l(v)
(z = candidate-set z-score; kept = carrier tokens where none of the item's relevant values
{X_t, X_o, ans_COMPOSE, ans_LATE} is in the model's own next-token top-10).

Item-matched contrasts against NONE (same tokens at carrier positions except the instruction):
    dEMIT    = Lbar_EMIT(X_t)    - Lbar_NONE(X_t)     need + emission of X
    dCOMPOSE = Lbar_COMPOSE(X_t) - Lbar_NONE(X_t)     need, X not emitted (X+1 is)
    dLATE    = Lbar_LATE(X_t)    - Lbar_NONE(X_t)     need, answer unforecastable at carriers
    fCOMPOSE = Lbar_COMPOSE(X+1) - Lbar_NONE(X+1)     forecast of a never-written answer
    R        = mean dLATE / mean dEMIT                (0: forecast only, 1: holding only)
Bootstrap CIs resample items.
"""
from __future__ import annotations

import argparse, json, os
import numpy as np
import torch

FORMATS = ("EMIT", "COMPOSE", "LATE", "NONE")


def load_run(d: str, vtype: str):
    recs = [json.loads(l) for l in open(os.path.join(d, f"{vtype}.jsonl"))]
    store = torch.load(os.path.join(d, f"{vtype}_z.pt"), weights_only=False)
    return recs, store


def carrier_means(recs, store, lens: str, written=False, seg="carrier"):
    """-> dict[(i, fmt)] = [L, K] mean z over kept positions of segment `seg`."""
    out, npos = {}, {}
    for r, s in zip(recs, store):
        if r["written"] != written:
            continue
        z = s["zl" if lens == "logit" else "zj"].float()          # [L, n, K]
        lex = s["lex"]                                            # [n, K]
        rel = {r["xt"], r["xo"], r["ans"]["COMPOSE"], r["ans"]["LATE"]}
        keep = [j for j, lab in enumerate(r["labels"])
                if lab == seg and not any(bool(lex[j, v]) for v in rel)]
        if not keep:
            continue
        out[(r["i"], r["fmt"])] = z[:, keep].mean(1).numpy()
        npos[(r["i"], r["fmt"])] = len(keep)
    return out, npos


def contrasts(recs, M):
    items = sorted({r["i"] for r in recs})
    info = {r["i"]: r for r in recs if r["fmt"] == "EMIT"}
    rows = []
    for i in items:
        if not all((i, f) in M for f in FORMATS):
            continue
        r = info[i]
        xt, a_c = r["xt"], r["ans"]["COMPOSE"]
        N = M[(i, "NONE")]
        rows.append(dict(
            i=i,
            dEMIT=M[(i, "EMIT")][:, xt] - N[:, xt],
            dCOMPOSE=M[(i, "COMPOSE")][:, xt] - N[:, xt],
            dLATE=M[(i, "LATE")][:, xt] - N[:, xt],
            fCOMPOSE=M[(i, "COMPOSE")][:, a_c] - N[:, a_c],
        ))
    return rows


def boot_ci(x, n=2000, seed=0, stat=np.mean):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    bs = [stat(x[rng.integers(0, len(x), len(x))]) for _ in range(n)]
    return np.percentile(bs, [2.5, 97.5])


def summarize(d: str, vtype: str, lens: str, band=None):
    recs, store = load_run(d, vtype)
    M, _ = carrier_means(recs, store, lens)
    rows = contrasts(recs, M)
    L = rows[0]["dEMIT"].shape[0]
    lo, hi = band if band else (L // 3, (5 * L) // 6)
    out = {"n_items": len(rows), "band": [lo, hi]}
    for k in ("dEMIT", "dCOMPOSE", "dLATE", "fCOMPOSE"):
        v = np.array([r[k][lo:hi].mean() for r in rows])
        out[k] = [float(v.mean()), *map(float, boot_ci(v))]
    e = np.array([r["dEMIT"][lo:hi].mean() for r in rows])
    t = np.array([r["dLATE"][lo:hi].mean() for r in rows])
    rng = np.random.default_rng(1)
    rb = []
    for _ in range(2000):
        ix = rng.integers(0, len(e), len(e))
        rb.append(t[ix].mean() / e[ix].mean())
    out["R"] = [float(t.mean() / e.mean()), *map(float, np.percentile(rb, [2.5, 97.5]))]
    out["per_layer"] = {k: [float(np.mean([r[k][l] for r in rows])) for l in range(L)]
                        for k in ("dEMIT", "dCOMPOSE", "dLATE", "fCOMPOSE")}
    beh = {}
    for f in FORMATS:
        sub = [r for r in recs if r["fmt"] == f and not r["written"]]
        beh[f] = dict(acc=float(np.mean([r["acc"] for r in sub])),
                      emit_xt=float(np.mean([r["pred"] == r["xt"] for r in sub])),
                      emit_xo=float(np.mean([r["pred"] == r["xo"] for r in sub])))
    out["behaviour"] = beh
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--vtypes", default="digits,months")
    args = ap.parse_args()
    for vt in args.vtypes.split(","):
        for lens in ("logit", "jlens"):
            s = summarize(args.run, vt, lens)
            pl = s.pop("per_layer")
            print(vt, lens, json.dumps(s))
            print("   dEMIT/layer ", " ".join(f"{x:+.2f}" for x in pl["dEMIT"]))
            print("   dLATE/layer ", " ".join(f"{x:+.2f}" for x in pl["dLATE"]))
            print("   fCOMP/layer ", " ".join(f"{x:+.2f}" for x in pl["fCOMPOSE"]))


if __name__ == "__main__":
    main()
