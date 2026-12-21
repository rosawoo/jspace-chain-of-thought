"""Generate every figure and every number used in the paper from committed result files.

Inputs:  results_v2/main/<tag>/summary_<domain>.json   (jcot.analyze_fm2)
         results_v2/main/<tag>/<domain>.jsonl           (behaviour on the main items)
         results_v2/pilot_fm2/beh_*/<domain>.jsonl       (behaviour screen, 11 models)
         results_v2/lag/<tag>.json                       (jcot.analyze_lag)
Outputs: paper/figs/*.pdf, paper/numbers.tex (LaTeX macros), paper/tab_*.tex
Nothing in the paper's text is typed by hand: all values come from numbers.tex / tables.
"""
from __future__ import annotations

import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda *p: os.path.join(ROOT, *p)
FIG = R("paper", "figs")
os.makedirs(FIG, exist_ok=True)

MODELS = [  # tag, HF name, display
    ("q15", "Qwen/Qwen2.5-1.5B", "Qwen2.5-1.5B"),
    ("q3", "Qwen/Qwen2.5-3B", "Qwen2.5-3B"),
    ("qw3", "Qwen/Qwen3-1.7B-Base", "Qwen3-1.7B"),
    ("s17", "HuggingFaceTB/SmolLM2-1.7B", "SmolLM2-1.7B"),
    ("s3", "HuggingFaceTB/SmolLM3-3B-Base", "SmolLM3-3B"),
    ("f3", "tiiuae/Falcon3-3B-Base", "Falcon3-3B"),
]
SCREEN = [  # results_v2/screen/<tag> -> display (final generator, n=24 items, all formats)
    ("s360", "SmolLM2-360M"), ("q05", "Qwen2.5-0.5B"), ("o1", "OLMo-2-1B"),
    ("q15", "Qwen2.5-1.5B"), ("s17", "SmolLM2-1.7B"), ("qw3", "Qwen3-1.7B"),
    ("g2", "Granite-3.3-2B"), ("q3", "Qwen2.5-3B"), ("s3", "SmolLM3-3B"), ("f3", "Falcon3-3B"),
]
DOMAINS = ("months", "letters")
CHANCE = {"months": 1 / 12, "letters": 1 / 22}
GATE = 0.20                      # eligibility: EMIT accuracy > chance + 0.20 (pre-declared)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
PAL = ["#257de0", "#f47230", "#00b894", "#9b59b6", "#c0392b", "#7f8c8d"]   # fixed model order
INK, INK2 = "#191919", "#666666"

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
                     "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
                     "axes.edgecolor": INK2, "axes.linewidth": 0.6, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.labelcolor": INK, "text.color": INK,
                     "font.family": "serif", "pdf.fonttype": 42})

macros: dict[str, str] = {}


def mac(name, val, fmt="{:.2f}"):
    assert name.isalpha(), name
    macros[name] = fmt.format(val) if not isinstance(val, str) else val


def jl(path):
    return [json.loads(l) for l in open(path)]


def summ(tag, dm):
    p = R("results_v2", "main", tag, f"summary_{dm}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def ent(S, key, k=0):
    e = S.get(key, {})
    return e.get(str(k), e.get(k))


# ------------------------------------------------------------------ behaviour screen table
def screen_table():
    rows = []
    for d, disp in SCREEN:
        cells = {}
        for dm in DOMAINS:
            p = R("results_v2", "screen", d, f"{dm}.jsonl")
            if not os.path.exists(p):
                cells[dm] = None
                continue
            rs = [r for r in jl(p) if "acc" in r]
            g = lambda o, f: float(np.mean([f(r) for r in rs if r["out"] == o])) if any(r["out"] == o for r in rs) else float("nan")
            cells[dm] = dict(emit=g("EMIT", lambda r: r["acc"]),
                             comp=g("COMPOSE", lambda r: r["acc"]),
                             comp_x=g("COMPOSE", lambda r: r["cand_pred"] == r["x" + r["need"]]),
                             look=g("LOOKUP", lambda r: r["acc"]),
                             late=g("LATE", lambda r: r["acc"]),
                             n=len({r["i"] for r in rs}))
        rows.append((disp, cells))
    f = lambda x: "--" if x is None or np.isnan(x) else f"{x:.2f}"
    lines = [r"\begin{tabular}{l" + "ccccc" * 2 + "}", r"\toprule",
             r" & \multicolumn{5}{c}{months} & \multicolumn{5}{c}{letters}\\",
             r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}",
             r"model & EMIT & COMP & $\to X$ & LATE & LOOK & EMIT & COMP & $\to X$ & LATE & LOOK\\", r"\midrule"]
    for disp, c in rows:
        out = [disp]
        for dm in DOMAINS:
            x = c[dm]
            if x is None:
                out += ["--"] * 5
            else:
                elig = x["emit"] > CHANCE[dm] + GATE
                out += [(r"\textbf{" + f(x["emit"]) + "}") if elig else f(x["emit"]), f(x["comp"]), f(x["comp_x"]),
                        f(x["late"]), f(x["look"])]
        lines.append(" & ".join(out) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(R("paper", "tab_screen.tex"), "w").write("\n".join(lines) + "\n")
    ns = {c[dm]["n"] for _, c in rows for dm in DOMAINS if c[dm]}
    mac("screenN", str(min(ns)) if ns else "--")
    # pooled two-hop accuracy across all screened models/domains
    comp = [c[dm]["comp"] for _, c in rows for dm in DOMAINS if c[dm] and not np.isnan(c[dm]["comp"])]
    compx = [c[dm]["comp_x"] for _, c in rows for dm in DOMAINS if c[dm] and not np.isnan(c[dm]["comp_x"])]
    done = [(d, c) for d, c in rows if all(c[dm] for dm in DOMAINS)]
    if done:
        mac("screenModels", str(len(done)), "{}")
        mac("screenPass", str(sum(all(c[dm]["emit"] > CHANCE[dm] + GATE for dm in DOMAINS) for _, c in done)), "{}")
        passing = [d for d, c in done if any(c[dm]["emit"] > CHANCE[dm] + GATE for dm in DOMAINS)]
        ran = {disp for t, _, disp in MODELS if os.path.exists(R("results_v2", "main", t, "summary_months.json"))}
        deferred = [d for d in passing if d not in ran]
        mac("screenPassAny", str(len(passing)), "{}")
        mac("screenDeferred", ", ".join(deferred) if deferred else "none", "{}")
        mac("screenDeferredN", str(len(deferred)), "{}")
        # best two-hop accuracy relative to the same model's one-hop accuracy
        mac("compOverEmitMax", max(c[dm]["comp"] / c[dm]["emit"] for _, c in done for dm in DOMAINS
                                   if c[dm]["emit"] > CHANCE[dm] + GATE))
    if comp:
        mac("compAccMax", max(comp))
        mac("compEmitXMax", max(compx))


# ------------------------------------------------------------------ main results
def onset(S, key, thr=None):
    """First layer (relative depth (l+1)/L) whose per-layer bootstrap CI excludes 0 from above
    (pre-registered H4), or whose mean exceeds thr."""
    e = ent(S, key)
    L = len(e["layer"])
    for l in range(L):
        if (thr is None and e["layer_lo"][l] > 0) or (thr is not None and e["layer"][l] > thr):
            return (l + 1) / L
    return float("nan")


def main_results():
    avail = [(t, n, d) for t, n, d in MODELS if all(summ(t, dm) for dm in DOMAINS)]
    mac("nModels", str(len(avail)), "{}")
    names = [d for _, _, d in avail]
    mac("modelList", ", ".join(names[:-1]) + (" and " if len(names) > 1 else "") + names[-1] if names else "none")
    ci = lambda v, f="{:+.3f}": (f + " [" + f + ", " + f + "]").format(*v)
    tab = [r"\begin{tabular}{ll c cc c c c ccc}", r"\toprule",
           r" & & & \multicolumn{2}{c}{carriers, mid band (pre-reg.)} & carriers, late & cue `is' & & \multicolumn{3}{c}{patching: flip to donor}\\",
           r"\cmidrule(lr){4-5}\cmidrule(lr){9-11}",
           r"model & dom. & acc & $N$ & $D$ & $N$ & $N$ peak & onset & car.$\leftarrow$cf & def.$\leftarrow$cf & cue$\leftarrow$oth.\\",
           r"\midrule"]
    worst_hi, ratios, cuemax_all, late_hi, late_ratio, ons, ons_half = 0.0, [], [], 0.0, [], [], []
    op_band, op_late = [], []
    late_pos, late_k0, late_km1, late_all_hi, late_p = [], [], [], 0.0, []
    band_end_onset = []
    for t, name, disp in avail:
        for dm in DOMAINS:
            S = summ(t, dm)
            b = S["behaviour"]
            acc = 0.5 * (b["EMIT/P"]["acc"] + b["EMIT/Q"]["acc"])
            nJ, nL = ent(S, "zj/carrier/EMIT")["band"], ent(S, "zl/carrier/EMIT")["band"]
            dJ, dL = ent(S, "zj/carrier/DEF")["band"], ent(S, "zl/carrier/DEF")["band"]
            lJ = ent(S, "zj/carrier/EMIT")["late"]
            cue = np.array(ent(S, "zj/cue_last/EMIT")["layer"])
            cmax = float(cue.max())
            cuemax_all.append(cmax)
            hi = max(abs(x) for v in (nJ, nL, dJ, dL) for x in v[1:])
            worst_hi = max(worst_hi, hi)
            ratios.append(hi / cmax)
            late_hi = max(late_hi, max(abs(x) for x in lJ[1:]))
            nm1 = ent(S, "zj/carrier/EMIT", -1)["late"]
            late_pos.append(lJ[1] > 0 or lJ[2] < 0)
            _it = np.array([v for _, v in ent(S, "zj/carrier/EMIT")["late_items"]])
            _bm = _it[np.random.default_rng(0).integers(0, len(_it), (4000, len(_it)))].mean(1)
            late_p.append(float(min(1.0, 2 * min((_bm <= 0).mean(), (_bm >= 0).mean()))))
            late_k0.append(lJ[0]); late_km1.append(nm1[0])
            la = ent(S, "zj/carrier_all/EMIT")["late"]
            late_all_hi = max(late_all_hi, max(abs(x) for x in la[1:]))
            op = ent(S, "zj/carrier/DEF", -1)                  # operand, present in the text: calibration
            op_band.append(op["band"][0])
            op_late.append(op["late"][0])
            late_ratio.append(max(abs(x) for x in lJ[1:]) / ent(S, "zj/cue_last/EMIT")["late"][0])
            o = onset(S, "zj/cue_last/EMIT")
            ons.append(o)
            _L = len(ent(S, "zj/cue_last/EMIT")["layer"]); _l = round(o * _L) - 1
            band_end_onset.append((3 * _L) // 4 - 2 <= _l < (3 * _L) // 4)
            ons_half.append(onset(S, "zj/cue_last/EMIT", thr=0.5))
            P = S["patch"]
            fc = lambda k: f"{P[k]['flip_correct']:.2f}"
            tab.append(" & ".join([disp if dm == DOMAINS[0] else "", dm, f"{acc:.2f}", ci(nJ), ci(dJ),
                                   ci(lJ), f"{cmax:.2f}", f"{o:.2f}",
                                   fc("EMIT/carrier_cf"), fc("EMIT/defs_cf"), fc("EMIT/cueletter_other")]) + r"\\")
    tab += [r"\bottomrule", r"\end{tabular}"]
    open(R("paper", "tab_main.tex"), "w").write("\n".join(tab) + "\n")
    if avail:
        mac("carrierCIbound", worst_hi, "{:.3f}")
        mac("ratioBoundPct", 100 * max(ratios), "{:.1f}")
        mac("cueMaxMin", min(cuemax_all))
        mac("lateCarBound", late_hi, "{:.3f}")
        mac("lateRatioPct", 100 * max(late_ratio), "{:.1f}")
        mac("opBandMax", max(op_band), "{:.3f}")
        mac("lateNsig", str(sum(late_pos)), "{}")
        # Holm across cells (two-sided bootstrap p)
        order, m_, nh = np.argsort(late_p), len(late_p), 0
        for j, ix in enumerate(order):
            if late_p[ix] <= 0.05 / (m_ - j):
                nh += 1
            else:
                break
        mac("lateNholm", str(nh), "{}")
        mac("onsetBandEnd", str(sum(band_end_onset)), "{}")
        mac("lateNkZeroMax", max(late_k0), "{:.3f}")
        mac("lateNkOpMin", min(late_km1), "{:.3f}")
        mac("lateKzeroBelowOp", str(sum(a < b for a, b in zip(late_k0, late_km1))), "{}")
        mac("lateNkOpMax", max(late_km1), "{:.3f}")
        mac("lateAllBound", late_all_hi, "{:.3f}")
        mac("opLateMin", min(op_late))
        mac("opLateMax", max(op_late))
        mac("onsetMin", min(ons))
        mac("onsetMax", max(ons))
        mac("onsetHalfMin", min(ons_half))
        mac("onsetHalfMax", max(ons_half))
    return avail


def fig_kprofile(avail):
    """Late-layer (last quarter) readout of values X+k: carriers vs cue, definition contrast D and need N."""
    if not avail:
        return
    ks = [-3, -2, -1, 0, 1, 2, 3]
    fig, axes = plt.subplots(1, 4, figsize=(6.75, 1.7), sharex=True)
    panels = [("carrier", "DEF", "carriers: $D$"), ("cue_last", "DEF", "cue `is': $D$"),
              ("carrier", "EMIT", "carriers: $N$"), ("cue_last", "EMIT", "cue `is': $N$")]
    peaks = {"carrier": [], "cue_last": []}
    for a, (seg, out, title) in enumerate(panels):
        ax = axes[a]
        for j, (t, _, disp) in enumerate(avail):
            for dm, ls in zip(DOMAINS, ("-", "--")):
                S = summ(t, dm)
                e = S[f"zj/{seg}/{out}"]
                kk = [k for k in ks if str(k) in e]
                y = [e[str(k)]["late"][0] for k in kk]
                ax.plot(kk, y, ls, color=PAL[j % len(PAL)], lw=1.0, marker="o", ms=2,
                        label=disp if dm == DOMAINS[0] else None)
                if out == "DEF":
                    peaks[seg].append(kk[int(np.argmax(y))])
        ax.axhline(0, color=INK2, lw=0.4)
        ax.axvline(0, color=INK2, lw=0.4, ls=":")
        ax.set_title(title)
        ax.set_xlabel("readout value $X{+}k$")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("late layers ($z$)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(avail), frameon=False, bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "kprofile.pdf"), bbox_inches="tight")
    plt.close(fig)
    mac("carPeakOperand", str(sum(p == -1 for p in peaks["carrier"])), "{}")
    mac("cuePeakValue", str(sum(p == 0 for p in peaks["cue_last"])), "{}")
    mac("nCells", str(len(peaks["carrier"])), "{}")


def lens_agreement(avail):
    """J-lens vs logit lens and split-half J-lenses: agreement of per-layer need-effect curves."""
    rJL, dJL, dAB = [], [], []
    for t, _, _ in avail:
        for dm in DOMAINS:
            S = summ(t, dm)
            for seg in ("cue_last", "cue-2", "cue-3", "carrier"):
                j = np.array(ent(S, f"zj/{seg}/EMIT")["layer"])
                g = np.array(ent(S, f"zl/{seg}/EMIT")["layer"])
                a = np.array(ent(S, f"zA/{seg}/EMIT")["layer"])
                b = np.array(ent(S, f"zB/{seg}/EMIT")["layer"])
                dJL.append(float(np.abs(j - g).max()))
                dAB.append(float(np.abs(a - b).max()))
                if seg == "cue_last":
                    rJL.append(float(np.corrcoef(j, g)[0, 1]))
    rb, cb = [], []
    for t, _, _ in MODELS:
        for dm in DOMAINS:
            f = R("results_v2", "bare", t, f"summary_{dm}.json")
            g_ = _bare_gate(t, dm)
            if not os.path.exists(f) or g_ is None or g_ <= CHANCE[dm] + GATE:
                continue
            S = json.load(open(f))
            j, g = (np.array(S[f"{k}/cue_last/EMIT"]["0"]["layer"]) for k in ("zj", "zl"))
            cj, cg = (np.array(S[f"{k}/carrier/EMIT"]["0"]["layer"]) for k in ("zj", "zl"))
            rb.append(float(np.corrcoef(j, g)[0, 1])); cb.append(float(np.abs(cj - cg).max()))
    if rb:
        mac("rJLminBare", min(rb), "{:.2f}"); mac("carJLmaxBare", max(cb), "{:.3f}")
    if rJL:
        mac("rJLmin", min(rJL), "{:.3f}")
        mac("dJLmax", max(dJL))
        mac("dABmax", max(dAB))


def splithalf_table(avail):
    rows = []
    for t, _, disp in avail:
        doms = {}
        for f in glob.glob(R("results_v2", "lenses", f"stats_{t}*.json")):
            doms.update(json.load(open(f))["domains"])
        if not all(dm in doms for dm in DOMAINS):
            continue
        cells = [disp]
        for dm in DOMAINS:
            v = doms[dm]
            n = len(v)
            cells += [f"{v[n // 4]:.2f}", f"{v[n // 2]:.2f}", f"{v[3 * n // 4]:.2f}"]
        rows.append(" & ".join(cells) + r"\\")
    lines = [r"\begin{tabular}{l ccc ccc}", r"\toprule",
             r" & \multicolumn{3}{c}{months} & \multicolumn{3}{c}{letters}\\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"model & $L/4$ & $L/2$ & $3L/4$ & $L/4$ & $L/2$ & $3L/4$\\", r"\midrule"] + rows + \
            [r"\bottomrule", r"\end{tabular}"]
    open(R("paper", "tab_splithalf.tex"), "w").write("\n".join(lines) + "\n")


def v32_results():
    """Addendum v3.2: bare cue (question necessary), identity-definition control, relay knockout."""
    rows, b1_ratio, b1_k0_hi, b2_hi, ko_acc, koc_acc, ko_cf, ko_oth, base_acc = [], [], [], [], [], [], [], [], []
    ko_dlp, ko_excess, ko_ncorr = [], [], []
    bare_patch, b2_lo, b1_k0_vs_km, ko_dom = {}, [], [], []
    b1_pt, full_acc = [], []
    holm_p = []
    n_cells, bare_models = 0, set()
    for t, _, disp in MODELS:
        for dm in DOMAINS:
            pb = R("results_v2", "bare", t, f"summary_{dm}.json")
            pc = R("results_v2", "copy", t, f"summary_{dm}.json")
            if not (os.path.exists(pb) and os.path.exists(pc)):
                continue
            B, C = json.load(open(pb)), json.load(open(pc))
            b = B["behaviour"]
            acc = 0.5 * (b["EMIT/P"]["acc"] + b["EMIT/Q"]["acc"])
            if acc <= CHANCE[dm] + GATE:
                rows.append(" & ".join([disp, dm, f"{acc:.2f}"] + ["\\multicolumn{5}{c}{below gate}"]) + r"\\")
                continue
            n_cells += 1
            bare_models.add(t)
            pt = B["patch"]
            for k in ("head_other", "carrier_cf", "defs_cf"):
                bare_patch.setdefault(k, []).append(pt[f"EMIT/{k}"])
            nk0 = ent(B, "zj/carrier/EMIT", 0)["late"]
            nkm = ent(B, "zj/carrier/EMIT", -1)["late"]
            cue = ent(B, "zj/cue_last/EMIT", 0)["late"][0]
            b1_ratio.append(max(abs(nk0[1]), abs(nk0[2])) / cue)
            b1_k0_hi.append(max(abs(nk0[1]), abs(nk0[2])))
            b1_pt.append(nk0[0] / cue); full_acc.append(acc)
            # two-sided bootstrap p for N(k=0) != 0, for Holm across cells
            it = np.array([v for _, v in ent(B, "zj/carrier/EMIT", 0)["late_items"]])
            bm = it[np.random.default_rng(0).integers(0, len(it), (4000, len(it)))].mean(1)
            holm_p.append(float(min(1.0, 2 * min((bm <= 0).mean(), (bm >= 0).mean()))))
            # B2: profile ratio D(0)/D(-1) at the carriers, bare vs copy, paired bootstrap over shared items
            def items(S, k):
                return {i: v for i, v in ent(S, "zj/carrier/DEF", k)["late_items"]}
            b0, bm1, c0, cm1 = items(B, 0), items(B, -1), items(C, 0), items(C, -1)
            ids = sorted(set(b0) & set(bm1) & set(c0) & set(cm1))
            A = np.array([[b0[i], bm1[i], c0[i], cm1[i]] for i in ids])
            rr = np.random.default_rng(0).integers(0, len(ids), (4000, len(ids)))
            M = A[rr].mean(1)
            d = M[:, 0] / M[:, 1] - M[:, 2] / M[:, 3]
            r0 = A.mean(0)
            b2 = (float(r0[0] / r0[1] - r0[2] / r0[3]), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))
            b2_hi.append(b2[2]); b2_lo.append(b2[1])
            b1_k0_vs_km.append(nk0[0] < nkm[0])
            # B3: relay knockout, from the patch records
            recs = jl(R("results_v2", "bare", t, f"{dm}.jsonl"))
            base = {(r["i"], r["need"]): r for r in recs if r.get("kind") != "patch" and r["out"] == "EMIT"}
            pr = [r for r in recs if r.get("kind") == "patch" and "ko" in r]
            okb = [base[(r["i"], r["need"])] for r in pr]
            a_base = float(np.mean([x["acc"] for x in okb]))
            a_ko = float(np.mean([r["ko"]["top1"] == x["ans_tok"] for r, x in zip(pr, okb)]))
            a_koc = float(np.mean([r["ko_ctrl"]["top1"] == x["ans_tok"] for r, x in zip(pr, okb)]))
            # Unconditional switch rates under KO+carrier patch, next to the rate at which plain KO already
            # emits the same donor token (the pre-registered conditional reading needs KO acc > chance+0.20,
            # which no cell meets, so the conditional rate is reported only as a count in the text).
            oth = {(r["i"], r["need"]): base[(r["i"], "Q" if r["need"] == "P" else "P")]["ans_tok"] for r in pr}
            f_cf = float(np.mean([r["ko_carrier_cf"]["top1"] == r["ko_carrier_cf"]["other_tok"] for r in pr]))
            f_cf0 = float(np.mean([r["ko"]["top1"] == r["ko_carrier_cf"]["other_tok"] for r in pr]))
            f_oth = float(np.mean([r["ko_carrier_other"]["top1"] == oth[(r["i"], r["need"])] for r in pr]))
            f_oth0 = float(np.mean([r["ko"]["top1"] == oth[(r["i"], r["need"])] for r in pr]))
            ko_dlp.append(max(abs(float(np.mean([r[k]["lp_ans"] - r["ko"]["lp_ans"] for r in pr])))
                              for k in ("ko_carrier_cf", "ko_carrier_other")))
            ko_excess.append(max(f_cf - f_cf0, f_oth - f_oth0))
            ko_ncorr.append(sum(r["ko"]["top1"] == x["ans_tok"] for r, x in zip(pr, okb)))
            ko_dom.append(dm); base_acc.append(a_base); ko_acc.append(a_ko); koc_acc.append(a_koc); ko_cf.append(f_cf); ko_oth.append(f_oth)
            c = lambda v, f="{:+.3f}": (f + " [" + f + ", " + f + "]").format(*v)
            rows.append(" & ".join([disp, dm, f"{acc:.2f}", c(nk0), c(nkm), f"{cue:.2f}", c(b2, "{:+.2f}"),
                                    f"{a_base:.2f} / {a_ko:.2f} / {a_koc:.2f}"]) + r"\\")
    if not rows:
        open(R("paper", "tab_bare.tex"), "w").write("\\textbf{??} (v3.2 results missing)\n")
        return
    lines = [r"\begin{tabular}{ll c cc c c c}", r"\toprule",
             r" & & & \multicolumn{2}{c}{carriers, late: $N$} & cue & carriers, late & relay: acc\\",
             r"\cmidrule(lr){4-5}",
             r"model & dom. & acc & value $k{=}0$ & operand $k{=}{-1}$ & $N$ & $R_{\text{bare}}-R_{\text{copy}}$ & clean / KO / KO-ctrl\\",
             r"\midrule"] + rows + [r"\bottomrule", r"\end{tabular}"]
    open(R("paper", "tab_bare.tex"), "w").write("\n".join(lines) + "\n")
    if n_cells:
        # Holm across cells for 'N(k=0) != 0'
        order = np.argsort(holm_p)
        m = len(holm_p)
        adj = [min(1.0, max((m - j) * holm_p[order[j]] for j in range(i + 1))) for i in range(m)]
        mac("bareNCells", str(n_cells), "{}")
        mac("bareModels", str(len(bare_models)), "{}")
        mac("bareModelList", _names(bare_models), "{}")
        mac("bareHolmSig", str(sum(a < 0.05 for a in adj)), "{}")
        mac("bareNkZeroBound", max(b1_k0_hi), "{:.3f}")
        mac("bareRatioPct", 100 * max(b1_ratio), "{:.1f}")
        mac("bareBtwoHi", max(b2_hi), "{:+.2f}")
        mac("bareAccMin", min(base_acc)); mac("bareAccMax", max(base_acc))
        mac("koAccMin", min(ko_acc)); mac("koAccMax", max(ko_acc))
        mac("koCtrlAccMin", min(koc_acc)); mac("koCtrlAccMax", max(koc_acc))
        mac("koCtrlDropMax", max(a - c for a, c in zip(base_acc, koc_acc)))
        mac("koChanceMax", max(k - CHANCE[d] for k, d in zip(ko_acc, ko_dom)), "{:+.2f}")
        mac("koCfMin", min(ko_cf)); mac("koCfMax", max(ko_cf))
        mac("bareRatioOverFive", str(sum(r > 0.05 for r in b1_ratio)), "{}")
        mac("bareRatioPtPct", 100 * max(b1_pt), "{:.1f}")
        mac("bareRatioPtOverFive", str(sum(r > 0.05 for r in b1_pt)), "{}")
        mac("bareAccFullMin", min(full_acc)); mac("bareAccFullMax", max(full_acc))
        mac("bareKzeroBelowOp", str(sum(b1_k0_vs_km)), "{}")
        mac("bareBtwoPos", str(sum(l > 0 for l in b2_lo)), "{}")
        mac("bareBtwoLoMin", min(b2_lo), "{:+.2f}")
        hp = bare_patch["head_other"]
        mac("bareHeadFlipMin", min(p["flip_correct"] for p in hp)); mac("bareHeadFlipMax", max(p["flip_correct"] for p in hp))
        cp = bare_patch["carrier_cf"]
        kk = int(round(sum(p["flip_correct"] * p["n_correct"] for p in cp))); nn = sum(p["n_correct"] for p in cp)
        from scipy.stats import beta
        mac("bareCarFlips", str(kk), "{}"); mac("bareCarN", str(nn), "{}")
        mac("bareCarUpper", 100 * float(beta.ppf(0.95, kk + 1, nn - kk)), "{:.1f}")
        mac("bareDefsFlipMin", min(p["flip_correct"] for p in bare_patch["defs_cf"]))
        mac("bareDefsFail", str(sum(p["flip_correct"] < 0.5 for p in bare_patch["defs_cf"])), "{}")
        mac("bareDefsPass", str(sum(p["flip_correct"] >= 0.5 for p in bare_patch["defs_cf"])), "{}")
        mac("bareDefsN", str(len(bare_patch["defs_cf"])), "{}")
        mac("koExcessMax", max(ko_excess), "{:+.3f}")
        mac("koDlpMax", max(ko_dlp), "{:.3f}")
        mac("koNcorrMax", str(max(ko_ncorr)), "{}")
        mac("koN", str(len(pr)), "{}")


def boot_mean(x, n=4000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def question_use(avail):
    """Behavioural question-use test (jcot.question_use): per item, average over the two needs."""
    rows, dm_, dn_, to_, tx_ = [], [], [], [], []
    qu_models = set()
    for t, _, disp in avail:
        for dm in DOMAINS:
            p = R("results_v2", "question_use", t, f"{dm}.jsonl")
            if not os.path.exists(p):
                print("question_use: missing", t, dm)
                continue
            qu_models.add(t)
            by = {}
            for r in jl(p):
                by.setdefault(r["i"], {}).setdefault(r["cond"], []).append(r)
            g = lambda c, f: [np.mean([f(r) for r in v[c]]) for v in by.values()]
            acc = {c: g(c, lambda r: r["acc"]) for c in ("match", "mismatch", "noq")}
            dmis = boot_mean(np.array(acc["mismatch"]) - np.array(acc["match"]))
            dnoq = boot_mean(np.array(acc["noq"]) - np.array(acc["match"]))
            toth = float(np.mean(g("mismatch", lambda r: r["to_other"])))
            toth0 = float(np.mean(g("match", lambda r: r["to_other"])))
            dm_.append(dmis[0]); dn_.append(dnoq[0]); to_.append(toth); tx_.append(toth - toth0)
            c = lambda v: f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"
            rows.append(" & ".join([disp if dm == DOMAINS[0] else "", dm, f"{np.mean(acc['match']):.2f}",
                                    c(dmis), c(dnoq), f"{toth0:.2f}", f"{toth:.2f}"]) + r"\\")
    lines = [r"\begin{tabular}{llccccc}", r"\toprule",
             r"model & dom. & acc (matched) & $\Delta$acc swapped Q & $\Delta$acc no Q & other value (matched) & other value (swapped)\\",
             r"\midrule"] + rows + [r"\bottomrule", r"\end{tabular}"]
    open(R("paper", "tab_question.tex"), "w").write("\n".join(lines) + "\n")
    if not rows:
        return
    mac("quModels", str(len(qu_models)), "{}")
    mac("quMismatchDeltaMin", min(dm_), "{:+.2f}")
    mac("quMismatchDeltaMax", max(dm_), "{:+.2f}")
    mac("quNoqDeltaMin", min(dn_), "{:+.2f}")
    mac("quNoqDeltaMax", max(dn_), "{:+.2f}")
    mac("quToOtherMax", max(to_))
    mac("quToOtherExcessMax", max(tx_), "{:+.2f}")


def probe_results(avail):
    for run, pre in (("main", "probe"), ("bare", "bareProbe")):
        accs_mid, accs_late, nulls, n = [], [], [], 0
        for t, _, _ in avail:
            for dm in DOMAINS:
                p = R("results_v2", run, t, f"probe_need_{dm}.json")
                if not os.path.exists(p):
                    continue
                r = json.load(open(p))
                a = np.array(r["acc"])
                L = len(a)
                accs_mid.append(a[L // 4: 3 * L // 4].mean())
                accs_late.append(a[3 * L // 4:].mean())
                nulls.append(max(n_[1] for n_ in r["null"]))
                n += 1
        if accs_mid:
            mac(pre + "MidMin", min(accs_mid))
            mac(pre + "MidMax", max(accs_mid))
            mac(pre + "LateMin", min(accs_late))
            mac(pre + "NullMax", max(nulls))
            mac(pre + "Cells", str(n), "{}")


def fig_layers(avail):
    """Need effect N per relative depth: carriers vs the last three cue positions (J solid, logit dashed)."""
    if not avail:
        return
    fig, axes = plt.subplots(len(DOMAINS), len(avail), figsize=(6.75, 2.6), sharey="row", squeeze=False)
    for j, (t, _, disp) in enumerate(avail):
        for i, dm in enumerate(DOMAINS):
            S = summ(t, dm)
            ax = axes[i, j]
            for seg, col, lab in (("carrier", INK2, "carriers"), ("cue-3", AQUA, "cue ':'"),
                                  ("cue-2", ORANGE, "cue 'P'"), ("cue_last", BLUE, "cue 'is'")):
                for lens, ls in (("zj", "-"), ("zl", "--")):
                    e = ent(S, f"{lens}/{seg}/EMIT")
                    y = np.array(e["layer"])
                    x = (np.arange(len(y)) + 1) / len(y)
                    ax.plot(x, y, ls, color=col, lw=1.2 if lens == "zj" else 0.9,
                            label=f"{lab} ({'J' if lens == 'zj' else 'logit'})")
            ax.axhline(0, color=INK2, lw=0.4)
            lo, hi = S["band"]
            L = len(y)
            ax.axvspan((lo + 0.5) / L, (hi + 0.5) / L, color="#eeeeee", lw=0, zorder=0)
            if i == 0:
                ax.set_title(disp)
            if j == 0:
                ax.set_ylabel(f"{dm}\nneed effect $N$ (z)")
            if i == len(DOMAINS) - 1:
                ax.set_xlabel("relative depth")
            ax.spines[["top", "right"]].set_visible(False)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "need_layers.pdf"), bbox_inches="tight")
    plt.close(fig)


def _flipc_items(run, t, dm, src):
    """Per item: 0/1 switches to the donor's answer, among prompts answered correctly without patching
    (the pre-registered control metric; same definition as analyze_fm2's flip_correct)."""
    recs = jl(R("results_v2", run, t, f"{dm}.jsonl"))
    base = {(r["i"], r["out"], r["need"]): r for r in recs if r.get("kind") != "patch"}
    out = {}
    for p in recs:
        if p.get("kind") != "patch" or p["out"] != "EMIT" or src not in p:
            continue
        b = base[(p["i"], "EMIT", p["need"])]
        if not b["acc"]:
            continue
        donor = p[src]["other_tok"] if "other_tok" in p[src] else \
            base[(p["i"], "EMIT", "Q" if p["need"] == "P" else "P")]["ans_tok"]
        out.setdefault(p["i"], []).append(int(p[src]["top1"] == donor))
    return out


def fig_patch(avail):
    """Switch rate to the donor prompt's answer among clean-correct prompts (as in tab_main and the text),
    with item-bootstrap CI."""
    if not avail:
        return
    kinds = [("carrier_cf", "carriers $\\leftarrow$ cf. definition", INK2),
             ("other", "carriers $\\leftarrow$ other question", "#aaaaaa"),
             ("defs_cf", "definition line $\\leftarrow$ cf. (control)", BLUE),
             ("cueletter_other", "cue letter $\\leftarrow$ other (control)", ORANGE)]
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 1.9), sharey=True)
    w = 0.8 / len(kinds)
    for i, dm in enumerate(DOMAINS):
        ax = axes[i]
        for k, (key, lab, col) in enumerate(kinds):
            xs, ys, err = [], [], [[], []]
            for j, (t, _, disp) in enumerate(avail):
                it = _flipc_items("main", t, dm, key)
                if not it:
                    continue
                m, lo, hi = _item_boot({a: np.mean(v) for a, v in it.items()})
                # point estimate pooled over prompts, as reported in the text and tab_main
                m = float(np.mean([x for v in it.values() for x in v]))
                assert abs(m - summ(t, dm)["patch"][f"EMIT/{key}"]["flip_correct"]) < 1e-9, (t, dm, key)
                xs.append(j + (k - 1.5) * w)
                ys.append(m)
                err[0].append(max(0.0, m - lo))
                err[1].append(max(0.0, hi - m))
            ax.bar(xs, ys, width=w * 0.85, color=col, label=lab, edgecolor="white", linewidth=0.5,
                   yerr=err, error_kw=dict(lw=0.6, capsize=0, ecolor=INK))
        ax.set_xticks(range(len(avail)))
        ax.set_xticklabels([d for _, _, d in avail], rotation=30, ha="right")
        ax.set_ylim(0, 1)
        ax.set_title(dm)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("correct answers switched\nto donor answer")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.22))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "patching.pdf"), bbox_inches="tight")
    plt.close(fig)


def patch_numbers(avail):
    P = {k: [] for k in ("carrier_cf", "defs_cf", "cueletter_other", "head_other", "other")}
    for t, _, _ in avail:
        for dm in DOMAINS:
            for k in P:
                P[k].append(summ(t, dm)["patch"][f"EMIT/{k}"])
    if not P["carrier_cf"]:
        return
    car = P["carrier_cf"]
    ok = [d["flip_correct"] >= 0.5 and c["flip_correct"] >= 0.5 for d, c in zip(P["defs_cf"], P["cueletter_other"])]
    mac("ctrlPass", str(sum(ok)), "{}")
    mac("ctrlCells", str(len(ok)), "{}")
    mac("carCfFlipsTotal", str(int(round(sum(p["flip_correct"] * p["n_correct"] for p in car)))), "{}")
    mac("carCfNTotal", str(sum(p["n_correct"] for p in car)), "{}")
    # exact one-sided 95% upper bound for zero flips among n prompts (pooled; prompts within items are clustered)
    from scipy.stats import beta
    k, n = int(round(sum(p["flip_correct"] * p["n_correct"] for p in car))), sum(p["n_correct"] for p in car)
    mac("carCfUpper", 100 * float(beta.ppf(0.95, k + 1, n - k)), "{:.1f}")
    mac("carCfDlpMinMean", min(p["dlp"][0] for p in car), "{:+.3f}")
    mac("carCfDlpMaxMean", max(p["dlp"][0] for p in car), "{:+.3f}")
    mac("carCfMaxAbsDacc", max(max(abs(p["dacc"][1]), abs(p["dacc"][2])) for p in car))
    mac("carCfMaxFlip", max(p["flip_correct"] for p in car))
    mac("carCfDlpLo", min(p["dlp"][1] for p in car), "{:+.3f}")
    mac("carCfDlpHi", max(p["dlp"][2] for p in car), "{:+.3f}")
    mac("carOtherMaxFlip", max(p["flip_correct"] for p in P["other"]))
    mac("defsCfMinFlip", min(p["flip_correct"] for p in P["defs_cf"]))
    mac("cueLetterMinFlip", min(p["flip_correct"] for p in P["cueletter_other"]))
    mac("cueLetterMaxFlip", max(p["flip_correct"] for p in P["cueletter_other"]))
    mac("headMaxFlip", max(p["flip_correct"] for p in P["head_other"]))
    mac("headDlpMin", min(p["dlp"][0] for p in P["head_other"]), "{:+.2f}")
    mac("headDlpMax", max(p["dlp"][0] for p in P["head_other"]), "{:+.2f}")


def lag_results():
    """Exploratory lag decomposition: (a) lag-0 share of readout energy on held-out FineWeb text,
    (b) top-1 agreement of the lag-0 part with the full lens, (c) cue need effect split by lag bin."""
    files = sorted(glob.glob(R("results_v2", "lag", "*.json")))
    if not files:
        return
    disp = {"s360": "SmolLM2-360M", "q05": "Qwen2.5-0.5B", "q15": "Qwen2.5-1.5B"}
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 1.8))
    self_mid, top1_mid = [], []
    task = None
    for c, f in zip(PAL, files):
        tag = os.path.basename(f)[:-5]
        r = json.load(open(f))
        edges = r["lag_edges"]
        for dm, ls in zip(DOMAINS, ("-", "--")):
            fw = r["fineweb"][dm]
            sh = np.array(fw["signed_share"])            # [L-1, B]
            x = (np.arange(len(sh)) + 1) / (len(sh) + 1)
            axes[0].plot(x, sh[:, 0], ls, color=c, lw=1.0, label=disp.get(tag, tag) if dm == DOMAINS[0] else None)
            axes[1].plot(x, fw["top1_0"], ls, color=c, lw=1.0)
            L1 = len(sh)
            self_mid.append(float(sh[L1 // 4: 3 * L1 // 4, 0].mean()))
            top1_mid.append(float(np.mean(fw["top1_0"][L1 // 4: 3 * L1 // 4])))
        if "task" in r:
            task = (tag, r)
    axes[0].set_ylabel("lag-0 share of\nreadout energy")
    axes[1].set_ylabel("top-1 agreement,\nlag 0 vs full lens")
    for ax in axes[:2]:
        ax.set_xlabel("relative depth")
        ax.set_ylim(0, 1)
    axes[0].legend(frameon=False, fontsize=5)
    mac("lagSelfMidMin", 100 * min(self_mid), "{:.0f}")
    mac("lagSelfMidMax", 100 * max(self_mid), "{:.0f}")
    mac("lagTopMidMin", 100 * min(top1_mid), "{:.0f}")
    mac("lagTopMidMax", 100 * max(top1_mid), "{:.0f}")
    if task:
        tag, r = task
        names = ["0"] + [f"[{a},{b})" for a, b in zip(edges[1:], edges[2:])] + [f"$\\geq${edges[-1]}"]
        w = 0.38
        shares = []
        for j, dm in enumerate(DOMAINS):
            m = np.array(r["task"][dm]["pos-1"]["mean"])          # [L-1, B]
            L1 = m.shape[0]
            late = m[3 * L1 // 4:].mean(0)
            axes[2].bar(np.arange(len(late)) + (j - 0.5) * w, late, width=w * 0.9, color=[BLUE, ORANGE][j],
                        label=dm, edgecolor="white", linewidth=0.5)
            shares.append(late[0] / late.sum())
        axes[2].set_xticks(range(len(names)))
        axes[2].set_xticklabels(names[:len(late)], rotation=30)
        axes[2].set_xlabel("lag bin")
        axes[2].set_ylabel("cue need effect,\nlast quarter ($z$)")
        axes[2].set_title(disp.get(tag, tag))
        axes[2].legend(frameon=False, fontsize=5)
        mac("lagCueSelfMin", 100 * min(shares), "{:.0f}")
        mac("lagCueSelfMax", 100 * max(shares), "{:.0f}")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "lag.pdf"), bbox_inches="tight")
    plt.close(fig)


def head_checks():
    import re
    vals = {"float32": [], "bfloat16": []}
    for f in glob.glob(R("results_v2", "jobq", "done", "01*_check_heads*.log")):
        for line in open(f):
            m = re.search(r"^(\S+) kind=\S+ scalar=\S+ max_rel_err=(\S+)", line)
            if m:
                bf = any(k in m.group(1) for k in ("2.5-3B", "SmolLM3", "Falcon3"))
                vals["bfloat16" if bf else "float32"].append(float(m.group(2)))
    def bound(x):  # smallest 1-significant-digit number >= x
        e = int(np.floor(np.log10(x)))
        m = int(np.ceil(x / 10 ** e - 1e-12))
        if m == 10:
            m, e = 1, e + 1
        return f"${m}\\times10^{{{e}}}$"
    if vals["float32"]:
        mac("checkHeadMax", bound(max(vals["float32"])))
    if vals["bfloat16"]:
        mac("checkHeadMaxBf", bound(max(vals["bfloat16"])))


# ------------------------------------------------------------------ analyses added after review 2 (post hoc)
def _rv(dm):
    import sys
    sys.path.insert(0, ROOT)
    from jcot.fm2 import DOMAINS as D_, readout_values
    return readout_values(D_[dm])


def _item_boot(per_item, n=4000, seed=0):
    x = np.array(list(per_item.values()), float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def carrier_patch_lp():
    """F2: per-cell change in log p(answer) and log p(X*) when carriers come from the cf prompt."""
    sig_ans, sig_xs, max_ans, max_xs, rows = 0, 0, 0.0, 0.0, []
    valid_k, valid_n = 0, 0
    by_run = {"main": [0, 0], "bare": [0, 0]}
    for run in ("main", "bare"):
        for t, _, disp in MODELS:
            for dm in DOMAINS:
                f = R("results_v2", run, t, f"{dm}.jsonl")
                sp = R("results_v2", run, t, f"summary_{dm}.json")
                if not (os.path.exists(f) and os.path.exists(sp)):
                    continue
                S = json.load(open(sp))
                b = S["behaviour"]
                if 0.5 * (b["EMIT/P"]["acc"] + b["EMIT/Q"]["acc"]) <= CHANCE[dm] + GATE:
                    continue
                rv = _rv(dm)
                recs = jl(f)
                base = {(r["i"], r["out"], r["need"]): r for r in recs if r.get("kind") != "patch"}
                da, dx = {}, {}
                for r in recs:
                    if r.get("kind") != "patch" or r["out"] != "EMIT" or "carrier_cf" not in r:
                        continue
                    b0 = base[(r["i"], "EMIT", r["need"])]
                    cf = base[(r["i"], "EMIT_CF", r["need"])]
                    j = rv.index(cf["ans"])
                    lx0 = b0["cand_lp"][j] + np.log(b0["mass"])
                    da.setdefault(r["i"], []).append(r["carrier_cf"]["lp_ans"] - b0["lp_ans"])
                    dx.setdefault(r["i"], []).append(r["carrier_cf"]["lp_other"] - lx0)
                ca = _item_boot({k: np.mean(v) for k, v in da.items()})
                cx = _item_boot({k: np.mean(v) for k, v in dx.items()})
                sig_ans += (ca[1] > 0 or ca[2] < 0); sig_xs += (cx[1] > 0 or cx[2] < 0)
                max_ans = max(max_ans, abs(ca[0])); max_xs = max(max_xs, cx[0])
                P = S["patch"]
                ctrl = P["EMIT/defs_cf"]["flip_correct"] >= 0.5 and (
                    run == "bare" or P["EMIT/cueletter_other"]["flip_correct"] >= 0.5)
                pc = P["EMIT/carrier_cf"]
                if ctrl:
                    valid_k += int(round(pc["flip_correct"] * pc["n_correct"])); valid_n += pc["n_correct"]
                    by_run[run][0] += int(round(pc["flip_correct"] * pc["n_correct"])); by_run[run][1] += pc["n_correct"]
                c = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
                rows.append(" & ".join([{"main": "standard", "bare": "bare"}[run], disp, dm, c(ca), c(cx),
                                        "yes" if ctrl else "no"]) + r"\\")
    if not rows:
        return
    from scipy.stats import beta
    n_cells = len(rows)
    mac("carLpCells", str(n_cells), "{}")
    mac("carLpSigAns", str(sig_ans), "{}"); mac("carLpSigXs", str(sig_xs), "{}")
    mac("carLpMaxAns", max_ans, "{:.3f}"); mac("carLpMaxXs", max_xs, "{:.3f}")
    mac("carValidFlips", str(valid_k), "{}"); mac("carValidN", str(valid_n), "{}")
    mac("carValidUpper", 100 * float(beta.ppf(0.95, valid_k + 1, valid_n - valid_k)), "{:.1f}")
    for run, nm in (("main", "Std"), ("bare", "Bare")):
        k_, n_ = by_run[run]
        if n_:
            mac(f"carValid{nm}Flips", str(k_), "{}"); mac(f"carValid{nm}N", str(n_), "{}")
            mac(f"carValid{nm}Upper", 100 * float(beta.ppf(0.95, k_ + 1, n_ - k_)), "{:.1f}")
    lines = [r"\begin{tabular}{lllccc}", r"\toprule",
             r"cue & model & dom. & $\Delta\log p(\text{answer})$ & $\Delta\log p(X^\ast)$ & controls pass\\",
             r"\midrule"] + rows + [r"\bottomrule", r"\end{tabular}"]
    open(R("paper", "tab_carlp.tex"), "w").write("\n".join(lines) + "\n")


def defs_tokens_table():
    """F1: readouts at the needed definition's post-operand token Pn (late layers), bare vs copy."""
    rows, nz, nsig, rd, rpos, ndr, cpn, ratio_car = [], [], 0, [], 0, [], [], []
    on_rd, dz_b, dz_c, dz_l = [], [], [], []
    for t, _, disp in MODELS:
        for dm in DOMAINS:
            fb = R("results_v2", "bare", t, f"defs_tokens_{dm}.json")
            fc = R("results_v2", "copy", t, f"defs_tokens_{dm}.json")
            sb = R("results_v2", "bare", t, f"summary_{dm}.json")
            if not (os.path.exists(fb) and os.path.exists(fc) and os.path.exists(sb)):
                continue
            Sb = json.load(open(sb))
            b = Sb["behaviour"]
            if 0.5 * (b["EMIT/P"]["acc"] + b["EMIT/Q"]["acc"]) <= CHANCE[dm] + GATE:
                continue
            B, C = json.load(open(fb)), json.load(open(fc))
            g = lambda X, key, k: X[key][str(k)]
            n0, nm = g(B, "zj/Pn/N", 0)["late"], g(B, "zj/Pn/N", -1)["late"]
            c0 = g(C, "zj/Pn/N", 0)["late"]
            nz.append(n0[0]); nsig += n0[1] > 0; cpn.append(c0[0])
            car0 = ent(Sb, "zj/carrier/EMIT", 0)["late"][0]
            ratio_car.append(n0[0] / car0 if car0 > 0 else np.inf)
            # D-profile ratio D(0)/D(-1) at Pn, bare vs copy, paired item bootstrap
            it = lambda X, k: {a: v for a, v in g(X, "zj/Pn/D", k)["items"]}
            b0, bm, q0, qm = it(B, 0), it(B, -1), it(C, 0), it(C, -1)
            ids = sorted(set(b0) & set(bm) & set(q0) & set(qm))
            A = np.array([[b0[i], bm[i], q0[i], qm[i]] for i in ids])
            M = A[np.random.default_rng(0).integers(0, len(ids), (4000, len(ids)))].mean(1)
            d = M[:, 0] / M[:, 1] - M[:, 2] / M[:, 3]
            r0 = A.mean(0)
            dd = (float(r0[0] / r0[1] - r0[2] / r0[3]), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))
            rd.append(dd); rpos += dd[1] > 0
            # same profile ratio at the operand token itself
            itO = lambda X, k: {a: v for a, v in g(X, "zj/On/D", k)["items"]}
            o0, om, p0, pm = itO(B, 0), itO(B, -1), itO(C, 0), itO(C, -1)
            idO = sorted(set(o0) & set(om) & set(p0) & set(pm))
            AO = np.array([[o0[i], om[i], p0[i], pm[i]] for i in idO])
            MO = AO[np.random.default_rng(0).integers(0, len(idO), (4000, len(idO)))].mean(1)
            dO = MO[:, 0] / MO[:, 1] - MO[:, 2] / MO[:, 3]
            on_rd.append((float(np.percentile(dO, 2.5)), float(np.percentile(dO, 97.5))))
            ndr.append(n0[0] / g(B, "zj/Pn/D", 0)["late"][0])
            dz_b.append(g(B, "zj/Pn/D", 0)["late"][0]); dz_c.append(g(C, "zj/Pn/D", 0)["late"][0])
            dz_l.append(g(B, "zl/Pn/D", 0)["late"][0])
            c = lambda v, f="{:+.3f}": (f + " [" + f + ", " + f + "]").format(*v)
            rows.append(" & ".join([disp, dm, c(n0), c(nm), c(c0), f"{dz_b[-1]:.2f} / {dz_c[-1]:.2f}",
                                    f"{r0[0] / r0[1]:.2f} / {r0[2] / r0[3]:.2f}",
                                    c(dd, "{:+.2f}")]) + r"\\")
    if not rows:
        return
    mac("pnCells", str(len(rows)), "{}")
    mac("pnNzeroMin", min(nz), "{:.3f}"); mac("pnNzeroMax", max(nz), "{:.3f}")
    mac("pnNsig", str(nsig), "{}")
    mac("pnCopyNzeroMin", min(cpn), "{:.3f}"); mac("pnCopyNzeroMax", max(cpn), "{:.3f}")
    mac("pnRpos", str(rpos), "{}")
    mac("pnNDratioMax", max(ndr), "{:.2f}")
    mac("pnOverCarMin", min(ratio_car), "{:.1f}")
    mac("pnDzeroLogitMin", min(dz_l)); mac("pnDzeroLogitMax", max(dz_l))
    mac("pnDzeroBareMin", min(dz_b)); mac("pnDzeroBareMax", max(dz_b))
    mac("pnDzeroCopyMin", min(dz_c)); mac("pnDzeroCopyMax", max(dz_c))
    mac("pnDzeroCopyHigher", str(sum(c_ >= b_ for b_, c_ in zip(dz_b, dz_c))), "{}")
    mac("onRpos", str(sum(lo > 0 for lo, _ in on_rd)), "{}")
    mac("onRneg", str(sum(hi < 0 for _, hi in on_rd)), "{}")
    mac("onRloMin", min(lo for lo, _ in on_rd)); mac("onRhiMax", max(hi for _, hi in on_rd))
    lines = [r"\begin{tabular}{ll ccc c c c}", r"\toprule",
             r" & & \multicolumn{3}{c}{need effect $N$ at the post-operand token} & $D(0)$ & $D(0)/D(-1)$ & \\",
             r"\cmidrule(lr){3-5}",
             r"model & dom. & bare, value & bare, operand & copy, value & bare / copy & bare / copy & bare$-$copy\\",
             r"\midrule"] + rows + [r"\bottomrule", r"\end{tabular}"]
    open(R("paper", "tab_defs.tex"), "w").write("\n".join(lines) + "\n")


def review_misc(avail):
    """M2, M5c, M7, minor items: paired value-vs-operand need effects, need-profile bare vs copy,
    KO margins, carrier-only J-vs-logit bound, definition-line lens sensitivity, probe early layers."""
    # paired N(0) - N(-1) at the carriers, late layers (main and bare)
    below, cells = 0, 0
    for run in ("main", "bare"):
        for t, _, _ in MODELS:
            for dm in DOMAINS:
                p = R("results_v2", run, t, f"summary_{dm}.json")
                if not os.path.exists(p):
                    continue
                S = json.load(open(p))
                b = S["behaviour"]
                if 0.5 * (b["EMIT/P"]["acc"] + b["EMIT/Q"]["acc"]) <= CHANCE[dm] + GATE:
                    continue
                a = {i: v for i, v in ent(S, "zj/carrier/EMIT", 0)["late_items"]}
                m = {i: v for i, v in ent(S, "zj/carrier/EMIT", -1)["late_items"]}
                d = _item_boot({i: a[i] - m[i] for i in a if i in m})
                below += d[2] < 0; cells += 1
    if cells:
        mac("pairedBelow", str(below), "{}"); mac("pairedCells", str(cells), "{}")
    # need-profile R^N = N(0)/N(-1) at the carriers, bare vs copy
    rn_pos, rn_cells = 0, 0
    for t, _, _ in MODELS:
        for dm in DOMAINS:
            pb, pc = R("results_v2", "bare", t, f"summary_{dm}.json"), R("results_v2", "copy", t, f"summary_{dm}.json")
            if not (os.path.exists(pb) and os.path.exists(pc)):
                continue
            B, C = json.load(open(pb)), json.load(open(pc))
            b = B["behaviour"]
            if 0.5 * (b["EMIT/P"]["acc"] + b["EMIT/Q"]["acc"]) <= CHANCE[dm] + GATE:
                continue
            it = lambda S, k: {i: v for i, v in ent(S, "zj/carrier/EMIT", k)["late_items"]}
            b0, bm, c0, cm = it(B, 0), it(B, -1), it(C, 0), it(C, -1)
            ids = sorted(set(b0) & set(bm) & set(c0) & set(cm))
            A = np.array([[b0[i], bm[i], c0[i], cm[i]] for i in ids])
            M = A[np.random.default_rng(0).integers(0, len(ids), (4000, len(ids)))].mean(1)
            d = M[:, 0] / M[:, 1] - M[:, 2] / M[:, 3]
            rn_pos += np.percentile(d, 2.5) > 0; rn_cells += 1
    if rn_cells:
        mac("needProfilePos", str(rn_pos), "{}")
    # KO: margin p(answer) - p(other variable's value), clean vs knockout (bare runs, patched items)
    mk, mc, dko = [], [], []
    for t, _, _ in MODELS:
        for dm in DOMAINS:
            f = R("results_v2", "bare", t, f"{dm}.jsonl")
            if not os.path.exists(f):
                continue
            rv = _rv(dm)
            recs = jl(f)
            base = {(r["i"], r["need"]): r for r in recs if r.get("kind") != "patch" and r["out"] == "EMIT"}
            pr = [r for r in recs if r.get("kind") == "patch" and "ko" in r]
            if not pr:
                continue
            ko, cl, kc = [], [], []
            for r in pr:
                b0 = base[(r["i"], r["need"])]
                xo = b0["xQ"] if r["need"] == "P" else b0["xP"]
                po = np.exp(b0["cand_lp"][rv.index(xo)]) * b0["mass"]
                cl.append(np.exp(b0["lp_ans"]) - po)
                ko.append(np.exp(r["ko"]["lp_ans"]) - np.exp(r["ko"]["lp_other"]))
                kc.append(int(r["ko_ctrl"]["top1"] == b0["ans_tok"]) - b0["acc"])
            mk.append(float(np.mean(ko))); mc.append(float(np.mean(cl))); dko.append(float(np.mean(kc)))
    if mk:
        mac("koMarginMax", max(abs(x) for x in mk), "{:.4f}")
        mac("cleanMarginMin", min(mc))
        mac("koCtrlDiffMin", min(dko), "{:+.2f}"); mac("koCtrlDiffMax", max(dko), "{:+.2f}")
    # lens: carrier-only |J - logit| for N(k=0), and definition-line operand D(-1), middle band
    carJL, opJ, opL = [], [], []
    for t, _, _ in avail:
        for dm in DOMAINS:
            S = summ(t, dm)
            j = np.array(ent(S, "zj/carrier/EMIT")["layer"]); g = np.array(ent(S, "zl/carrier/EMIT")["layer"])
            carJL.append(float(np.abs(j - g).max()))
            opJ.append(ent(S, "zj/defs/DEF", -1)["band"][0]); opL.append(ent(S, "zl/defs/DEF", -1)["band"][0])
    if carJL:
        mac("carJLmax", max(carJL), "{:.3f}")
        mac("defsOpJmin", min(opJ)); mac("defsOpJmax", max(opJ))
        mac("defsOpLmin", min(opL)); mac("defsOpLmax", max(opL))
        mac("defsOpRatioMin", min(a / b for a, b in zip(opJ, opL)), "{:.1f}")
        mac("defsOpRatioMax", max(a / b for a, b in zip(opJ, opL)), "{:.1f}")
    # probe: early layers [0, L/4)
    early = []
    for t, _, _ in avail:
        for dm in DOMAINS:
            p = R("results_v2", "main", t, f"probe_need_{dm}.json")
            if os.path.exists(p):
                a = np.array(json.load(open(p))["acc"])
                early.append(a[: len(a) // 4].mean())
    if early:
        mac("probeEarlyMin", min(early)); mac("probeEarlyMax", max(early))


def _join(n):
    """Join display strings for running text."""
    n = list(n)
    return n[0] if len(n) == 1 else ", ".join(n[:-1]) + (" and " if len(n) == 2 else ", and ") + n[-1]


def _names(tags):
    """Display names of the given model tags, in MODELS order, joined for running text."""
    n = [disp for t, _, disp in MODELS if t in tags]
    return n[0] if len(n) == 1 else ", ".join(n[:-1]) + (" and " if len(n) == 2 else ", and ") + n[-1]


def _bare_gate(t, dm):
    """EMIT accuracy of the bare design (eligibility gate for v3.3/v3.4), or None if not run."""
    sb = R("results_v2", "bare", t, f"summary_{dm}.json")
    if os.path.exists(sb):
        b = json.load(open(sb))["behaviour"]
        return 0.5 * (b["EMIT/P"]["acc"] + b["EMIT/Q"]["acc"])
    if os.path.exists(R("results_v2", "bare_beh", t, f"{dm}.jsonl")):
        # gate from a behaviour-only bare run (same items, no lens fit needed)
        bb = [r for r in jl(R("results_v2", "bare_beh", t, f"{dm}.jsonl")) if r["out"] == "EMIT"]
        return float(np.mean([r["acc"] for r in bb]))
    return None


def locate_results():
    """Addendum v3.3: which tokens of the needed definition does the cue read? (results_v2/locate)"""
    conds = ["clean", "ko_all", "ko_On", "ko_Pn", "ko_Do", "keep_On", "keep_Pn", "keep_Dn"]
    rows, keep_ok, r1, r2, cells = [], 0, 0, 0, 0
    pn_drop, pn_dlp, do_gain, on_vs_dn, on_other, clean_other = [], [], [], [], [], []
    loc_models = set()
    acc_all = {c: [] for c in conds}
    sw = {k: [] for k in ("On", "Pn", "Dn")}
    for t, _, disp in MODELS:
        for dm in DOMAINS:
            f = R("results_v2", "locate", t, f"{dm}.jsonl")
            gate_acc = _bare_gate(t, dm)
            if gate_acc is None or not os.path.exists(f) or gate_acc <= CHANCE[dm] + GATE:
                continue
            recs = jl(f)
            cells += 1
            loc_models.add(t)
            acc = {c: float(np.mean([r[c]["top1"] == r["ans_tok"] for r in recs])) for c in conds}
            corr = [r for r in recs if r["clean"]["top1"] == r["ans_tok"]]
            s_ = {k: float(np.mean([r[f"patch_{k}_cf"]["top1"] == r["xs_tok"] for r in corr])) if corr else float("nan")
                  for k in sw}
            for c in conds:
                acc_all[c].append(acc[c])
            pn_drop.append(acc["clean"] - acc["ko_Pn"])
            pn_dlp.append(max(abs(float(np.mean([r[c]["lp_ans"] - r["clean"]["lp_ans"] for r in recs])))
                              for c in ("ko_Pn", "patch_Pn_cf")))
            do_gain.append(acc["ko_Do"] - acc["clean"])
            ans = {(r["i"], r["need"]): r["ans_tok"] for r in recs}
            oth = [ans[(r["i"], "Q" if r["need"] == "P" else "P")] for r in recs]
            on_other.append(float(np.mean([r["ko_On"]["top1"] == o for r, o in zip(recs, oth)])))
            clean_other.append(float(np.mean([r["clean"]["top1"] == o for r, o in zip(recs, oth)])))
            on_vs_dn.append(abs(s_["On"] - s_["Dn"]))
            for k in sw:
                sw[k].append(s_[k])
            ch = CHANCE[dm]
            keep_ok += acc["keep_Dn"] >= acc["clean"] - 0.15
            r1 += acc["keep_Pn"] > ch + GATE and s_["Pn"] >= 0.25
            r2 += acc["keep_On"] > ch + GATE
            rows.append(" & ".join([disp, dm, str(len(recs))] + [f"{acc[c]:.2f}" for c in conds]
                                   + [f"{s_[k]:.2f}" for k in ("On", "Pn", "Dn")]) + r"\\")
    if not rows:
        return
    mac("locCells", str(cells), "{}")
    mac("locModels", str(len(loc_models)), "{}")
    mac("locModelList", _names(loc_models), "{}")
    mac("locKeepOk", str(keep_ok), "{}"); mac("locRone", str(r1), "{}"); mac("locRtwo", str(r2), "{}")
    for c, nm in (("ko_On", "KoOn"), ("ko_Pn", "KoPn"), ("ko_Do", "KoDo"), ("keep_On", "KeepOn"),
                  ("keep_Pn", "KeepPn"), ("keep_Dn", "KeepDn"), ("clean", "Clean"), ("ko_all", "KoAll")):
        mac(f"loc{nm}Min", min(acc_all[c])); mac(f"loc{nm}Max", max(acc_all[c]))
    for k in sw:
        mac(f"locSw{k}Min", min(sw[k])); mac(f"locSw{k}Max", max(sw[k]))
    mac("locPnDropMax", max(pn_drop)); mac("locPnDlpMax", max(pn_dlp))
    mac("locDoGainMin", min(do_gain)); mac("locDoGainMax", max(do_gain))
    mac("locOnDnDiffMax", max(on_vs_dn))
    mac("locKoOnOtherMin", min(on_other)); mac("locKoOnOtherMax", max(on_other))
    mac("locCleanOtherMax", max(clean_other))
    head = (r"model & dom. & $n$ & clean & all & $O_n$ & $P_n$ & $D_o$ & $O_n$ & $P_n$ & $D_n$ & $O_n$ & $P_n$ & $D_n$\\")
    lines = [r"\begin{tabular}{llc c cccc ccc ccc}", r"\toprule",
             r" & & & & \multicolumn{4}{c}{cue blocked from} & \multicolumn{3}{c}{cue sees only (of Q + defs)} & \multicolumn{3}{c}{patched from cf: $\to X^\ast$}\\",
             r"\cmidrule(lr){5-8}\cmidrule(lr){9-11}\cmidrule(lr){12-14}", head, r"\midrule"] + rows + \
            [r"\bottomrule", r"\end{tabular}"]
    open(R("paper", "tab_locate.tex"), "w").write("\n".join(lines) + "\n")


def relation_results():
    """Addendum v3.4: relation swap, layer-restricted operand knockouts, question knockout (results_v2/relation)."""
    trows, rrows = [], []
    n_cells, models = 0, set()
    sanity = s1 = s2 = s3 = s3d = tpass = 0
    rel_pass = []
    ge_late, lt_late_diff, ge_mid, lt_mid_diff, ge_early = [], [], [], [], []
    xm, oth_rel, hq_drop, hq_oth, keep_rel_xm, sw_on, sw_r, n_skip = [], [], [], [], [], [], [], []
    for t, _, disp in MODELS:
        for dm in DOMAINS:
            f = R("results_v2", "relation", t, f"{dm}.jsonl")
            g = _bare_gate(t, dm)
            if g is None or not os.path.exists(f) or g <= CHANCE[dm] + GATE:
                continue
            recs = jl(f)
            meta = json.load(open(R("results_v2", "relation", t, "meta.json")))
            q1, q2, q3 = meta["cuts"]
            n_cells += 1; models.add(t)
            ch = CHANCE[dm]
            A = lambda c: float(np.mean([r[c]["top1"] == r["ans_tok"] for r in recs]))
            P = lambda c, rr=recs: float(np.mean([r[c]["top1"] == r["pred_tok"] for r in rr])) if rr else float("nan")
            O = lambda c: float(np.mean([r[c]["top1"] == r["oth_tok"] for r in recs]))
            corr = [r for r in recs if r["clean"]["top1"] == r["ans_tok"]]
            clean = A("clean")
            x_rel, sp_on, sp_r, k_rel = P("rel_clean"), P("patch_On_rel", corr), P("patch_R_rel", corr), P("keep_On_rel")
            ok = x_rel > ch + GATE
            sanity += ok
            if ok:
                rel_pass.append(dict(name=f"{disp} {dm}", xm=x_rel, thr=ch + GATE, on=sp_on, r=sp_r, keep=k_rel, n=len(corr)))
            s1 += ok and sp_on >= 0.25; s2 += ok and sp_r >= 0.25; s3 += ok and k_rel > ch + GATE
            s3d += k_rel > ch + GATE
            gl, ll = A(f"ko_On_ge_{q3}"), A(f"ko_On_lt_{q3}")
            tpass += gl <= ch + 0.10 and ll >= clean - 0.15
            ge_late.append(gl); lt_late_diff.append(ll - clean)
            ge_mid.append(A(f"ko_On_ge_{q2}")); lt_mid_diff.append(A(f"ko_On_lt_{q2}") - clean)
            ge_early.append(A(f"ko_On_ge_{q1}"))
            xm.append(x_rel); oth_rel.append(O("rel_clean")); keep_rel_xm.append(k_rel)
            sw_on.append(sp_on); sw_r.append(sp_r)
            hq_drop.append(A("ko_Hq") - clean); hq_oth.append(O("ko_Hq") - O("clean"))
            n_skip.append(2 * meta["n_use"] - len(recs))
            trows.append(" & ".join([disp, dm, str(len(recs)), f"{clean:.2f}", f"{A('ko_Hq'):.2f}"]
                                    + [f"{A(f'ko_On_lt_{c}'):.2f} / {A(f'ko_On_ge_{c}'):.2f}" for c in (q1, q2, q3)]
                                    + [f"{A('ko_On'):.2f}"]) + r"\\")
            rrows.append(" & ".join([disp, dm, f"{ch + GATE:.2f}", f"{x_rel:.2f}", f"{O('rel_clean'):.2f}",
                                     f"{k_rel:.2f}", f"{sp_on:.2f}", f"{sp_r:.2f}"]) + r"\\")
    if not trows:
        return
    mac("relCells", str(n_cells), "{}"); mac("relModels", str(len(models)), "{}")
    mac("relModelList", _names(models), "{}")
    if rel_pass:
        mac("relPassName", " and ".join(d["name"] for d in rel_pass), "{}")
        for k, nm in (("xm", "Xm"), ("thr", "Thr"), ("on", "On"), ("r", "R"), ("keep", "Keep")):
            mac(f"relPass{nm}", min(d[k] for d in rel_pass)) if len(rel_pass) == 1 else None
        mac("relPassN", str(min(d["n"] for d in rel_pass)), "{}")
    mac("relSanity", str(sanity), "{}"); mac("relSone", str(s1), "{}"); mac("relStwo", str(s2), "{}")
    mac("relSthree", str(s3), "{}"); mac("relSthreeDescr", str(s3d), "{}"); mac("relT", str(tpass), "{}")
    mac("relGeLateMax", max(ge_late)); mac("relGeMidMax", max(ge_mid)); mac("relGeEarlyMax", max(ge_early))
    mac("relLtLateDiffMin", min(lt_late_diff), "{:+.2f}"); mac("relLtLateDiffMax", max(lt_late_diff), "{:+.2f}")
    mac("relLtMidDiffMin", min(lt_mid_diff), "{:+.2f}")
    mac("relLtMidDiffMax", max(lt_mid_diff), "{:+.2f}")
    mac("relXmMin", min(xm)); mac("relXmMax", max(xm))
    mac("relOthMin", min(oth_rel)); mac("relOthMax", max(oth_rel))
    mac("relKeepXmMin", min(keep_rel_xm)); mac("relKeepXmMax", max(keep_rel_xm))
    mac("relSwOnMin", min(sw_on)); mac("relSwOnMax", max(sw_on)); mac("relSwRMin", min(sw_r)); mac("relSwRMax", max(sw_r))
    mac("relHqDiffMin", min(hq_drop), "{:+.2f}"); mac("relHqDiffMax", max(hq_drop), "{:+.2f}")
    mac("relHqOthMax", max(hq_oth), "{:+.2f}")
    mac("relSkipMax", str(max(n_skip)), "{}")
    lines = [r"\begin{tabular}{llc cc ccc c}", r"\toprule",
             r" & & & & & \multicolumn{3}{c}{cue blocked from $O_n$ before / from layer $\ell$} & \\",
             r"\cmidrule(lr){6-8}",
             r"model & dom. & $n$ & clean & no $H_q$ & $\lfloor L/4\rfloor$ & $\lfloor L/2\rfloor$ & $\lfloor 3L/4\rfloor$ & all\\",
             r"\midrule"] + trows + [r"\bottomrule", r"\end{tabular}"]
    open(R("paper", "tab_timing.tex"), "w").write("\n".join(lines) + "\n")
    lines = [r"\begin{tabular}{ll c cc c cc}", r"\toprule",
             r" & & & \multicolumn{2}{c}{``before'' prompt} & sees only $O_n$ & \multicolumn{2}{c}{patched: $\to X^-$}\\",
             r"\cmidrule(lr){4-5}\cmidrule(lr){7-8}",
             r"model & dom. & thr. & $X^-$ & other var. & $X^-$ & $O_n$ & rel.\\", r"\midrule"] + rrows + \
            [r"\bottomrule", r"\end{tabular}"]
    open(R("paper", "tab_relation.tex"), "w").write("\n".join(lines) + "\n")


def need_results():
    """Addendum v3.5: route of the asked variable to the cue when the question line is blocked (results_v2/need)."""
    rows, n_cells, models = [], 0, set()
    san = v1 = v2 = 0
    need_pass, need_fail = [], []
    vals = {k: [] for k in ("hq", "hqc", "mid", "C", "D", "Dn", "Do", "pC")}
    for t, _, disp in MODELS:
        for dm in DOMAINS:
            f = R("results_v2", "need", t, f"{dm}.jsonl")
            g = _bare_gate(t, dm)
            if g is None or not os.path.exists(f) or g <= CHANCE[dm] + GATE:
                continue
            recs = jl(f)
            n_cells += 1; models.add(t)
            A = lambda c: float(np.mean([r[c]["top1"] == r["ans_tok"] for r in recs]))
            base = [r for r in recs if r["ko_Hq"]["top1"] == r["ans_tok"]]
            corr = [r for r in recs if r["clean"]["top1"] == r["ans_tok"]]
            SW = lambda c, rr=base: float(np.mean([r[c]["top1"] == r["oth_tok"] for r in rr])) if rr else float("nan")
            clean, hq = A("clean"), A("ko_Hq")
            sw = {k: SW(f"koHq_patch_{k}") for k in ("mid", "C", "D", "Dn", "Do")}
            ok = hq >= clean - 0.15 and sw["mid"] >= 0.50
            san += ok; v1 += ok and sw["C"] >= 0.25; v2 += ok and sw["D"] >= 0.25
            if ok:
                need_pass.append((f"{disp} {dm}", sw["D"], sw["C"]))
            else:
                need_fail.append(f"{disp} {dm}")
            pc = SW("patch_C", corr)
            for k, v in (("hq", hq - clean), ("hqc", A("ko_Hq_C") - clean), ("pC", pc)):
                vals[k].append(v)
            for k in sw:
                vals[k].append(sw[k])
            rows.append(" & ".join([disp, dm, str(len(recs)), f"{clean:.2f}", f"{hq:.2f}", f"{A('ko_Hq_C'):.2f}"]
                                   + [f"{sw[k]:.2f}" for k in ("mid", "C", "D", "Dn", "Do")] + [f"{pc:.2f}"]) + r"\\")
    if not rows:
        return
    mac("needCells", str(n_cells), "{}"); mac("needModelList", _names(models), "{}")
    if need_pass:
        mac("needPassNames", _join(n for n, _, _ in need_pass), "{}")
        mac("needPassDMin", min(d for _, d, _ in need_pass)); mac("needPassDMax", max(d for _, d, _ in need_pass))
        mac("needPassCMax", max(c for _, _, c in need_pass))
    mac("needFailNames", _join(need_fail) if need_fail else "none", "{}")
    mac("needSanity", str(san), "{}"); mac("needVone", str(v1), "{}"); mac("needVtwo", str(v2), "{}")
    for k, nm in (("hq", "HqDiff"), ("hqc", "HqCDiff")):
        mac(f"need{nm}Min", min(vals[k]), "{:+.2f}"); mac(f"need{nm}Max", max(vals[k]), "{:+.2f}")
    for k, nm in (("mid", "Mid"), ("C", "C"), ("D", "D"), ("Dn", "Dn"), ("Do", "Do"), ("pC", "PatchC")):
        mac(f"needSw{nm}Min", min(vals[k])); mac(f"needSw{nm}Max", max(vals[k]))
    lines = [r"\begin{tabular}{llc ccc ccccc c}", r"\toprule",
             r" & & & & \multicolumn{2}{c}{cue blocked from} & \multicolumn{5}{c}{blocked from $H_q$; patched from other-question prompt: $\to$ other} & \\",
             r"\cmidrule(lr){5-6}\cmidrule(lr){7-11}",
             r"model & dom. & $n$ & clean & $H_q$ & $H_q$+car. & all & car. & defs & $D_n$ & $D_o$ & car.\\", r"\midrule"] + rows + \
            [r"\bottomrule", r"\end{tabular}"]
    open(R("paper", "tab_need.tex"), "w").write("\n".join(lines) + "\n")


def review_results():
    """Analyses added after external review (results_v2/review, jcot/review_analyses.py; post hoc)."""
    srows, drows, lrows, brows, dfull = [], [], [], [], []
    sel = {k: [] for k in ("acc", "paired", "sensitivity", "cond_select", "other_value", "first_def")}
    selstd = {k: [] for k in ("acc", "paired", "sensitivity", "cond_select")}
    dec = {}
    lo = {k: [] for k in ("patch_On", "patch_Pn", "patch_Dn", "patch_carrier_cf", "ko_On_dacc", "ko_Pn_dacc",
                          "ko_Do_dacc", "ko_ctrl_dacc", "ko_Pn_dlp", "ko_ctrl_dlp")}
    rat = {k: [] for k in ("Pn/D(0)", "Pn/D(-1)", "car/D(0)", "car/D(-1)", "On/D(0)", "On/D(-1)")}
    ratsig = {k: [0, 0] for k in rat}
    clus_w, persist_shift, onset_n = [], 0, 0
    lovo, both_vals = {}, {k: [] for k in ("koOn", "other", "swPn", "items", "koPnDrop", "carSw")}
    reliable = []
    for t, _, disp in MODELS:
        for dm in DOMAINS:
            f = R("results_v2", "review", f"{t}_{dm}.json")
            if not os.path.exists(f):
                continue
            d = json.load(open(f))
            g = _bare_gate(t, dm)
            elig = g is not None and g > CHANCE[dm] + GATE
            # selection: standard design (main runs) and bare design
            sm, sb = d.get("selection/main"), d.get("selection/bare")
            cells = []
            for S, store in ((sm, selstd), (sb, sel)):
                if S:
                    for k in store:
                        store[k].append(S[k])
                    cells += [f"{S['acc']:.2f}", f"{S['paired']:.2f}", f"{S['sensitivity']:.2f}", f"{S['cond_select']:.2f}"]
                else:
                    cells += ["--"] * 4
            if sb:
                if sb["paired"] >= 0.5:
                    reliable.append(f"{disp} {dm}")
                cells.append(f"{sb['other_value']:.2f}")
            else:
                cells.append("--")
            srows.append(" & ".join([disp, dm] + cells) + r"\\")
            if not (sb and elig):
                continue
            # decoding (J-lens, late layers), bare design and identity control
            D = d.get("decode/bare", {}); C = d.get("decode/copy", {})
            if D:
                row = [disp, dm]
                for seg in ("On", "Pn", "car", "cue"):
                    e = D[f"zj/{seg}"]
                    dec.setdefault(f"bare/{seg}/top1", []).append(e["top1"]); dec.setdefault(f"bare/{seg}/pair", []).append(e["pair"])
                    row.append(f"{e['top1']:.2f} / {e['pair']:.2f}")
                    if seg in ("On", "Pn") and C:
                        c = C[f"zj/{seg}"]
                        dec.setdefault(f"copy/{seg}/top1", []).append(c["top1"]); dec.setdefault(f"copy/{seg}/pair", []).append(c["pair"])
                        row.append(f"{c['top1']:.2f} / {c['pair']:.2f}")
                    elif seg in ("On", "Pn"):
                        row.append("--")
                row.append(f"{D['zj/cue'].get('on_correct', {}).get('top1', float('nan')):.2f}")
                row.append(f"{D['zj/On']['chance_top1']:.2f}")
                drows.append(" & ".join(row) + r"\\")
            for run_, DD in (("succ.", D), ("ident.", C)):
                for lens in ("zj", "zl"):
                    if not DD:
                        continue
                    cells_ = []
                    for seg in ("On", "Pn", "car", "cue"):
                        e = DD.get(f"{lens}/{seg}")
                        if e is None or (run_ == "ident." and seg == "cue"):
                            cells_.append("--")
                        else:
                            cells_.append(f"{e['top1']:.2f} / {e['top3']:.2f} / {e['rr']:.2f} / {e['pair']:.2f}")
                    dfull.append(" & ".join([disp, dm, run_, {"zj": "J", "zl": "logit"}[lens]] + cells_) + r"\\")
            L_ = d.get("logodds", {})
            if "patch_On" in L_:
                for k in lo:
                    if k in L_:
                        lo[k].append(L_[k][0])
                ci = lambda v: f"{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]"
                ci3 = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
                lrows.append(" & ".join([disp, dm, ci(L_["patch_On"]), ci3(L_["patch_Pn"]), ci3(L_["patch_carrier_cf"]),
                                         f"{L_['ko_On_dacc'][0]:+.2f}", f"{L_['ko_Pn_dacc'][0]:+.2f}",
                                         f"{L_['ko_ctrl_dacc'][0]:+.2f}"]) + r"\\")
            Rr = d.get("ratio", {})
            for k in rat:
                if k in Rr:
                    rat[k].append(Rr[k]["diff"][0])
                    ratsig[k][0] += Rr[k]["diff"][1] > 0; ratsig[k][1] += Rr[k]["diff"][2] < 0
            B = d.get("both", {})
            if "locate" in B and B["locate"]["n_items"] > 0:
                bl, br, bt = B["locate"], B.get("relay", {}), B.get("timing", {})
                cuts = sorted(int(k[3:]) for k in bt if k.startswith("ge_"))
                c3 = cuts[-1] if cuts else None
                brows.append(" & ".join([disp, dm, f"{bl['n_items']}", f"{bl['ko_On']:.2f}", f"{bl['ko_On_other']:.2f}",
                                         f"{bl['ko_Pn']:.2f}", f"{bl['sw_On']:.2f}", f"{bl['sw_Pn']:.2f}",
                                         f"{br.get('ko_acc', float('nan')):.2f}",
                                         f"{br.get('carrier_switch', float('nan')):.2f}",
                                         (f"{bt['lt_' + str(c3)]:.2f} / {bt['ge_' + str(c3)]:.2f}" if c3 else "--")]) + r"\\")
            for k, v in d.get("cluster", {}).items():
                wi, wc = v["item"][2] - v["item"][1], v["cluster"][2] - v["cluster"][1]
                if wi > 1e-9:
                    clus_w.append(wc / wi)
                lovo.setdefault(k, []).extend(v["lovo"])
            if "locate" in B and B["locate"]["n_items"] > 0:
                both_vals["koOn"].append(B["locate"]["ko_On"]); both_vals["other"].append(B["locate"]["ko_On_other"])
                both_vals["swPn"].append(B["locate"]["sw_Pn"]); both_vals["items"].append(B["locate"]["n_items"])
                both_vals["koPnDrop"].append(B["locate"]["clean"] - B["locate"]["ko_Pn"])
                if "relay" in B:
                    both_vals["carSw"].append(B["relay"]["carrier_switch"])
            for run in ("bare",):
                o = d.get("onset", {}).get(run)
                if o:
                    onset_n += 1
                    persist_shift += o["persist"] != o["first"]
    if not srows:
        return
    for k, nm in (("paired", "Paired"), ("sensitivity", "Sens"), ("cond_select", "Cond"), ("acc", "Acc"),
                  ("other_value", "Other")):
        mac(f"selBare{nm}Min", min(sel[k])); mac(f"selBare{nm}Max", max(sel[k]))
    for k, nm in (("paired", "Paired"), ("sensitivity", "Sens"), ("cond_select", "Cond")):
        mac(f"selStd{nm}Min", min(selstd[k])); mac(f"selStd{nm}Max", max(selstd[k]))
    mac("selReliable", ", ".join(reliable) if reliable else "none", "{}")
    mac("selReliableN", str(len(reliable)), "{}")
    for k, v in dec.items():
        a, seg, m = k.split("/")
        nm = f"dec{a.capitalize()}{seg.capitalize()}{'Top' if m == 'top1' else 'Pair'}"
        mac(nm + "Min", min(v)); mac(nm + "Max", max(v))
    for k, nm in (("patch_On", "loOn"), ("patch_Pn", "loPn"), ("patch_carrier_cf", "loCar"), ("patch_Dn", "loDn")):
        if lo[k]:
            mac(nm + "Min", min(lo[k]), "{:.3f}" if k != "patch_On" and k != "patch_Dn" else "{:.1f}")
            mac(nm + "Max", max(lo[k]), "{:.3f}" if k != "patch_On" and k != "patch_Dn" else "{:.1f}")
    if lo["ko_On_dacc"]:
        mac("loKoOnDaccMin", min(lo["ko_On_dacc"]), "{:+.2f}"); mac("loKoOnDaccMax", max(lo["ko_On_dacc"]), "{:+.2f}")
        mac("loKoPnDaccMin", min(lo["ko_Pn_dacc"]), "{:+.2f}"); mac("loKoPnDaccMax", max(lo["ko_Pn_dacc"]), "{:+.2f}")
        mac("loKoCtrlDaccMin", min(lo["ko_ctrl_dacc"]), "{:+.2f}"); mac("loKoCtrlDaccMax", max(lo["ko_ctrl_dacc"]), "{:+.2f}")
        mac("loOnOverPnMin", min(lo["patch_On"]) / max(max(abs(x) for x in lo["patch_Pn"]),
                                                          max(abs(x) for x in lo["patch_carrier_cf"])), "{:.0f}")
    for k, nm in (("Pn/D(0)", "PnVal"), ("Pn/D(-1)", "PnOp"), ("car/D(0)", "CarVal"), ("car/D(-1)", "CarOp"),
                  ("On/D(0)", "OnVal"), ("On/D(-1)", "OnOp")):
        if rat[k]:
            mac(f"rc{nm}Min", min(rat[k]), "{:+.2f}"); mac(f"rc{nm}Max", max(rat[k]), "{:+.2f}")
            mac(f"rc{nm}Pos", str(ratsig[k][0]), "{}"); mac(f"rc{nm}Neg", str(ratsig[k][1]), "{}")
            mac(f"rc{nm}N", str(len(rat[k])), "{}")
    if clus_w:
        mac("clusWidthMax", max(clus_w), "{:.1f}")
    for k, nm, fmt in (("ko_On_other", "Other", "{:.2f}"), ("ko_Pn_dacc", "Pn", "{:+.2f}"), ("patch_On_logodds", "On", "{:.1f}")):
        if k in lovo:
            mac(f"lovo{nm}Min", min(lovo[k]), fmt); mac(f"lovo{nm}Max", max(lovo[k]), fmt)
    if both_vals["koOn"]:
        mac("bothKoOnMax", max(both_vals["koOn"])); mac("bothOtherMin", min(both_vals["other"]))
        mac("bothSwPnMax", max(both_vals["swPn"])); mac("bothKoPnDropMax", max(both_vals["koPnDrop"]))
        mac("bothItemsMin", str(min(both_vals["items"])), "{}"); mac("bothItemsMax", str(max(both_vals["items"])), "{}")
        if both_vals["carSw"]:
            mac("bothCarSwMax", max(both_vals["carSw"]))
    mac("onsetPersistShift", str(persist_shift), "{}"); mac("onsetPersistN", str(onset_n), "{}")
    lines = [r"\begin{tabular}{ll cccc ccccc}", r"\toprule",
             r" & & \multicolumn{4}{c}{standard cue (\texttt{Answer: P is})} & \multicolumn{5}{c}{bare cue (\texttt{Answer: the month is})}\\",
             r"\cmidrule(lr){3-6}\cmidrule(lr){7-11}",
             r"model & dom. & acc & paired & sens. & select & acc & paired & sens. & select & other\\", r"\midrule"] + \
            srows + [r"\bottomrule", r"\end{tabular}"]
    open(R("paper", "tab_select.tex"), "w").write("\n".join(lines) + "\n")
    if drows:
        lines = [r"\begin{tabular}{ll cc cc cc c c}", r"\toprule",
                 r" & & \multicolumn{2}{c}{operand $O_n$} & \multicolumn{2}{c}{post-operand $P_n$} & & & \\",
                 r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
                 r"model & dom. & succ. & ident. & succ. & ident. & carriers & cue & cue (correct) & chance\\",
                 r"\midrule"] + drows + [r"\bottomrule", r"\end{tabular}"]
        open(R("paper", "tab_decode.tex"), "w").write("\n".join(lines) + "\n")
    if dfull:
        lines = [r"\begin{tabular}{llll cccc}", r"\toprule",
                 r"model & dom. & defs & lens & $O_n$ & $P_n$ & carriers & cue\\", r"\midrule"] + dfull + \
                [r"\bottomrule", r"\end{tabular}"]
        open(R("paper", "tab_decode_full.tex"), "w").write("\n".join(lines) + "\n")
    if lrows:
        lines = [r"\begin{tabular}{ll ccc ccc}", r"\toprule",
                 r" & & \multicolumn{3}{c}{patched from cf: log-odds shift towards $X^\ast$} & \multicolumn{3}{c}{cue blocked from: $\Delta$acc}\\",
                 r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
                 r"model & dom. & $O_n$ & $P_n$ & carriers & $O_n$ & $P_n$ & carriers\\", r"\midrule"] + lrows + \
                [r"\bottomrule", r"\end{tabular}"]
        open(R("paper", "tab_logodds.tex"), "w").write("\n".join(lines) + "\n")
    if brows:
        lines = [r"\begin{tabular}{ll c ccc cc cc c}", r"\toprule",
                 r"model & dom. & items & KO $O_n$ & $\to$ other & KO $P_n$ & sw.\ $O_n$ & sw.\ $P_n$ & relay KO & car.\ sw. & before / from $\lfloor 3L/4\rfloor$\\",
                 r"\midrule"] + brows + [r"\bottomrule", r"\end{tabular}"]
        open(R("paper", "tab_both.tex"), "w").write("\n".join(lines) + "\n")


def _mcol(t):
    return PAL[[m[0] for m in MODELS].index(t)]


def fig_layers_split(run, fname):
    """Need effect N by relative depth, separate panels (own y scales): final cue position, carriers.
    J-lens, item-bootstrap 95% CI bands; colour = model, line style = domain."""
    tags = [(t, disp) for t, _, disp in MODELS
            if all(os.path.exists(R("results_v2", run, t, f"summary_{dm}.json")) for dm in DOMAINS)]
    if not tags:
        return
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 1.9))
    for a, (seg, title) in enumerate((("cue_last", "final cue token"), ("carrier", "carriers (mean)"))):
        ax = axes[a]
        for t, disp in tags:
            for dm, ls in zip(DOMAINS, ("-", "--")):
                S = json.load(open(R("results_v2", run, t, f"summary_{dm}.json")))
                e = S[f"zj/{seg}/EMIT"]["0"]
                y, lo, hi = map(np.array, (e["layer"], e["layer_lo"], e["layer_hi"]))
                x = (np.arange(len(y)) + 1) / len(y)
                ax.fill_between(x, lo, hi, color=_mcol(t), alpha=0.15, lw=0)
                ax.plot(x, y, ls, color=_mcol(t), lw=1.1, label=f"{disp}, {dm}")
        ax.axhline(0, color=INK2, lw=0.4)
        ax.axvline(0.75, color=INK2, lw=0.4, ls=":")
        ax.set_title(title); ax.set_xlabel("relative depth $(\\ell+1)/L$")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("need effect $N$ ($z$)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(h), frameon=False, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname), bbox_inches="tight")
    plt.close(fig)


def fig_route():
    """Flagship: per position (needed operand, post-operand, carriers, cue), A: late-layer J-lens definition
    effect D(0) (successor design filled, identity control hollow); B: accuracy change when the cue is blocked
    from the position; C: log-odds shift towards X* when the position is patched from the cf prompt."""
    pos = ["$O_n$\n(March)", "$P_n$\n(full stop)", "carriers", "cue"]
    cells = []
    for t, _, disp in MODELS:
        for dm in DOMAINS:
            f = R("results_v2", "review", f"{t}_{dm}.json")
            g = _bare_gate(t, dm)
            if not os.path.exists(f) or g is None or g <= CHANCE[dm] + GATE:
                continue
            d = json.load(open(f))
            if "patch_On" not in d.get("logodds", {}):
                continue
            cells.append((t, disp, dm, d))
    if not cells:
        return
    fig, axes = plt.subplots(3, 1, figsize=(3.25, 4.1), sharex=True)
    off = np.linspace(-0.24, 0.24, len(cells))
    for j, (t, disp, dm, d) in enumerate(cells):
        mk = "o" if dm == "months" else "s"
        B = json.load(open(R("results_v2", "bare", t, f"defs_tokens_{dm}.json")))
        C = json.load(open(R("results_v2", "copy", t, f"defs_tokens_{dm}.json")))
        Sb = json.load(open(R("results_v2", "bare", t, f"summary_{dm}.json")))
        Sc = json.load(open(R("results_v2", "copy", t, f"summary_{dm}.json")))
        ya = [B["zj/On/D"]["0"]["late"], B["zj/Pn/D"]["0"]["late"], Sb["zj/carrier/DEF"]["0"]["late"],
              Sb["zj/cue_last/DEF"]["0"]["late"]]
        yc = [C["zj/On/D"]["0"]["late"], C["zj/Pn/D"]["0"]["late"], Sc["zj/carrier/DEF"]["0"]["late"], None]
        for i in range(4):
            x = i + off[j]
            v = ya[i]
            axes[0].errorbar(x - 0.03, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt=mk, ms=3.2, color=_mcol(t),
                             lw=0.8, label=f"{disp}, {dm}" if i == 0 else None)
            if yc[i] is not None:
                c = yc[i]
                axes[0].errorbar(x + 0.03, c[0], yerr=[[c[0] - c[1]], [c[2] - c[0]]], fmt=mk, ms=3.2,
                                 mfc="white", color=_mcol(t), lw=0.8)
        L_ = d["logodds"]
        acc = [L_["ko_On_dacc"], L_["ko_Pn_dacc"], L_["ko_ctrl_dacc"]]
        lo_ = [L_["patch_On"], L_["patch_Pn"], L_["patch_carrier_cf"]]
        for i in range(3):
            for ax, v in ((axes[1], acc[i]), (axes[2], lo_[i])):
                ax.errorbar(i + off[j], v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt=mk, ms=3.2,
                            color=_mcol(t), lw=0.8)
    axes[0].set_ylabel("lens: $D(0)$, late ($z$)")
    axes[1].set_ylabel("cue blocked from it:\n$\\Delta$ accuracy")
    axes[2].set_ylabel("patched from cf:\nlog-odds shift to $X^\\ast$")
    axes[2].set_yscale("symlog", linthresh=0.05)
    axes[2].set_yticks([-0.05, 0, 0.05, 0.5, 5])
    axes[2].set_yticklabels(["$-0.05$", "0", "0.05", "0.5", "5"])
    for ax in axes:
        ax.axhline(0, color=INK2, lw=0.4)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[1:]:
        ax.text(3, 0, "n/a\n(output\nposition)", ha="center", va="center", fontsize=5.5, color=INK2)
    axes[2].set_xticks(range(4)); axes[2].set_xticklabels(pos)
    axes[2].set_xlim(-0.5, 3.5)
    from matplotlib.lines import Line2D
    h, l = axes[0].get_legend_handles_labels()
    h += [Line2D([], [], marker="o", ls="", color=INK2, ms=3.2), Line2D([], [], marker="o", ls="", color=INK2, mfc="white", ms=3.2)]
    l += ["successor definition", "identity control"]
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(h_pad=0.4)
    fig.savefig(os.path.join(FIG, "route.pdf"), bbox_inches="tight")
    plt.close(fig)


def controls_results():
    """Addendum v3.6 (results_v2/controls): knockout controls (K1, K2), layer-resolved knockouts (T', heatmap),
    operand transplant across operations (C1, C2)."""
    crow, trow, models = [], [], set()
    n_c = k1 = k2 = tpr = 0
    ctl_dacc, ctl_oth, oo_gain, early, lt_half, ge_late, lt_late = [], [], [], [], [], [], []
    tp_n, tp_rel, tp_built = [], None, []
    peak_bins, peak_frac, off_peak, oo_peak, pk_lo, pk_hi = set(), [], [], [], [], []
    pk_lab, last_bin = {}, []
    nn_dacc, nn_oth, on_dacc, on_oth, rest_dacc, rest_oth, tp_dev = [], [], [], [], [], [], []
    heat = {}
    tp_cells = tp_san = c1 = c2 = 0
    tp_vals = {k: [] for k in ("alt", "all", "early", "late", "pn", "lo")}
    for t, _, disp in MODELS:
        for dm in DOMAINS:
            f = R("results_v2", "controls", t, f"{dm}.jsonl")
            g = _bare_gate(t, dm)
            if g is None or not os.path.exists(f) or g <= CHANCE[dm] + GATE:
                continue
            recs = jl(f)
            meta = json.load(open(R("results_v2", "controls", t, "meta.json")))
            bins, cuts, L = meta["bins"], meta["cuts"], meta["n_layers"]
            assert bins[6] == (3 * L) // 4 and bins[4] == L // 2
            n_c += 1; models.add(t)
            ch = CHANCE[dm]
            ans = {(r["i"], r["need"]): r["ans_tok"] for r in recs}
            A = lambda c, rr=recs: float(np.mean([r[c]["top1"] == r["ans_tok"] for r in rr]))
            O = lambda c, rr=recs: float(np.mean([r[c]["top1"] == r["oth_tok"] for r in rr]))
            clean, oclean = A("clean"), O("clean")
            ctl = {"Nn": A("ko_Nn"), "Vn": A("ko_Vn"), "Amatch": A("ko_Amatch"),
                   "Rand": float(np.mean([A(f"ko_Rand{j}") for j in range(3)]))}
            octl = {"Nn": O("ko_Nn"), "Vn": O("ko_Vn"), "Amatch": O("ko_Amatch"),
                    "Rand": float(np.mean([O(f"ko_Rand{j}") for j in range(3)]))}
            kon, okon = A("ko_On"), O("ko_On")
            k1 += kon <= ch + 0.10 and all(v >= clean - 0.15 for v in ctl.values())
            k2 += okon - oclean >= 0.25 and all(v - oclean < 0.10 for v in octl.values())
            ctl_dacc += [v - clean for v in ctl.values()]
            ctl_oth += [v - oclean for v in octl.values()]
            oo_gain.append(A("ko_Oo") - clean)
            nn_dacc.append(ctl["Nn"] - clean); nn_oth.append(octl["Nn"] - oclean)
            on_dacc.append(kon - clean); on_oth.append(okon - oclean)
            rest_dacc += [ctl[k] - clean for k in ("Vn", "Amatch", "Rand")]
            rest_oth += [octl[k] - oclean for k in ("Vn", "Amatch", "Rand")]
            crow.append(" & ".join([disp, dm, f"{clean:.2f}", f"{kon - clean:+.2f} ({okon - oclean:+.2f})"]
                                   + [f"{ctl[k] - clean:+.2f} ({octl[k] - oclean:+.2f})" for k in ("Nn", "Vn", "Amatch", "Rand")]
                                   + [f"{A('ko_Oo') - clean:+.2f}"]) + r"\\")
            # layer-resolved
            for S_ in ("On", "Pn", "Oo", "car"):
                for b in range(8):
                    heat.setdefault((S_, "bin", b), []).append(A(f"bin_{S_}_{b}") - clean)
                    if S_ in ("On", "Pn"):
                        heat.setdefault((S_, "ge", b), []).append(A(f"ge_{S_}_{b}") - clean)
            early += [abs(A(f"bin_On_{b}") - clean) for b in range(4)]
            bd = [A(f"bin_On_{b}") - clean for b in range(8)]
            pb = int(np.argmin(bd)); peak_bins.add(pb); pk_lo.append(bins[pb]); pk_hi.append(bins[pb + 1] - 1)
            pk_lab.setdefault(disp, set()).add(f"{bins[pb]}--{bins[pb + 1] - 1} of {L}")
            last_bin.append(bd[7])
            peak_frac.append(bd[pb] / (kon - clean))
            off_peak += [abs(x) for j, x in enumerate(bd) if j != pb]
            oo_peak.append(A(f"bin_Oo_{pb}") - clean)
            lt_half.append(A(f"lt_On_{L // 2}") - clean)
            gl, ll = A("ge_On_6"), A(f"lt_On_{(3 * L) // 4}")
            ge_late.append(gl); lt_late.append(ll - clean)
            tpr += gl <= ch + 0.10 and ll >= clean - 0.15
            # transplant
            tp = [r for r in recs if "tp_On_all" in r]
            if tp:
                tp_cells += 1
                fz = json.load(open(R("results_v2", "opswap_feas", f"{t}.json")))
                tp_dev.append(fz[f"{dm}/{meta['rel']}"]["acc"]); tp_rel = meta["rel"]
                alt = float(np.mean([r["rel_clean"]["top1"] == r["x2_tok"] for r in tp]))
                use = [r for r in tp if r["clean"]["top1"] == r["ans_tok"] and r["rel_clean"]["top1"] == r["x2_tok"]]
                SW = lambda c: float(np.mean([r[c]["top1"] == r["x2_tok"] for r in use])) if use else float("nan")
                c_mid, c_late = L // 2, (3 * L) // 4
                sw_all, sw_early, sw_late, sw_pn = SW("tp_On_all"), SW(f"tp_On_lt_{c_mid}"), SW(f"tp_On_ge_{c_late}"), SW("tp_Pn_all")
                lo_ = float(np.mean([(r["tp_On_all"]["lp_x2"] - r["tp_On_all"]["lp_ans"])
                                     - (r["clean_x2"]["lp_x2"] - r["clean_x2"]["lp_ans"]) for r in use])) if use else float("nan")
                ok = alt > ch + GATE and len(use) >= 16
                tp_san += ok
                tp_n.append(len(use)); tp_built.append(len(tp))
                c1 += ok and sw_all >= 0.25
                c2 += ok and sw_all >= 0.25 and sw_late >= 0.5 * sw_all and sw_early < 0.5 * sw_all
                for k, v in (("alt", alt), ("all", sw_all), ("early", sw_early), ("late", sw_late), ("pn", sw_pn), ("lo", lo_)):
                    tp_vals[k].append(v)
                trow.append(" & ".join([disp, dm, f"{alt:.2f}", str(len(use)), f"{sw_all:.2f}", f"{sw_early:.2f}",
                                        f"{sw_late:.2f}", f"{sw_pn:.2f}", f"{lo_:.2f}"]) + r"\\")
    if not crow:
        return
    mac("kcCells", str(n_c), "{}"); mac("kcKone", str(k1), "{}"); mac("kcKtwo", str(k2), "{}")
    mac("kcModelList", _names(models), "{}")
    mac("kcCtlDaccMin", min(ctl_dacc), "{:+.2f}"); mac("kcCtlDaccMax", max(ctl_dacc), "{:+.2f}")
    mac("kcCtlOthMax", max(ctl_oth), "{:+.2f}")
    mac("kcOoGainMin", min(oo_gain), "{:+.2f}"); mac("kcOoGainMax", max(oo_gain), "{:+.2f}")
    mac("kcNnDaccMin", min(nn_dacc), "{:+.2f}"); mac("kcNnDaccMax", max(nn_dacc), "{:+.2f}")
    mac("kcNnOthMin", min(nn_oth), "{:+.2f}"); mac("kcNnOthMax", max(nn_oth), "{:+.2f}")
    mac("kcOnDaccMin", min(on_dacc), "{:+.2f}"); mac("kcOnDaccMax", max(on_dacc), "{:+.2f}")
    mac("kcOnOthMin", min(on_oth), "{:+.2f}"); mac("kcOnOthMax", max(on_oth), "{:+.2f}")
    mac("kcRestDaccMin", min(rest_dacc), "{:+.2f}"); mac("kcRestDaccMax", max(rest_dacc), "{:+.2f}")
    mac("kcRestOthMax", max(rest_oth), "{:+.2f}")
    mac("hmPeakBins", ", ".join(f"{b + 1}" for b in sorted(peak_bins)), "{}")
    mac("hmPeakSame", "yes" if len(peak_bins) == 1 else "no", "{}")
    mac("hmPeakFracMin", min(peak_frac)); mac("hmOffPeakMax", max(off_peak))
    mac("hmOoPeakMin", min(oo_peak), "{:+.2f}"); mac("hmOoPeakMax", max(oo_peak), "{:+.2f}")
    mac("hmPeakLayers", "; ".join(f"{', '.join(sorted(v))} in {k}" for k, v in pk_lab.items()), "{}")
    mac("hmLastMin", min(last_bin), "{:+.2f}"); mac("hmLastMax", max(last_bin), "{:+.2f}")
    mac("hmCells", str(n_c), "{}"); mac("hmTprime", str(tpr), "{}")
    mac("hmEarlyMax", max(early)); mac("hmLtHalfMin", min(lt_half), "{:+.2f}"); mac("hmLtHalfMax", max(lt_half), "{:+.2f}")
    mac("hmGeLateMax", max(ge_late)); mac("hmLtLateMin", min(lt_late), "{:+.2f}"); mac("hmLtLateMax", max(lt_late), "{:+.2f}")
    lines = [r"\begin{tabular}{ll c c cccc c}", r"\toprule",
             r"model & dom. & clean & $O_n$ & $N_n$ & $V_n$ & attn & rand & $O_o$\\", r"\midrule"] + crow + \
            [r"\bottomrule", r"\end{tabular}"]
    open(R("paper", "tab_controls.tex"), "w").write("\n".join(lines) + "\n")
    # heatmap (mean over conditions)
    rows = [("On", "bin", "$O_n$"), ("On", "ge", "$O_n$ from"), ("Pn", "bin", "$P_n$"), ("Pn", "ge", "$P_n$ from"),
            ("Oo", "bin", "$O_o$"), ("car", "bin", "carriers")]
    M = np.array([[np.mean(heat[(a, k, b)]) for b in range(8)] for a, k, _ in rows])
    fig, ax = plt.subplots(figsize=(3.25, 1.9))
    lim = max(0.05, float(np.abs(M).max()))
    im = ax.imshow(M, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(8):
            ax.text(j, i, f"{M[i, j]:+.2f}".replace("+0.00", "0").replace("-0.00", "0"), ha="center", va="center",
                    fontsize=5, color="white" if abs(M[i, j]) > 0.6 * lim else INK)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[2] for r in rows])
    ax.set_xticks(range(8)); ax.set_xticklabels([f"{j}/8" for j in range(8)])
    ax.set_xlabel("layer bin (start, fraction of depth)")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label("$\\Delta$ accuracy", fontsize=6)
    cb.ax.tick_params(labelsize=5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "heatmap.pdf"), bbox_inches="tight")
    plt.close(fig)
    if trow:
        mac("tpCells", str(tp_cells), "{}"); mac("tpSanity", str(tp_san), "{}")
        mac("tpCone", str(c1), "{}"); mac("tpCtwo", str(c2), "{}")
        mac("tpRelName", {"before": "\\emph{before}, the predecessor"}.get(tp_rel, tp_rel), "{}")
        mac("tpDevMin", min(tp_dev)); mac("tpDevMax", max(tp_dev))
        mac("tpNMin", str(min(tp_n)), "{}"); mac("tpNMax", str(max(tp_n)), "{}")
        mac("tpBuiltMin", str(min(tp_built)), "{}"); mac("tpBuiltMax", str(max(tp_built)), "{}")
        for k, nm in (("alt", "Alt"), ("all", "All"), ("early", "Early"), ("late", "Late"), ("pn", "Pn")):
            v = [x for x in tp_vals[k] if x == x]
            if v:
                mac(f"tp{nm}Min", min(v)); mac(f"tp{nm}Max", max(v))
        v = [x for x in tp_vals["lo"] if x == x]
        if v:
            mac("tpLoMin", min(v)); mac("tpLoMax", max(v))
        lines = [r"\begin{tabular}{ll cc cccc c}", r"\toprule",
                 r" & & & & \multicolumn{4}{c}{transplant: switch to $X_2$} & \\", r"\cmidrule(lr){5-8}",
                 r"model & dom. & alt. & $n$ & $O_n$ all & $O_n{<}L/2$ & $O_n{\ge}3L/4$ & $P_n$ all & $\Delta$ ($O_n$)\\",
                 r"\midrule"] + trow + [r"\bottomrule", r"\end{tabular}"]
        open(R("paper", "tab_transplant.tex"), "w").write("\n".join(lines) + "\n")


def feas_results():
    """Dev-split feasibility of alternative relations (v3.6 relation choice)."""
    vals = {}
    for t, _, disp in MODELS:
        f = R("results_v2", "opswap_feas", f"{t}.json")
        if not os.path.exists(f):
            continue
        for k, v in json.load(open(f)).items():
            dm, rel = k.split("/")
            vals.setdefault(rel, []).append((v["acc"], v["n"], disp, dm))
    if not vals:
        return
    mac("feasTwoAfterMax", max(a for a, *_ in vals["two_after"]))
    mac("feasTwoBeforeMax", max(a for a, *_ in vals["two_before"]))
    mac("feasBeforeNMin", str(min(n for _, n, *_ in vals["before"])), "{}")
    mac("feasBeforeNMax", str(max(n for _, n, *_ in vals["before"])), "{}")
    ex = [f"{d} {dm}" for a, n, d, dm in vals["before"] if a <= CHANCE[dm] + GATE]
    mac("feasExcluded", ", ".join(ex) if ex else "none", "{}")
    mac("feasExcludedAcc", min(a for a, n, d, dm in vals["before"] if a <= CHANCE[dm] + GATE) if ex else 0.0)


def check_results():
    f = R("results_v2", "controls", "q3", "check.json")
    if os.path.exists(f):
        c = json.load(open(f))
        mac("ctrlBfMaxDiff", c["max_abs_diff"], "{:.2f}"); mac("ctrlBfChecks", str(c["n_checks"]), "{}")


def bench_results():
    f = R("results_v2", "bench", "bench.json")
    if not os.path.exists(f):
        return
    b = json.load(open(f))
    mac("benchModel", b["model"].split("/")[-1], "{}"); mac("benchD", str(b["d"]), "{}")
    mac("benchThreads", str(b["threads"]), "{}")
    mac("benchTimeR", b["time_restricted"], "{:.1f}"); mac("benchTimeF", b["time_full"], "{:.0f}")
    mac("benchSpeedup", b["speedup"], "{:.0f}")
    mac("benchRssR", b["rss_restricted_mb"], "{:.0f}"); mac("benchRssF", b["rss_full_mb"], "{:.0f}")
    e = b["max_rel_err"]
    mac("benchErr", f"$10^{{{int(np.ceil(np.log10(e)))}}}$", "{}")


def fig_kprofile_bare():
    """Late-layer J-lens definition effect D(k) for values X+k: successor definitions (solid) vs identity control
    (dashed), at the post-operand token P_n and at the carriers (bare cue)."""
    cells = []
    for t, _, disp in MODELS:
        for dm in DOMAINS:
            g = _bare_gate(t, dm)
            fb, fc = R("results_v2", "bare", t, f"defs_tokens_{dm}.json"), R("results_v2", "copy", t, f"defs_tokens_{dm}.json")
            if g is None or g <= CHANCE[dm] + GATE or not (os.path.exists(fb) and os.path.exists(fc)):
                continue
            cells.append((t, disp, dm))
    if not cells:
        return
    fig, axes = plt.subplots(1, 2, figsize=(3.25, 1.55))
    for t, disp, dm in cells:
        mk = "o" if dm == "months" else "s"
        for run, ls, mfc in (("bare", "-", None), ("copy", "--", "white")):
            B = json.load(open(R("results_v2", run, t, f"defs_tokens_{dm}.json")))
            S = json.load(open(R("results_v2", run, t, f"summary_{dm}.json")))
            ks = [-2, -1, 0, 1, 2]
            y1 = [B["zj/Pn/D"][str(k)]["late"][0] for k in ks]
            y2 = [S["zj/carrier/DEF"][str(k)]["late"][0] for k in ks]
            for ax, y in ((axes[0], y1), (axes[1], y2)):
                ax.plot(ks, y, ls, color=_mcol(t), lw=0.9, marker=mk, ms=2.5, mfc=mfc or _mcol(t))
    for ax, title in zip(axes, ("post-operand $P_n$", "carriers")):
        ax.axhline(0, color=INK2, lw=0.4); ax.set_title(title)
        ax.set_xticks([-2, -1, 0, 1, 2]); ax.set_xticklabels(["$-2$", "$-1$\n(op.)", "$0$\n($X$)", "$1$", "$2$"])
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("$D(k)$, late ($z$)")
    fig.tight_layout(w_pad=0.6)
    fig.savefig(os.path.join(FIG, "kprofile_bare.pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    head_checks()
    screen_table()
    avail = main_results()
    fig_layers(avail)
    fig_patch(avail)
    fig_kprofile(avail)
    lens_agreement(avail)
    question_use(avail)
    splithalf_table(avail)
    v32_results()
    probe_results(avail)
    patch_numbers(avail)
    lag_results()
    carrier_patch_lp()
    defs_tokens_table()
    review_misc(avail)
    locate_results()
    relation_results()
    need_results()
    review_results()
    controls_results()
    bench_results()
    feas_results()
    check_results()
    fig_layers_split("bare", "need_layers_bare.pdf")
    fig_layers_split("main", "need_layers_std.pdf")
    fig_route()
    fig_kprofile_bare()
    # every camelCase macro used in the text must be generated; missing ones are rendered as ?? and listed
    import re
    used = set()
    for f in glob.glob(R("paper", "sec_*.tex")):
        used |= set(re.findall(r"\\([a-z]+[A-Z][A-Za-z]*)", open(f).read()))
    missing = sorted(used - set(macros))
    for k in missing:
        macros[k] = r"\textbf{??}"
    if missing:
        print("MISSING MACROS:", missing)
    with open(R("paper", "numbers.tex"), "w") as f:
        f.write("% generated by paper/make_results.py -- do not edit\n")
        for k, v in sorted(macros.items()):
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print(json.dumps(macros, indent=1))
