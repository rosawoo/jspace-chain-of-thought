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
    ci = lambda v, f="{:+.3f}": (f + " [" + f + ", " + f + "]").format(*v)
    tab = [r"\begin{tabular}{ll c cc c c c ccc}", r"\toprule",
           r" & & & \multicolumn{2}{c}{carriers, mid band (pre-reg.)} & carriers, late & cue `is' & & \multicolumn{3}{c}{patching: flip to donor}\\",
           r"\cmidrule(lr){4-5}\cmidrule(lr){10-12}",
           r"model & dom. & acc & $N$ & $D$ & $N$ & $N$ peak & onset & car.$\leftarrow$cf & def.$\leftarrow$cf & cue$\leftarrow$oth.\\",
           r"\midrule"]
    worst_hi, ratios, cuemax_all, late_hi, late_ratio, ons, ons_half = 0.0, [], [], 0.0, [], [], []
    op_band, op_late = [], []
    late_pos, late_k0, late_km1, late_all_hi = [], [], [], 0.0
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
            late_k0.append(lJ[0]); late_km1.append(nm1[0])
            la = ent(S, "zj/carrier_all/EMIT")["late"]
            late_all_hi = max(late_all_hi, max(abs(x) for x in la[1:]))
            op = ent(S, "zj/carrier/DEF", -1)                  # operand, present in the text: calibration
            op_band.append(op["band"][0])
            op_late.append(op["late"][0])
            late_ratio.append(max(abs(x) for x in lJ[1:]) / ent(S, "zj/cue_last/EMIT")["late"][0])
            o = onset(S, "zj/cue_last/EMIT")
            ons.append(o)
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
    holm_p = []
    n_cells = 0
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
                rows.append(" & ".join([disp, dm, f"{acc:.2f}"] + ["\\multicolumn{7}{c}{below gate}"]) + r"\\")
                continue
            n_cells += 1
            pt = B["patch"]
            for k in ("head_other", "carrier_cf", "defs_cf"):
                bare_patch.setdefault(k, []).append(pt[f"EMIT/{k}"])
            nk0 = ent(B, "zj/carrier/EMIT", 0)["late"]
            nkm = ent(B, "zj/carrier/EMIT", -1)["late"]
            cue = ent(B, "zj/cue_last/EMIT", 0)["late"][0]
            b1_ratio.append(max(abs(nk0[1]), abs(nk0[2])) / cue)
            b1_k0_hi.append(max(abs(nk0[1]), abs(nk0[2])))
            # one-sided bootstrap p for N(k=0) > 0, for Holm across cells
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
                                    f"{a_base:.2f} / {a_ko:.2f} / {a_koc:.2f}", f"{f_cf:.2f} ({f_cf0:.2f})", f"{f_oth:.2f} ({f_oth0:.2f})"]) + r"\\")
    if not rows:
        open(R("paper", "tab_bare.tex"), "w").write("\\textbf{??} (v3.2 results missing)\n")
        return
    lines = [r"\begin{tabular}{ll c cc c c c cc}", r"\toprule",
             r" & & & \multicolumn{2}{c}{carriers, late: $N$} & cue & carriers, late & relay: acc & \multicolumn{2}{c}{relay: switch to donor (KO alone)}\\",
             r"\cmidrule(lr){4-5}\cmidrule(lr){9-10}",
             r"model & dom. & acc & value $k{=}0$ & operand $k{=}{-1}$ & $N$ & $R_{\text{bare}}-R_{\text{copy}}$ & clean / KO / KO-ctrl & car.$\leftarrow$cf & car.$\leftarrow$oth.\\",
             r"\midrule"] + rows + [r"\bottomrule", r"\end{tabular}"]
    open(R("paper", "tab_bare.tex"), "w").write("\n".join(lines) + "\n")
    if n_cells:
        # Holm across cells for 'N(k=0) != 0'
        order = np.argsort(holm_p)
        m = len(holm_p)
        adj = [min(1.0, max((m - j) * holm_p[order[j]] for j in range(i + 1))) for i in range(m)]
        mac("bareNCells", str(n_cells), "{}")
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
    for t, _, disp in avail:
        for dm in DOMAINS:
            p = R("results_v2", "question_use", t, f"{dm}.jsonl")
            if not os.path.exists(p):
                open(R("paper", "tab_question.tex"), "w").write("\\textbf{??} (question-use results missing)\n")
                return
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


def fig_patch(avail):
    """Rate at which the top-1 output switches to the donor prompt's answer, per patch, with item-bootstrap CI."""
    if not avail:
        return
    kinds = [("EMIT/carrier_cf", "carriers $\\leftarrow$ cf. definition", INK2),
             ("EMIT/other", "carriers $\\leftarrow$ other question", "#aaaaaa"),
             ("EMIT/defs_cf", "definition line $\\leftarrow$ cf. (control)", BLUE),
             ("EMIT/cueletter_other", "cue letter $\\leftarrow$ other (control)", ORANGE)]
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 1.9), sharey=True)
    w = 0.8 / len(kinds)
    for i, dm in enumerate(DOMAINS):
        ax = axes[i]
        for k, (key, lab, col) in enumerate(kinds):
            xs, ys, err = [], [], [[], []]
            for j, (t, _, disp) in enumerate(avail):
                P = summ(t, dm)["patch"].get(key)
                if not P:
                    continue
                m, lo, hi = P["flip_ci"]
                xs.append(j + (k - 1.5) * w)
                ys.append(m)
                err[0].append(m - lo)
                err[1].append(hi - m)
            ax.bar(xs, ys, width=w * 0.85, color=col, label=lab, edgecolor="white", linewidth=0.5,
                   yerr=err, error_kw=dict(lw=0.6, capsize=0, ecolor=INK))
        ax.set_xticks(range(len(avail)))
        ax.set_xticklabels([d for _, _, d in avail], rotation=30, ha="right")
        ax.set_ylim(0, 1)
        ax.set_title(dm)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("output switches to donor answer")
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
