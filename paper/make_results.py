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
def main_results():
    avail = [(t, n, d) for t, n, d in MODELS if all(summ(t, dm) for dm in DOMAINS)]
    mac("nModels", str(len(avail)), "{}")
    tab = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
           r"model & dom. & acc & $N_{\text{car}}^{J}$ & $N_{\text{car}}^{\text{logit}}$ & $D_{\text{car}}^{J}$ & $N_{\text{cue}}^{J}$ max & bound & $\Delta\log p$ car$\leftarrow$cf\\",
           r"\midrule"]
    worst_hi, ratios, cuemax_all = 0.0, [], []
    for t, name, disp in avail:
        for dm in DOMAINS:
            S = summ(t, dm)
            b = S["behaviour"]
            acc = 0.5 * (b["EMIT/P"]["acc"] + b["EMIT/Q"]["acc"])
            nJ = ent(S, "zj/carrier/EMIT")["band"]
            nL = ent(S, "zl/carrier/EMIT")["band"]
            dJ = ent(S, "zj/carrier/DEF")["band"]
            cue = np.array(ent(S, "zj/cue_last/EMIT")["layer"])
            cmax = float(cue.max())
            cuemax_all.append(cmax)
            hi = max(abs(nJ[1]), abs(nJ[2]), abs(dJ[1]), abs(dJ[2]), abs(nL[1]), abs(nL[2]))
            worst_hi = max(worst_hi, hi)
            ratios.append(hi / cmax)
            pc = S["patch"].get("EMIT/carrier_cf", {}).get("dlp", [float("nan")] * 3)
            ci = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f},{v[2]:+.3f}]"
            tab.append(" & ".join([disp if dm == "months" else "", dm, f"{acc:.2f}",
                                   ci(nJ), ci(nL), ci(dJ), f"{cmax:.2f}", f"{100 * hi / cmax:.1f}\\%",
                                   ci(pc)]) + r"\\")
    tab += [r"\bottomrule", r"\end{tabular}"]
    open(R("paper", "tab_main.tex"), "w").write("\n".join(tab) + "\n")
    if avail:
        mac("carrierCIbound", worst_hi, "{:.3f}")
        mac("ratioBoundPct", 100 * max(ratios), "{:.1f}")
        mac("cueMaxMin", min(cuemax_all))
    return avail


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
    car, defs, cuel = [], [], []
    for t, _, _ in avail:
        for dm in DOMAINS:
            P = summ(t, dm)["patch"]
            car.append(P["EMIT/carrier_cf"])
            defs.append(P["EMIT/defs_cf"])
            cuel.append(P["EMIT/cueletter_other"])
    if not car:
        return
    mac("carCfMaxAbsDacc", max(max(abs(p["dacc"][1]), abs(p["dacc"][2])) for p in car))
    mac("carCfMaxFlip", max(p["flip_to_other"] for p in car))
    mac("defsCfMinFlip", min(p["flip_to_other"] for p in defs))
    mac("cueLetterMinFlip", min(p["flip_to_other"] for p in cuel))
    mac("carCfDlpLo", min(p["dlp"][1] for p in car), "{:+.3f}")
    mac("carCfDlpHi", max(p["dlp"][2] for p in car), "{:+.3f}")


def lag_results():
    files = sorted(glob.glob(R("results_v2", "lag", "*.json")))
    if not files:
        return
    disp = {"s360": "SmolLM2-360M", "q05": "Qwen2.5-0.5B", "q15": "Qwen2.5-1.5B"}
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 1.9))
    cols = [BLUE, ORANGE, AQUA]
    self_mid = []
    for c, f in zip(cols, files):
        tag = os.path.basename(f)[:-5]
        r = json.load(open(f))
        fw = r["fineweb"]["months"]
        sh = np.array(fw["signed_share"])            # [L-1, B]
        x = (np.arange(len(sh)) + 1) / (len(sh) + 1)
        axes[0].plot(x, sh[:, 0], "-", color=c, lw=1.2, label=f"{disp.get(tag, tag)}: lag 0")
        axes[0].plot(x, sh[:, 1:].sum(1), "--", color=c, lw=0.9, label=f"{disp.get(tag, tag)}: lag $\\geq$1")
        axes[1].plot(x, fw["top1_0"], "-", color=c, lw=1.2, label=disp.get(tag, tag))
        L1 = len(sh)
        self_mid.append(float(sh[L1 // 4: 3 * L1 // 4, 0].mean()))
    axes[0].set_ylabel("share of readout energy")
    axes[1].set_ylabel("top-1 agreement (lag 0 vs full)")
    for ax in axes:
        ax.set_xlabel("relative depth")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, ncol=1, fontsize=5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "lag.pdf"), bbox_inches="tight")
    plt.close(fig)
    mac("lagSelfMidMin", 100 * min(self_mid), "{:.0f}")
    mac("lagSelfMidMax", 100 * max(self_mid), "{:.0f}")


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
    patch_numbers(avail)
    lag_results()
    with open(R("paper", "numbers.tex"), "w") as f:
        f.write("% generated by paper/make_results.py -- do not edit\n")
        for k, v in sorted(macros.items()):
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print(json.dumps(macros, indent=1))
