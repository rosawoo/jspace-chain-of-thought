"""Is *which variable was asked for* linearly decodable from the carrier residual stream?

Exploratory (not pre-registered).  Uses the mean carrier residual per layer stored by run_fm2
(`res_car`, block outputs averaged over all carrier tokens).  For each item the EMIT/P and EMIT/Q
cells are token-identical at the carriers and before them except for the letter in the question, so
need is the only difference.  Probe: standardised logistic regression, 8-fold cross-validation grouped by
item (both cells of an item are always in the same fold).  Null: the same pipeline with the labels of a
random half of the items swapped (keeps the within-item pairing), 20 permutations.
Output: <run>/probe_need_<domain>.json
"""
from __future__ import annotations

import argparse, json, os, warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from jcot.analyze_fm2 import load, item_table

warnings.filterwarnings("ignore", category=FutureWarning)


def cv_acc(X, y, g, C=0.01, folds=8):
    pred = np.zeros_like(y)
    for tr, te in GroupKFold(folds).split(X, y, g):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
        clf.fit(X[tr], y[tr])
        pred[te] = clf.predict(X[te])
    return float((pred == y).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--domains", default="months,letters")
    ap.add_argument("--perms", type=int, default=20)
    args = ap.parse_args()
    for dm in args.domains.split(","):
        if not os.path.exists(os.path.join(args.run, f"{dm}_z.pt")):
            continue
        meta, cells, patches, store = load(args.run, dm)
        by = item_table(cells, store)
        items = sorted(i for i, c in by.items() if ("EMIT", "P") in c and ("EMIT", "Q") in c)
        Xs, y, g = [], [], []
        for i in items:
            for lab, need in ((0, "P"), (1, "Q")):
                Xs.append(by[i][("EMIT", need)][1]["res_car"].float().numpy())   # [L, d]
                y.append(lab)
                g.append(i)
        X = np.stack(Xs)                                                          # [n, L, d]
        y, g = np.array(y), np.array(g)
        L = X.shape[1]
        rng = np.random.default_rng(0)
        acc, null = [], []
        for l in range(L):
            acc.append(cv_acc(X[:, l], y, g))
            nl = []
            for _ in range(args.perms):
                swap = rng.random(len(items)) < 0.5
                yp = y.copy()
                for k, i in enumerate(items):
                    if swap[k]:
                        yp[g == i] = 1 - yp[g == i]
                nl.append(cv_acc(X[:, l], yp, g))
            null.append([float(np.mean(nl)), float(np.percentile(nl, 95))])
            print(f"{dm} layer {l:2d} acc={acc[-1]:.3f} null={null[-1][0]:.3f} (95%: {null[-1][1]:.3f})", flush=True)
        json.dump(dict(model=meta.get("model"), domain=dm, n_items=len(items), acc=acc, null=null),
                  open(os.path.join(args.run, f"probe_need_{dm}.json"), "w"))


if __name__ == "__main__":
    main()
