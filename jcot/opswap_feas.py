"""Feasibility check for addendum v3.6 (operation swap): behavioural accuracy of the bare-cue EMIT task
when every definition (test block and exemplars) uses another relation.  Dev split only, so the test
split stays untouched.  Prints accuracy and the rate of the other variable's answer per relation."""
from __future__ import annotations

import argparse, json, os
import torch

from jcot.models import load, encode, candidate_ids
import jcot.fm2 as fm2
from jcot.fm2 import DOMAINS, make_set, build

RELS = {"after": (1, "the {noun} after"), "before": (-1, "the {noun} before"),
        "two_after": (2, "two {noun}s after"), "two_before": (-2, "two {noun}s before")}


def valid(p, need):
    """Test and exemplar answers exist, are readout values, and are not written in the prompt."""
    dom = DOMAINS[p.item.domain]
    it = p.item
    for v in ("P", "Q"):
        a = it.answer("EMIT", v)
        if a is None or not (0 <= a < len(dom.values)) or not dom.ok(a) or a in it.op.values():
            return False
    if it.answer("EMIT", "P") == it.answer("EMIT", "Q"):
        return False
    for e, en in p.exemplars:
        ed = DOMAINS[e.domain]
        a = e.answer("EMIT", en)
        if a is None or not (0 <= a < len(ed.values)) or not ed.ok(a):
            return False
    words = set(build(p, "EMIT", need).replace(".", " ").replace(",", " ").replace("\n", " ").split())
    blk = build(p, "EMIT", need).split("\n\n")[-1]
    bw = set(blk.replace(".", " ").replace(",", " ").replace("\n", " ").split())
    return all(dom.values[it.answer("EMIT", v)] not in bw for v in ("P", "Q"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--rels", default="after,before,two_after")
    ap.add_argument("--domains", default="months,letters")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    fm2.STYLE = "bare"
    hf, tok, lm = load(args.model, dtype=getattr(torch, args.dtype))
    res = {}
    for domain in args.domains.split(","):
        cand = candidate_ids(tok, domain)
        items = make_set(domain, args.n, 0, "dev")
        for rel in args.rels.split(","):
            fm2.REL = RELS[rel]
            acc, oth, n = 0, 0, 0
            for p in items:
                for need in ("P", "Q"):
                    if not valid(p, need):
                        continue
                    o = "Q" if need == "P" else "P"
                    with torch.inference_mode():
                        top = int(hf(encode(tok, build(p, "EMIT", need))).logits[0, -1].argmax())
                    acc += top == cand[p.item.answer("EMIT", need)]
                    oth += top == cand[p.item.answer("EMIT", o)]
                    n += 1
            res[f"{domain}/{rel}"] = dict(n=n, acc=acc / max(n, 1), other=oth / max(n, 1))
            print(domain, rel, res[f"{domain}/{rel}"], flush=True)
    fm2.REL = None
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
