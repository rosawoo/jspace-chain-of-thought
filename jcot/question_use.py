"""Does the advance question influence the answer?  Behavioural test (exploratory, not pre-registered).

For the same EMIT items as the main run (same generator, split and seed) the test block's question
line is either kept ("Find P." ... "Answer: P is"), swapped to the other variable ("Find Q." ...
"Answer: P is") or removed.  Exemplars are unchanged.  We record accuracy w.r.t. the variable named in
the cue, its log-probability, and how often the output is the value of the variable named in the
question instead.  This replaces an activation-patching test of the question line, which cannot
replace the layer-0 input embeddings and is therefore incomplete.
Output: <out>/<domain>.jsonl
"""
from __future__ import annotations

import argparse, json, os, time
import torch

from jcot.fm2 import DOMAINS, make_set, build, check_prompted
from jcot.models import load, encode, candidate_ids


def variants(prompt: str, need: str):
    blocks = prompt.split("\n\n")
    test = blocks[-1].split("\n")
    assert test[0] == f"Find {need}.", test[0]
    oth = "Q" if need == "P" else "P"
    out = {"match": prompt}
    out["mismatch"] = "\n\n".join(blocks[:-1] + ["\n".join([f"Find {oth}."] + test[1:])])
    out["noq"] = "\n\n".join(blocks[:-1] + ["\n".join(test[1:])])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--domains", default="months,letters")
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--d", type=int, default=4)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kshot", type=int, default=3)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    hf, tok, _ = load(args.model, getattr(torch, args.dtype))
    for domain in args.domains.split(","):
        dom = DOMAINS[domain]
        cand = candidate_ids(tok, domain)
        items = make_set(domain, args.n, args.seed, args.split, k_shot=args.kshot, d=args.d)
        t0 = time.time()
        with open(os.path.join(args.out, f"{domain}.jsonl"), "w") as f:
            for idx, p in enumerate(items):
                check_prompted(p)
                it = p.item
                for need in ("P", "Q"):
                    oth = "Q" if need == "P" else "P"
                    for cond, text in variants(build(p, "EMIT", need), need).items():
                        ids = encode(tok, text)
                        with torch.inference_mode():
                            lp = hf(ids).logits[0, -1].float().log_softmax(-1)
                        a, o = cand[it.X[need]], cand[it.X[oth]]
                        f.write(json.dumps(dict(i=idx, domain=domain, need=need, cond=cond,
                                                acc=int(lp.argmax() == a), to_other=int(lp.argmax() == o),
                                                lp_ans=float(lp[a]), lp_other=float(lp[o]))) + "\n")
                if idx % 16 == 0:
                    print(f"{domain} {idx}/{len(items)} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
