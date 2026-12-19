"""Fit lag-resolved restricted J-lens rows (jcot.restricted.lag_rows_for_prompt).

Prompts are FineWeb sample-10BT prompts with indices [offset, offset + n) of the same shuffled
stream used by jcot.fit_restricted (default offset 24 = disjoint from the main 24-prompt fit), so
the lag rows are an independent unbiased estimate of the same J_l.  Targets are a stratified
random subset of the valid positions (one uniform draw per stratum), which keeps the estimator
unbiased (each target is marginally uniform over S when strata are equal-sized; the remainder
positions are handled by drawing strata over a random permutation).

Output: {"rows": [P, L-1, B, K, d] fp16, "lag_edges", "cand_ids", "token_ids", ...}
"""
from __future__ import annotations

import argparse, hashlib, time
import torch

from jcot.models import load, candidate_ids
from jcot.restricted import head_cotangents, lag_rows_for_prompt
from jcot.fit_restricted import fineweb_prompts
from jlens.fitting import valid_position_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-prompts", type=int, default=4)
    ap.add_argument("--offset", type=int, default=24)
    ap.add_argument("--prompt-seed", type=int, default=1234)
    ap.add_argument("--n-targets", type=int, default=16)
    ap.add_argument("--lag-edges", default="0,1,4,16,64")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--vtypes", default="digits,months")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    args = ap.parse_args()
    hf, tok, lm = load(args.model, dtype=getattr(torch, args.dtype))
    L = lm.n_layers
    layers = list(range(L - 1))
    vts = args.vtypes.split(",")
    tid = {v: candidate_ids(tok, v) for v in vts}
    cand = [t for v in vts for t in tid[v]]
    C, offsets, kind = head_cotangents(lm, cand)
    edges = [int(x) for x in args.lag_edges.split(",")]
    prompts = fineweb_prompts(args.offset + args.n_prompts, seed=args.prompt_seed)[args.offset:]
    P, B, K = len(prompts), len(edges), C.shape[0]
    rows = torch.zeros(P, len(layers), B, K, lm.d_model, dtype=torch.float16)
    g = torch.Generator().manual_seed(7)
    t0 = time.time()
    used = []
    for i, pr in enumerate(prompts):
        nS = int(valid_position_mask(int(lm.encode(pr, max_length=128).shape[1]), skip_first=16).sum())
        perm = torch.randperm(nS, generator=g)
        strata = perm.chunk(args.n_targets)
        targets = [int(s[torch.randint(len(s), (1,), generator=g)]) for s in strata]
        out, nS2 = lag_rows_for_prompt(lm, pr, C, layers, targets, edges, batch=args.batch)
        assert nS2 == nS
        for j, l in enumerate(layers):
            rows[i, j] = out[l].half()
        used.append(targets)
        print(f"prompt {i+1}/{P} nS={nS2} {time.time()-t0:.0f}s", flush=True)
    torch.save(dict(model=args.model, token_ids=tid, cand_ids=cand, offsets=offsets,
                    norm_kind=kind, layers=layers, lag_edges=edges, rows=rows, targets=used,
                    prompts_sha=[hashlib.sha256(p.encode()).hexdigest()[:16] for p in prompts]),
               args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
