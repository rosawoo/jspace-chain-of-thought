"""Fit candidate-restricted J-lens rows (+ Gaussian sketch rows for the shared scale).

Settings follow the official recipe: FineWeb sample-10BT prompts, T=128, skip_first=16,
target = final block, fp32, mean over prompts.  Per-prompt rows are saved so split-half
reliability and bootstrap-over-prompts are free.

Output (torch.save): {
  "model", "token_ids": {vtype: [ids]}, "cand_ids": [K], "offsets": [K], "norm_kind",
  "layers": [l...], "rows": [P, L, K, d] fp16 per-prompt rows (candidates),
  "sketch": [P, L, M, d] fp16 per-prompt rows for M Gaussian cotangents (P-centred for LN),
  "sketch_cot": [M, d] the Gaussian cotangents, "n_valid": [P], "prompts_sha": [...] }
"""
from __future__ import annotations

import argparse, hashlib, os, time
import torch

from jcot.models import load, candidate_ids
from jcot.restricted import head_cotangents, restricted_rows_for_prompt


def fineweb_prompts(n: int, seed: int = 0, min_chars: int = 1500) -> list[str]:
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceFW/fineweb", name="sample-10BT", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=10_000)
    out = []
    for row in ds:
        t = row["text"].strip()
        if len(t) >= min_chars:
            out.append(t[:4000])
        if len(out) >= n:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-prompts", type=int, default=32)
    ap.add_argument("--prompt-seed", type=int, default=1234)
    ap.add_argument("--n-sketch", type=int, default=32)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=128)
    ap.add_argument("--vtypes", default="digits,months")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    args = ap.parse_args()
    hf, tok, lm = load(args.model, dtype=getattr(torch, args.dtype))
    L = lm.n_layers
    layers = list(range(L - 1))           # sources 0..L-2 (block outputs); target = block L-1
    vts = args.vtypes.split(",")
    tid = {v: candidate_ids(tok, v) for v in vts}
    cand = [t for v in vts for t in tid[v]]
    C, offsets, kind = head_cotangents(lm, cand)
    g = torch.Generator().manual_seed(0)
    S = torch.randn(args.n_sketch, lm.d_model, generator=g, device="cpu").to(C.device)
    if kind == "layernorm":
        S = S - S.mean(dim=1, keepdim=True)
    cot = torch.cat([C, S], 0)
    prompts = fineweb_prompts(args.n_prompts, seed=args.prompt_seed)
    K = C.shape[0]
    P = len(prompts)
    rows = torch.zeros(P, len(layers), K, lm.d_model, dtype=torch.float16)
    sk = torch.zeros(P, len(layers), args.n_sketch, lm.d_model, dtype=torch.float16)
    nvalid = []
    ckpt = args.out + ".partial"
    start = 0
    if os.path.exists(ckpt):
        st = torch.load(ckpt, weights_only=False)
        rows, sk, nvalid, start = st["rows"], st["sk"], st["nvalid"], st["next"]
        print(f"resuming at prompt {start}")
    t0 = time.time()
    for i in range(start, P):
        out, nv = restricted_rows_for_prompt(lm, prompts[i], cot, layers, batch=args.batch,
                                             max_seq_len=args.max_seq_len)
        for j, l in enumerate(layers):
            rows[i, j] = out[l][:K].half()
            sk[i, j] = out[l][K:].half()
        nvalid.append(nv)
        print(f"prompt {i+1}/{P} valid={nv} {time.time()-t0:.0f}s", flush=True)
        torch.save(dict(rows=rows, sk=sk, nvalid=nvalid, next=i + 1), ckpt)
    torch.save(dict(model=args.model, token_ids=tid, cand_ids=cand, offsets=offsets,
                    norm_kind=kind, layers=layers, rows=rows, sketch=sk, sketch_cot=S,
                    n_valid=nvalid, max_seq_len=args.max_seq_len, skip_first=16,
                    target_layer=L - 1,
                    prompts_sha=[hashlib.sha256(p.encode()).hexdigest()[:16] for p in prompts]),
               args.out)
    os.remove(ckpt)
    print("saved", args.out)


if __name__ == "__main__":
    main()
