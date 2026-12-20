"""Wall-clock time, peak memory and agreement of the candidate-restricted J-lens rows against the full
per-prompt Jacobian of the reference estimator (one prompt, all source layers, final target layer).

Run once per mode in a fresh process (peak RSS is per process), then once with --mode compare:
  python jcot/bench_restricted.py --model Qwen/Qwen2.5-0.5B --mode restricted --out DIR
  python jcot/bench_restricted.py --model Qwen/Qwen2.5-0.5B --mode full --out DIR
  python jcot/bench_restricted.py --model Qwen/Qwen2.5-0.5B --mode compare --out DIR
"""
from __future__ import annotations

import argparse, json, os, resource, time
import torch
import transformers
import jlens
from jlens.fitting import jacobian_for_prompt

from jcot.restricted import head_cotangents, restricted_rows_for_prompt
from jcot.models import candidate_ids

TEXT = ("The history of the region is long and complicated. In the early period, settlers arrived from the coast and "
        "built small villages along the river, trading fish and grain with neighbors. Over centuries these villages "
        "grew into towns, and the towns into a loose federation governed by a council of elders who met each spring "
        "to settle disputes. ") * 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", required=True, choices=["restricted", "full", "compare"])
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.mode == "compare":
        r = torch.load(os.path.join(a.out, "restricted.pt"))
        f = torch.load(os.path.join(a.out, "full.pt"))
        C = r["C"]
        err = []
        for l, rows in r["rows"].items():
            ref = C @ f["J"][l]                                    # [K, d] = c^T J_l
            err.append(float((rows - ref).norm() / ref.norm()))
        res = dict(model=a.model, d=f["d"], K=int(C.shape[0]), L=len(err),
                   time_restricted=r["time"], time_full=f["time"], rss_restricted_mb=r["rss"], rss_full_mb=f["rss"],
                   speedup=f["time"] / r["time"], max_rel_err=max(err), threads=r["threads"])
        print(json.dumps(res, indent=1))
        json.dump(res, open(os.path.join(a.out, "bench.json"), "w"), indent=1)
        return
    torch.set_num_threads(a.threads)
    tok = transformers.AutoTokenizer.from_pretrained(a.model)
    hf = transformers.AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).eval()
    lm = jlens.from_hf(hf, tok)
    L = lm.n_layers
    src = list(range(L - 1))          # sources must precede the target (final block)
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    if a.mode == "restricted":
        ids = list(candidate_ids(tok, "months")) + list(candidate_ids(tok, "letters"))
        C, _, _ = head_cotangents(lm, ids)
        t0 = time.time()
        rows, _ = restricted_rows_for_prompt(lm, TEXT, C, src, batch=8)
        dt = time.time() - t0
        out = dict(rows=rows, C=C, time=dt)
    else:
        t0 = time.time()
        J, _, _ = jacobian_for_prompt(lm, TEXT, src, dim_batch=8)
        dt = time.time() - t0
        out = dict(J={l: J[l].float() for l in src}, time=dt, d=lm.d_model)
    out["rss"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 - rss0
    out["threads"] = a.threads
    torch.save(out, os.path.join(a.out, f"{a.mode}.pt"))
    print(a.mode, f"{dt:.1f}s", f"peak RSS increase {out['rss']:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
