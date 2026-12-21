"""GPU reproducibility check (pre-registered in addendum v3.7).

Compares a bare-cue run made on a GPU with the committed CPU run of the same model, prompts and
flags.  Usage: python jcot/gpu_check.py <cpu_run_dir> <gpu_run_dir> <out.json>

Pre-stated criterion: the top-1 output token agrees on >= 0.98 of all (prompt, cell) records,
patch records included, and every late-layer and mid-band mean in the summaries
(z-scored lens contrasts) differs by at most 0.005.
"""
import json, os, sys


def recs(d, dom):
    out = {}
    for line in open(os.path.join(d, f"{dom}.jsonl")):
        r = json.loads(line)
        key = (r["i"], r["out"], r["need"], r.get("kind", "cell"))
        if r.get("kind") == "patch":
            for k, v in r.items():
                if isinstance(v, dict) and "top1" in v:
                    out[key + (k,)] = v["top1"]
        else:
            out[key] = r["top1"]
    return out


def means(s):
    out = {}
    for k, v in s.items():
        if isinstance(v, dict) and k.startswith("z"):
            for kk, vv in v.items():
                if isinstance(vv, dict):
                    for m in ("band", "late"):
                        if m in vv:
                            out[(k, kk, m)] = vv[m][0]
    return out


def main():
    cpu, gpu, outp = sys.argv[1:4]
    res = {}
    for dom in ("months", "letters"):
        a, b = recs(cpu, dom), recs(gpu, dom)
        keys = sorted(set(a) & set(b))
        agree = sum(a[k] == b[k] for k in keys) / len(keys)
        sa = json.load(open(os.path.join(cpu, f"summary_{dom}.json")))
        sb = json.load(open(os.path.join(gpu, f"summary_{dom}.json")))
        ma, mb = means(sa), means(sb)
        diff = max(abs(ma[k] - mb[k]) for k in ma if k in mb)
        acc = {k: (sa["behaviour"][k]["acc"], sb["behaviour"][k]["acc"]) for k in sa["behaviour"]}
        res[dom] = dict(n_records=len(keys), n_missing=len(set(a) ^ set(b)), top1_agreement=agree,
                        max_abs_diff_means=diff, n_means=len(ma), acc_cpu_gpu=acc,
                        passes=agree >= 0.98 and diff <= 0.005)
    res["passes"] = all(res[d]["passes"] for d in ("months", "letters"))
    json.dump(res, open(outp, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
