"""Addendum v3.5 (PREREG_v3.md): with the question line out of the cue's view, through which positions
does the asked variable reach the cue?  Patches from the other-need prompt (question letter swapped)
under a question-only knockout.  Same prompts as v3.3/v3.4."""
from __future__ import annotations

import argparse, json, os, time
import torch

from jcot.models import load, encode, candidate_ids
from jcot.fm2 import DOMAINS, make_set, build, check_prompted
from jcot.interventions import patch_positions
from jcot.locate_fm2 import token_sets
from jlens.hooks import ActivationRecorder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--domains", default="months,letters")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--n-use", type=int, default=32)
    ap.add_argument("--d", type=int, default=4)
    ap.add_argument("--split", default="test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kshot", type=int, default=3)
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import jcot.fm2 as fm2
    fm2.STYLE = "bare"
    os.makedirs(args.out, exist_ok=True)
    hf, tok, lm = load(args.model, dtype=getattr(torch, args.dtype))
    L = lm.n_layers
    TOL = 1e-2 if args.dtype == "float32" else 1e-1
    json.dump(vars(args) | {"n_layers": L}, open(os.path.join(args.out, "meta.json"), "w"))
    for domain in args.domains.split(","):
        cand_all = candidate_ids(tok, domain)
        items = make_set(domain, args.n, args.seed, args.split, k_shot=args.kshot, d=args.d)
        recs, t0, skipped = [], time.time(), {}
        for idx, p in enumerate(items[:args.n_use]):
            check_prompted(p)
            it = p.item
            for need in ("P", "Q"):
                oth = "Q" if need == "P" else "P"
                prompt, prompt_o = build(p, "EMIT", need), build(p, "EMIT", oth)
                ids, ids_o = encode(tok, prompt), encode(tok, prompt_o)
                if ids.shape != ids_o.shape:
                    skipped["len"] = skipped.get("len", 0) + 1
                    continue
                T = ids.shape[1]
                S, ok = token_sets(tok, prompt, T, it, need, args.d)
                diff = (ids[0] != ids_o[0]).nonzero().flatten().tolist()
                if not ok or not diff or not set(diff) <= set(S["Hq"]):
                    skipped["sets"] = skipped.get("sets", 0) + 1
                    continue
                mid = list(range(max(S["Hq"]) + 1, min(S["cue"])))
                assert set(S["D"]) <= set(mid) and set(S["car"]) <= set(mid)
                ans_tok = cand_all[it.answer("EMIT", need)]
                oth_tok = cand_all[it.answer("EMIT", oth)]
                with torch.inference_mode(), ActivationRecorder(lm.layers, at=list(range(L))) as rec:
                    hf(ids_o)
                src_o = {l: rec.activations[l].detach() for l in range(L)}
                base = torch.tril(torch.ones(T, T, dtype=torch.bool))[None, None]

                def mask(block):
                    m = base.clone()
                    for q in S["cue"]:
                        m[0, 0, q, block] = False
                    return m

                r = dict(i=idx, domain=domain, need=need, T=T, ans_tok=int(ans_tok), oth_tok=int(oth_tok),
                         sets={k: S[k] for k in ("Hq", "Dn", "Do", "cue")}, n_car=len(S["car"]))

                def rec_(nm, lg):
                    lg = lg.float().log_softmax(-1)
                    r[nm] = dict(top1=int(lg.argmax()), lp_ans=float(lg[ans_tok]), lp_oth=float(lg[oth_tok]))

                mHq = mask(S["Hq"])
                with torch.inference_mode():
                    rec_("clean", hf(ids).logits[0, -1])
                    rec_("full_mask", hf(ids, attention_mask=base).logits[0, -1])
                    rec_("ko_Hq", hf(ids, attention_mask=mHq).logits[0, -1])
                    rec_("ko_Hq_other", hf(ids_o, attention_mask=mHq).logits[0, -1])
                    rec_("ko_Hq_C", hf(ids, attention_mask=mask(S["Hq"] + S["car"])).logits[0, -1])
                    for nm, pos in (("C", S["car"]), ("D", S["D"]), ("Dn", S["Dn"]), ("Do", S["Do"]), ("mid", mid)):
                        with patch_positions(lm.layers, src_o, pos):
                            rec_(f"koHq_patch_{nm}", hf(ids, attention_mask=mHq).logits[0, -1])
                    with patch_positions(lm.layers, src_o, S["car"]):
                        rec_("patch_C", hf(ids).logits[0, -1])
                # mechanism checks
                assert abs(r["full_mask"]["lp_ans"] - r["clean"]["lp_ans"]) < TOL
                assert abs(r["koHq_patch_mid"]["lp_ans"] - r["ko_Hq_other"]["lp_ans"]) < TOL, \
                    (r["koHq_patch_mid"], r["ko_Hq_other"])
                assert r["ko_Hq"]["lp_ans"] != r["clean"]["lp_ans"], "knockout had no effect"
                recs.append(r)
            if idx % 4 == 0:
                print(f"{domain} {idx}/{args.n_use} {time.time()-t0:.0f}s skipped={skipped}", flush=True)
        with open(os.path.join(args.out, f"{domain}.jsonl"), "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        summ = dict(domain=domain, n=len(recs), skipped=skipped)
        base_ok = [r for r in recs if r["ko_Hq"]["top1"] == r["ans_tok"]]
        for k in recs[0]:
            if isinstance(recs[0][k], dict) and "top1" in recs[0][k]:
                summ[k] = (round(sum(r[k]["top1"] == r["ans_tok"] for r in recs) / len(recs), 3),
                           round(sum(r[k]["top1"] == r["oth_tok"] for r in recs) / len(recs), 3))
                if k.startswith("koHq_patch") and base_ok:
                    summ[k] += (round(sum(r[k]["top1"] == r["oth_tok"] for r in base_ok) / len(base_ok), 3),)
        print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
