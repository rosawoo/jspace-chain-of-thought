"""Addendum v3.4 (PREREG_v3.md): does the cue apply the step itself, or read a successor prepared at
the operand position?  Relation swap ('after' -> 'before' in the needed definition), layer-restricted
knockouts of cue -> operand attention, and a question-only knockout.  Same prompts as v3.3."""
from __future__ import annotations

import argparse, json, os, time
import torch

from jcot.models import load, encode, candidate_ids
from jcot.fm2 import DOMAINS, make_set, build, check_prompted, readout_values
from jcot.interventions import patch_positions
from jcot.locate_fm2 import token_sets
from jlens.hooks import ActivationRecorder


class LayerMask:
    """Inside the context, decoder layers NOT in `active` get `base[l]` as their attention mask
    (the processed mask captured from a run with the unmodified causal mask)."""

    def __init__(self, layers, base: dict, active: set):
        self.layers, self.base, self.active, self.h = layers, base, active, []

    def __enter__(self):
        for l, layer in enumerate(self.layers):
            if l in self.active:
                continue
            def pre(mod, args, kwargs, l=l):
                kwargs["attention_mask"] = self.base[l]
                return args, kwargs
            self.h.append(layer.register_forward_pre_hook(pre, with_kwargs=True))
        return self

    def __exit__(self, *a):
        for h in self.h:
            h.remove()


def capture_masks(hf, layers, ids, m):
    got, hs = {}, []
    for l, layer in enumerate(layers):
        def pre(mod, args, kwargs, l=l):
            got[l] = kwargs.get("attention_mask")
        hs.append(layer.register_forward_pre_hook(pre, with_kwargs=True))
    try:
        with torch.inference_mode():
            hf(ids, attention_mask=m)
    finally:
        for h in hs:
            h.remove()
    assert all(got[l] is not None for l in range(len(layers))), "layers received no attention mask"
    return got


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
    cuts = sorted({L // 4, L // 2, (3 * L) // 4})
    json.dump(vars(args) | {"n_layers": L, "cuts": cuts}, open(os.path.join(args.out, "meta.json"), "w"))
    for domain in args.domains.split(","):
        dom = DOMAINS[domain]
        cand_all = candidate_ids(tok, domain)
        rv = set(readout_values(dom))
        items = make_set(domain, args.n, args.seed, args.split, k_shot=args.kshot, d=args.d)
        recs, t0, skipped = [], time.time(), {}
        for idx, p in enumerate(items[:args.n_use]):
            check_prompted(p)
            it = p.item
            for need in ("P", "Q"):
                oth = "Q" if need == "P" else "P"
                op = it.op[need]
                pred = dom.succ(op, -1)
                if pred is None or pred not in rv or pred in set(it.op.values()) | set(it.X.values()):
                    skipped["pred"] = skipped.get("pred", 0) + 1
                    continue
                prompt = build(p, "EMIT", need)
                s_after = f"{need} is the {dom.noun} after {dom.values[op]}."
                s_before = f"{need} is the {dom.noun} before {dom.values[op]}."
                blk = prompt.rfind("\n\n") + 2
                assert prompt[blk:].count(s_after) == 1
                a = blk + prompt[blk:].index(s_after)
                prompt_b = prompt[:a] + s_before + prompt[a + len(s_after):]
                ids, ids_b = encode(tok, prompt), encode(tok, prompt_b)
                if ids.shape != ids_b.shape:
                    skipped["len"] = skipped.get("len", 0) + 1
                    continue
                T = ids.shape[1]
                S, ok = token_sets(tok, prompt, T, it, need, args.d)
                Rset = (ids[0] != ids_b[0]).nonzero().flatten().tolist()
                if not ok or not Rset or set(Rset) & set(S["On"] + S["Pn"]) or not set(Rset) <= set(S["Dn"]):
                    skipped["sets"] = skipped.get("sets", 0) + 1
                    continue
                ans_tok = cand_all[it.answer("EMIT", need)]
                pred_tok = cand_all[pred]
                oth_tok = cand_all[it.answer("EMIT", oth)]
                with torch.inference_mode(), ActivationRecorder(lm.layers, at=list(range(L))) as rec:
                    lg_b = hf(ids_b).logits[0, -1]
                src_b = {l: rec.activations[l].detach() for l in range(L)}
                base = torch.tril(torch.ones(T, T, dtype=torch.bool))[None, None]

                def mask(block):
                    m = base.clone()
                    for q in S["cue"]:
                        m[0, 0, q, block] = False
                    return m

                allq = S["Hq"] + S["D"]
                base_proc = capture_masks(hf, lm.layers, ids, base)
                r = dict(i=idx, domain=domain, need=need, T=T, ans_tok=int(ans_tok), pred_tok=int(pred_tok),
                         oth_tok=int(oth_tok), R=Rset, sets={k: S[k] for k in ("Hq", "On", "Pn", "Dn", "cue")})

                def rec_(nm, lg):
                    lg = lg.float().log_softmax(-1)
                    r[nm] = dict(top1=int(lg.argmax()), lp_ans=float(lg[ans_tok]), lp_pred=float(lg[pred_tok]),
                                 lp_oth=float(lg[oth_tok]))

                with torch.inference_mode():
                    rec_("clean", hf(ids).logits[0, -1])
                    rec_("full_mask", hf(ids, attention_mask=base).logits[0, -1])
                    rec_("rel_clean", lg_b)
                    rec_("ko_Hq", hf(ids, attention_mask=mask(S["Hq"])).logits[0, -1])
                    rec_("ko_On", hf(ids, attention_mask=mask(S["On"])).logits[0, -1])
                    rec_("keep_On", hf(ids, attention_mask=mask([q for q in allq if q not in S["On"]])).logits[0, -1])
                    rec_("keep_On_rel", hf(ids_b, attention_mask=mask([q for q in allq if q not in S["On"]])).logits[0, -1])
                    for nm, pos in (("patch_On_rel", S["On"]), ("patch_R_rel", Rset)):
                        with patch_positions(lm.layers, src_b, pos):
                            rec_(nm, hf(ids).logits[0, -1])
                    mOn = mask(S["On"])
                    for c in [0] + cuts + [L]:
                        with LayerMask(lm.layers, base_proc, set(range(c, L))):
                            rec_(f"ko_On_ge_{c}", hf(ids, attention_mask=mOn).logits[0, -1])
                        with LayerMask(lm.layers, base_proc, set(range(0, c))):
                            rec_(f"ko_On_lt_{c}", hf(ids, attention_mask=mOn).logits[0, -1])
                # mechanism checks (bf16 runs get a looser numerical tolerance)
                TOL = 1e-2 if args.dtype == "float32" else 1e-1
                assert abs(r["full_mask"]["lp_ans"] - r["clean"]["lp_ans"]) < TOL
                for a_, b_ in ((f"ko_On_ge_0", "ko_On"), (f"ko_On_lt_{L}", "ko_On"),
                               (f"ko_On_ge_{L}", "full_mask"), ("ko_On_lt_0", "full_mask")):
                    assert abs(r[a_]["lp_ans"] - r[b_]["lp_ans"]) < TOL, (a_, b_, r[a_], r[b_])
                assert r["ko_On"]["lp_ans"] != r["clean"]["lp_ans"], "knockout had no effect"
                recs.append(r)
            if idx % 4 == 0:
                print(f"{domain} {idx}/{args.n_use} {time.time()-t0:.0f}s skipped={skipped}", flush=True)
        with open(os.path.join(args.out, f"{domain}.jsonl"), "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        summ = dict(domain=domain, n=len(recs), skipped=skipped)
        for k in recs[0]:
            if isinstance(recs[0][k], dict) and "top1" in recs[0][k]:
                summ[k] = (round(sum(r[k]["top1"] == r["ans_tok"] for r in recs) / len(recs), 3),
                           round(sum(r[k]["top1"] == r["pred_tok"] for r in recs) / len(recs), 3))
        print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
