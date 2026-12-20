"""Addendum v3.3 (PREREG_v3.md): where does the answer cue read the needed definition from?

bare-style EMIT prompts, test split.  For each item and need, the cue tokens (everything after the
carriers) are blocked, at every layer, from attending to chosen token sets of the question and
definition line (4D attention mask), or the residual stream at chosen definition tokens is replaced
by that of the operand-counterfactual prompt.  Token sets:
  Hq  question line            Dn  needed definition sentence   Do  other definition sentence
  On  needed operand token(s)  Pn  tokens after the operand to the end of the needed sentence
"""
from __future__ import annotations

import argparse, json, os, time
import torch

from jcot.models import load, encode, candidate_ids
from jcot.fm2 import DOMAINS, make_set, build, check_prompted, counterfactual
from jcot.interventions import patch_positions
from jcot.run_fm2 import label_tokens
from jlens.hooks import ActivationRecorder


def token_sets(tok, prompt, T, it, need, n_car):
    dom = DOMAINS[it.domain]
    labs = label_tokens(tok, prompt, T, n_car, "EMIT", False)
    blk = prompt.rfind("\n\n") + 2
    lines = prompt[blk:].split("\n")
    d0 = blk + len(lines[0]) + 1                       # start of the defs line
    dline = lines[1]
    oth = "Q" if need == "P" else "P"
    import jcot.fm2 as fm2
    if fm2.STYLE == "copy":
        sent = lambda v: f"{v} is {dom.values[it.op[v]]}."
    else:
        sent = lambda v: f"{v} is the {dom.noun} after {dom.values[it.op[v]]}."
    sn, so = sent(need), sent(oth)
    assert dline.count(sn) == 1 and dline.count(so) == 1, dline
    a_n = d0 + dline.index(sn)
    e_n = a_n + len(sn)
    opv = dom.values[it.op[need]]
    a_op = e_n - 1 - len(opv)                          # operand ends right before the final '.'
    assert prompt[a_op:e_n] == opv + "."
    a_o = d0 + dline.index(so)
    e_o = a_o + len(so)
    enc = tok(prompt, add_special_tokens=True, return_offsets_mapping=True)
    shift = T - len(enc.input_ids)
    assert shift in (0, 1)

    def toks(a, b):
        return [i + shift for i, (x, y) in enumerate(enc["offset_mapping"]) if y > x and x < b and y > a]
    S = dict(Hq=[q for q in range(T) if labs[q] == "head"],
             Dn=toks(a_n, e_n), Do=toks(a_o, e_o),
             On=toks(a_op, a_op + len(opv)), Pn=toks(a_op + len(opv), e_n))
    S["D"] = [q for q in range(T) if labs[q] == "defs"]
    car = [q for q in range(T) if labs[q] == "carrier"]
    S["cue"] = [q for q in range(T) if q > max(car) and labs[q] not in ("head", "defs", "carrier")]
    S["car"] = car
    ok = (not set(S["On"]) & set(S["Pn"]) and S["On"] and S["Pn"]
          and set(S["Dn"]) <= set(S["D"]) and set(S["Do"]) <= set(S["D"]) and not set(S["Dn"]) & set(S["Do"]))
    return S, ok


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
    json.dump(vars(args) | {"n_layers": L}, open(os.path.join(args.out, "meta.json"), "w"))
    for domain in args.domains.split(","):
        cand_all = candidate_ids(tok, domain)
        items = make_set(domain, args.n, args.seed, args.split, k_shot=args.kshot, d=args.d)
        recs, t0, skipped = [], time.time(), 0
        for idx, p in enumerate(items[:args.n_use]):
            check_prompted(p)
            for need in ("P", "Q"):
                pc, xstar = counterfactual(p, need, f"{args.split}-{args.seed}-{idx}")
                check_prompted(pc, cells=[("EMIT", "P"), ("EMIT", "Q")])
                prompt, prompt_c = build(p, "EMIT", need), build(pc, "EMIT", need)
                ids, ids_c = encode(tok, prompt), encode(tok, prompt_c)
                assert ids.shape == ids_c.shape
                T = ids.shape[1]
                S, ok = token_sets(tok, prompt, T, p.item, need, args.d)
                Sc, _ = token_sets(tok, prompt_c, T, pc.item, need, args.d)
                if not ok or {k: Sc[k] for k in ("On", "Pn", "Dn")} != {k: S[k] for k in ("On", "Pn", "Dn")}:
                    skipped += 1
                    continue
                diff = (ids[0] != ids_c[0]).nonzero().flatten().tolist()
                assert set(diff) <= set(S["On"]), (diff, S["On"])     # cf differs only at the operand
                ans_tok = cand_all[p.item.answer("EMIT", need)]
                xs_tok = cand_all[xstar]
                with torch.inference_mode(), ActivationRecorder(lm.layers, at=list(range(L))) as rec:
                    hf(ids_c)
                src = {l: rec.activations[l].detach() for l in range(L)}
                base = torch.tril(torch.ones(T, T, dtype=torch.bool))[None, None]

                def mask(block):
                    m = base.clone()
                    for q in S["cue"]:
                        m[0, 0, q, block] = False
                    return m

                allq = S["Hq"] + S["D"]
                runs = {"clean": (None, None), "full_mask": (base, None),
                        "ko_all": (mask(allq), None)}
                for k in ("On", "Pn", "Dn", "Do"):
                    runs[f"ko_{k}"] = (mask(S[k]), None)
                for k in ("Pn", "On", "Dn"):
                    runs[f"keep_{k}"] = (mask([q for q in allq if q not in S[k]]), None)
                    runs[f"patch_{k}_cf"] = (None, S[k])
                r = dict(i=idx, domain=domain, need=need, T=T, ans_tok=int(ans_tok), xs_tok=int(xs_tok),
                         sets={k: S[k] for k in ("Hq", "On", "Pn", "Dn", "Do", "cue")})
                for nm, (m, pp) in runs.items():
                    with torch.inference_mode():
                        if pp is None:
                            lg = hf(ids, attention_mask=m).logits[0, -1] if m is not None else hf(ids).logits[0, -1]
                        else:
                            with patch_positions(lm.layers, src, pp):
                                lg = hf(ids).logits[0, -1]
                    lg = lg.float().log_softmax(-1)
                    r[nm] = dict(top1=int(lg.argmax()), lp_ans=float(lg[ans_tok]), lp_xs=float(lg[xs_tok]))
                d = abs(r["full_mask"]["lp_ans"] - r["clean"]["lp_ans"])
                assert d < (1e-2 if args.dtype == "float32" else 1e-1), f"4D mask not equivalent to default: {d}"
                assert r["ko_all"]["lp_ans"] != r["clean"]["lp_ans"], "knockout had no effect: mask ignored?"
                recs.append(r)
            if idx % 4 == 0:
                print(f"{domain} {idx}/{args.n_use} {time.time()-t0:.0f}s skipped={skipped}", flush=True)
        with open(os.path.join(args.out, f"{domain}.jsonl"), "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        acc = lambda k: sum(r[k]["top1"] == r["ans_tok"] for r in recs) / max(1, len(recs))
        print(json.dumps(dict(domain=domain, n=len(recs), skipped=skipped,
                              **{k: round(acc(k), 3) for k in recs[0] if isinstance(recs[0][k], dict) and "top1" in recs[0][k]})),
              flush=True)


if __name__ == "__main__":
    main()
