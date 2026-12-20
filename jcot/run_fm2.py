"""Runner for the NEED x OUTPUT paradigm (jcot.fm2).

Per item, the 7 cells (EMIT/COMPOSE/LATE x need P/Q, + NEITHER) are run; for every token of the
test block from the defs line onward we store, at every layer, candidate-set z-scores under the
logit lens and the restricted J-lens, the model's own next-token top-10 ids, and segment labels.
Carrier token ids are asserted identical across the 7 cells.

With --patch, for each output format and need n the prompt is re-run with all block outputs at the
carrier positions replaced by those of (a) the other-need prompt and (b) the NEITHER prompt, and
the answer log-prob is recorded (carrier-patching causal test).
"""
from __future__ import annotations

import argparse, json, os, time
import torch

from jcot.models import load, encode, candidate_ids
from jcot.fm2 import (CELLS, OUTPUTS, DOMAINS, make_set, build, readout_values, check_prompted,
                      counterfactual)
from jcot.interventions import patch_positions
from jlens.hooks import ActivationRecorder


def label_tokens(tok, prompt: str, n_tokens: int, n_carriers: int, out: str, written: bool):
    blk = prompt.rfind("\n\n") + 2
    lines = prompt[blk:].split("\n")
    labs = ["head", "defs"] + (["written"] if written else []) + ["carrier"] * n_carriers
    if out in ("LATE", "LOOKUP"):
        labs.append("rline")
    labs.append("cue")
    assert len(labs) == len(lines), (labs, lines)
    spans, c = [], blk
    for lab, ln in zip(labs, lines):
        spans.append((lab, c, c + len(ln) + 1))
        c += len(ln) + 1
    enc = tok(prompt, add_special_tokens=True, return_offsets_mapping=True)
    shift = n_tokens - len(enc.input_ids)
    assert shift in (0, 1)
    out_l = ["prefix"] * n_tokens
    for i, (a, b) in enumerate(enc["offset_mapping"]):
        if b <= a:
            continue
        for lab, s, e in spans:
            if s <= a < e:
                out_l[i + shift] = lab
    return out_l


class JLens:
    """Restricted J-lens rows for one domain, gathered from one or more fit files."""

    def __init__(self, paths: list[str], domain: str, cand: list[int], model: str):
        self.R = None
        for p in paths:
            st = torch.load(p, weights_only=False)
            assert st["model"] == model, (st["model"], model)
            if domain not in st["token_ids"]:
                continue
            assert st["token_ids"][domain] == cand, "lens candidate ids differ from tokenizer"
            assert st["norm_kind"] == "rmsnorm" and float(st["offsets"].abs().max()) == 0.0
            sel = [st["cand_ids"].index(t) for t in cand]
            rows = st["rows"].float()[:, :, sel]                 # [P, L-1, K, d]
            P = rows.shape[0]
            self.R = rows.mean(0)
            self.RA = rows[: P // 2].mean(0)                     # split halves (reliability)
            self.RB = rows[P // 2:].mean(0)
            self.path = p
            break
        assert self.R is not None, f"no lens for {domain}"


def zs(s):
    return (s - s.mean(-1, keepdim=True)) / s.std(-1, keepdim=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lens", required=True, help="comma-separated fit files")
    ap.add_argument("--domains", default="months,letters")
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--d", type=int, default=4)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kshot", type=int, default=3)
    ap.add_argument("--patch", action="store_true")
    ap.add_argument("--behaviour-only", action="store_true")
    ap.add_argument("--outputs", default="EMIT,COMPOSE,LATE,LOOKUP")
    ap.add_argument("--patch-n", type=int, default=10 ** 9, help="patch only the first N items")
    ap.add_argument("--no-cf", action="store_true", help="skip operand-counterfactual cells")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--style", default="std", choices=["std", "bare", "copy"],
                    help="EMIT prompt style (fm2.STYLE): std = 'Answer: P is', bare = 'Answer:', copy = identity defs")
    args = ap.parse_args()
    import jcot.fm2 as fm2
    fm2.STYLE = args.style
    os.makedirs(args.out, exist_ok=True)
    hf, tok, lm = load(args.model, dtype=getattr(torch, args.dtype))
    L = lm.n_layers
    json.dump(vars(args) | {"n_layers": L, "d_model": lm.d_model},
              open(os.path.join(args.out, "meta.json"), "w"))
    norm, head = lm._final_norm, lm._lm_head
    assert getattr(head, "bias", None) is None
    for domain in args.domains.split(","):
        dom = DOMAINS[domain]
        rv = readout_values(dom)                                   # value indices in z-set
        cand_all = candidate_ids(tok, domain)                      # one id per domain value
        cand = [cand_all[i] for i in rv]
        Wc = head.weight[cand].float()
        if not args.behaviour_only:
            J = JLens(args.lens.split(","), domain, cand_all, args.model)
            selr = rv
            JR, JA, JB = J.R[:, selr], J.RA[:, selr], J.RB[:, selr]
        sp_ids = {}                                                # surface variants for exclusion
        for i in rv:
            v = dom.values[i]
            sp_ids[i] = {cand_all[i]} | set(tok.encode(v, add_special_tokens=False)[:1])
        items = make_set(domain, args.n, args.seed, args.split, k_shot=args.kshot, d=args.d)
        recs, store = [], []
        t0 = time.time()
        for idx, p in enumerate(items):
            check_prompted(p)
            it = p.item
            acts, car_ids, cells = {}, None, {}
            todo = [(o, n, p) for o, n in CELLS if o in args.outputs.split(",") + ["NEITHER"]]
            if "EMIT" in args.outputs.split(",") and not args.no_cf:
                todo += [("EMIT_CF", n, counterfactual(p, n, f"{args.split}-{args.seed}-{idx}")[0]) for n in ("P", "Q")]
                for _, _, pc in todo[-2:]:
                    check_prompted(pc, cells=[("EMIT", "P"), ("EMIT", "Q")])   # leak checks on the cf prompts too
            do_patch = args.patch and idx < args.patch_n
            for out, need, pp in todo:
                it = pp.item
                rout = "EMIT" if out == "EMIT_CF" else out
                prompt = build(pp, rout, need)
                ids = encode(tok, prompt)
                T = ids.shape[1]
                labs = label_tokens(tok, prompt, T, args.d, rout, False)
                pos = [q for q in range(T) if labs[q] not in ("prefix", "head")]
                car = [q for q in range(T) if labs[q] == "carrier"]
                hdp = [q for q in range(T) if labs[q] == "head"]
                dfp = [q for q in range(T) if labs[q] == "defs"]
                cid = ids[0, car].tolist()
                if car_ids is None:
                    car_ids = cid
                assert cid == car_ids, "carrier tokens differ across cells"
                with torch.inference_mode(), ActivationRecorder(lm.layers, at=list(range(L))) as rec:
                    logits = hf(ids).logits[0].float()
                hs = [rec.activations[l][0] for l in range(L)]
                last = logits[-1]
                lpv = last.log_softmax(-1)
                ans = it.answer(rout, need)
                at = tok.encode(it.answer_text(rout, need), add_special_tokens=False)
                ans_tok = cand_all[ans] if ans is not None else at[0]
                cl = last[cand]
                r = dict(i=idx, domain=domain, out=out, need=need, first=it.first,
                         xP=it.X["P"], xQ=it.X["Q"], opP=it.op["P"], opQ=it.op["Q"], r=it.r,
                         ans=ans, T=T, car=car, pos=pos, labels=[labs[q] for q in pos],
                         top1=int(last.argmax()), ans_tok=int(ans_tok),
                         lp_ans=float(lpv[ans_tok]),
                         cand_pred=rv[int(cl.argmax())],
                         cand_lp=cl.log_softmax(-1).tolist(),
                         mass=float(lpv[cand].exp().sum()))
                r["acc"] = int(r["top1"] == ans_tok)
                recs.append(r)
                if do_patch:
                    acts[(out, need)] = {l: rec.activations[l].detach() for l in range(L)}
                    cells[(out, need)] = (ids, car, ans_tok, hdp, dfp)
                if args.behaviour_only:
                    continue
                top10 = logits[pos].topk(10, -1).indices
                zl = torch.zeros(L, len(pos), len(rv))
                zj = torch.zeros(L, len(pos), len(rv))
                zA = torch.zeros(L, len(pos), len(rv))
                zB = torch.zeros(L, len(pos), len(rv))
                with torch.inference_mode():
                    for l in range(L):
                        h = hs[l][pos].float()
                        zl[l] = zs(norm(h) @ Wc.T) if l < L - 1 else zs(logits[pos][:, cand])
                        if l < L - 1:
                            zj[l] = zs(h @ JR[l].T)
                            zA[l] = zs(h @ JA[l].T)
                            zB[l] = zs(h @ JB[l].T)
                        else:
                            zj[l] = zA[l] = zB[l] = zl[l]
                    res_car = torch.stack([hs[l][car].float().mean(0) for l in range(L)]).half()
                    res_last = torch.stack([hs[l][-4:].float() for l in range(L)]).half()   # [L, 4, d]
                store.append(dict(zl=zl.half(), zj=zj.half(), zA=zA.half(), zB=zB.half(),
                                  top10=top10.short() if top10.max() < 32767 else top10.int(),
                                  res_car=res_car, res_last=res_last))
            if do_patch:
                for out in [o for o in OUTPUTS if o in args.outputs.split(",")]:
                    for need in ("P", "Q"):
                        ids, car, ans_tok, hdp, dfp = cells[(out, need)]
                        oth = "Q" if need == "P" else "P"
                        res = {}
                        for src_name, src_key in (("other", (out, oth)), ("neither", ("NEITHER", "-"))):
                            src = acts[src_key]
                            scar = cells[src_key][1]          # carriers: token-identical, may be
                            assert len(scar) == len(car)      # at other absolute positions
                            if src_name == "other":
                                assert cells[src_key][0].shape == ids.shape and scar == car
                            with torch.inference_mode(), patch_positions(lm.layers, src, car, scar):
                                lg = hf(ids).logits[0, -1].float().log_softmax(-1)
                            res[src_name] = dict(lp_ans=float(lg[ans_tok]), top1=int(lg.argmax()))
                        # positive control: patch the instruction line from the other-need prompt
                        o_ids, _, o_ans, o_hdp, _ = cells[(out, oth)]
                        assert o_hdp == hdp
                        with torch.inference_mode(), patch_positions(lm.layers, acts[(out, oth)], hdp):
                            lg = hf(ids).logits[0, -1].float().log_softmax(-1)
                        res["head_other"] = dict(lp_ans=float(lg[ans_tok]), top1=int(lg.argmax()),
                                                 lp_other=float(lg[o_ans]))
                        if out == "EMIT" and args.style == "std":
                            # the need letter in the cue ("Answer: P is") sits at T-2
                            assert tok.decode(ids[0, -2]).strip() == need
                            with torch.inference_mode(), patch_positions(lm.layers, acts[(out, oth)], [ids.shape[1] - 2]):
                                lg = hf(ids).logits[0, -1].float().log_softmax(-1)
                            res["cueletter_other"] = dict(lp_ans=float(lg[ans_tok]), top1=int(lg.argmax()),
                                                          lp_other=float(lg[o_ans]))
                        if out == "EMIT" and ("EMIT_CF", need) in cells:
                            c_ids, c_car, c_ans, _, c_dfp = cells[("EMIT_CF", need)]
                            assert c_ids.shape == ids.shape and c_car == car and c_dfp == dfp
                            for nm, ps in (("carrier_cf", car), ("defs_cf", dfp)):
                                with torch.inference_mode(), patch_positions(lm.layers, acts[("EMIT_CF", need)], ps):
                                    lg = hf(ids).logits[0, -1].float().log_softmax(-1)
                                res[nm] = dict(lp_ans=float(lg[ans_tok]), top1=int(lg.argmax()),
                                               lp_other=float(lg[c_ans]), other_tok=int(c_ans))
                        if out == "EMIT" and args.style in ("bare", "copy"):
                            # relay test: the cue tokens may not attend to the question and definition lines
                            # (all layers), so whatever reaches the answer must pass through the carriers
                            T = ids.shape[1]
                            cue = [q for q in range(T) if q not in car and q not in hdp and q not in dfp and q > max(car)]
                            base = torch.tril(torch.ones(T, T, dtype=torch.bool))[None, None]
                            if idx == 0 and need == "P":
                                with torch.inference_mode():
                                    a = hf(ids).logits[0, -1].float()
                                    b = hf(ids, attention_mask=base).logits[0, -1].float()
                                assert float((a - b).abs().max()) <= 1e-3 * float(a.abs().max()) + 1e-4, "4D mask not honoured"
                            def ko_mask(block):
                                m = base.clone()
                                for q in cue:
                                    m[0, 0, q, block] = False
                                return m
                            m_ko, m_ctrl = ko_mask(hdp + dfp), ko_mask(car)
                            runs = [("ko", m_ko, None, None), ("ko_ctrl", m_ctrl, None, None),
                                    ("ko_carrier_other", m_ko, acts[(out, oth)], None)]
                            if ("EMIT_CF", need) in cells:
                                runs.append(("ko_carrier_cf", m_ko, acts[("EMIT_CF", need)], cells[("EMIT_CF", need)][2]))
                            for nm, msk, src, otok in runs:
                                with torch.inference_mode():
                                    if src is None:
                                        lg = hf(ids, attention_mask=msk).logits[0, -1].float().log_softmax(-1)
                                    else:
                                        with patch_positions(lm.layers, src, car):
                                            lg = hf(ids, attention_mask=msk).logits[0, -1].float().log_softmax(-1)
                                res[nm] = dict(lp_ans=float(lg[ans_tok]), top1=int(lg.argmax()),
                                               lp_other=float(lg[o_ans if otok is None else otok]))
                                if otok is not None:
                                    res[nm]["other_tok"] = int(otok)
                        recs.append(dict(i=idx, domain=domain, out=out, need=need, kind="patch", **res))
            if idx % 8 == 0:
                print(f"{domain} {idx}/{len(items)} {time.time()-t0:.0f}s", flush=True)
        with open(os.path.join(args.out, f"{domain}.jsonl"), "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        if not args.behaviour_only:
            torch.save(store, os.path.join(args.out, f"{domain}_z.pt"))
        import numpy as np
        for out, need in [c for c in CELLS if c[0] in args.outputs.split(",") + ["NEITHER"]]:
            sub = [r for r in recs if r.get("out") == out and r.get("need") == need and "acc" in r]
            print(json.dumps(dict(model=args.model, domain=domain, out=out, need=need,
                                  acc=float(np.mean([r["acc"] for r in sub])),
                                  lp_ans=float(np.mean([r["lp_ans"] for r in sub])),
                                  emitX=float(np.mean([r["cand_pred"] == r["x" + need] for r in sub]))
                                  if need != "-" else None,
                                  mass=float(np.mean([r["mass"] for r in sub])))), flush=True)


if __name__ == "__main__":
    main()
