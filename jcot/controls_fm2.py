"""Addendum v3.6 (PREREG_v3.md): knockout controls, layer-resolved knockouts on all prompts, and an
operand transplant across operations.  Same bare-cue EMIT prompts as v3.3-v3.5 (test split, seed 0,
n=64, first 32 items, both needs).

Part A (knockout controls): the cue tokens are blocked, at every layer, from
  On (replication), Oo (the other definition's operand), Nn (the noun token of the needed definition,
  e.g. 'month'), Vn (the variable letter of the needed definition), the count-matched token(s) whose
  clean cue attention mass is closest to that of On among positions outside the question and definition
  lines (Amatch), and three count-matched random sets of positions outside the question and definition
  lines (Rand0-2).
Part B (layer-resolved knockouts): for each set S in {On, Pn, Oo, car}, the cue is blocked from S
  only in one of 8 consecutive layer bins; for On and Pn also from the start of each bin onwards.
Part C (operand transplant, only with --rel): the residual stream at On (and, as a control, Pn) is
  replaced by that of the same prompt rendered with another relation (in the test block and the
  exemplars), at all layers, only in [0, l) or only in [l, L) for l in {L/4, L/2, 3L/4}.
"""
from __future__ import annotations

import argparse, json, os, random, time
import torch

from jcot.models import load, encode, candidate_ids
import jcot.fm2 as fm2
from jcot.fm2 import DOMAINS, make_set, build, check_prompted
from jcot.interventions import patch_positions
from jcot.locate_fm2 import token_sets
from jcot.relation_fm2 import LayerMask, capture_masks
from jcot.opswap_feas import RELS, valid
from jlens.hooks import ActivationRecorder


def cue_attention_mass(hf, ids, cue):
    """Mean attention (over layers and heads) from the cue tokens to every position, eager attention."""
    prev = hf.config._attn_implementation
    hf.set_attn_implementation("eager")
    try:
        with torch.inference_mode():
            out = hf(ids, output_attentions=True)
        A = torch.stack([a[0].float() for a in out.attentions])     # [L, H, T, T]
        return A[:, :, cue, :].mean((0, 1, 2)), out.logits[0, -1]    # [T], eager logits (for a check)
    finally:
        hf.set_attn_implementation(prev)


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
    ap.add_argument("--rel", default=None, help="relation for the operand transplant (Part C), e.g. two_after")
    ap.add_argument("--rel-domains", default=None, help="domains in which Part C runs (default: all)")
    ap.add_argument("--parts", default="A,B,C")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    parts = set(args.parts.split(","))
    fm2.STYLE = "bare"
    fm2.REL = None
    os.makedirs(args.out, exist_ok=True)
    hf, tok, lm = load(args.model, dtype=getattr(torch, args.dtype))
    L = lm.n_layers
    # fp32: exact-equivalence check of cached/batched vs full passes.  bf16: rounding differs between attention
    # implementations and batch shapes, so differences are recorded (max reported in check.json) and only gross
    # discrepancies (>= 1 nat) abort.
    TOL = 1e-2 if args.dtype == "float32" else 1.0
    DIFFS = []

    def close(a, b):
        d = abs(float(a) - float(b)); DIFFS.append(d)
        return d < TOL
    bins = [round(b * L / 8) for b in range(9)]
    cuts = sorted({L // 4, L // 2, (3 * L) // 4})
    json.dump(vars(args) | {"n_layers": L, "bins": bins, "cuts": cuts},
              open(os.path.join(args.out, "meta.json"), "w"))
    for domain in args.domains.split(","):
        cand = candidate_ids(tok, domain)
        dom = DOMAINS[domain]
        items = make_set(domain, args.n, args.seed, args.split, k_shot=args.kshot, d=args.d)
        recs, t0, skipped = [], time.time(), {}
        for idx, p in enumerate(items[:args.n_use]):
            check_prompted(p)
            it = p.item
            for need in ("P", "Q"):
                oth = "Q" if need == "P" else "P"
                prompt = build(p, "EMIT", need)
                ids = encode(tok, prompt)
                T = ids.shape[1]
                S, ok = token_sets(tok, prompt, T, it, need, args.d)
                So, ok2 = token_sets(tok, prompt, T, it, oth, args.d)
                if not (ok and ok2):
                    skipped["sets"] = skipped.get("sets", 0) + 1
                    continue
                S["Oo"] = So["On"]
                # noun and variable-letter tokens of the needed definition (first tokens of the sentence)
                dn_text = [tok.decode(ids[0, q]) for q in S["Dn"]]
                S["Nn"] = [q for q, s in zip(S["Dn"], dn_text) if s.strip() == dom.noun]
                S["Vn"] = [q for q, s in zip(S["Dn"], dn_text) if s.strip() == need][:1]
                if not S["Nn"] or not S["Vn"]:
                    skipped["noun"] = skipped.get("noun", 0) + 1
                    continue
                qd = set(S["Hq"]) | set(S["D"]) | set(S["cue"])
                outside = [q for q in range(1, T) if q not in qd]
                k = len(S["On"])
                mass, eager_lg = cue_attention_mass(hf, ids, S["cue"])
                m_on = float(mass[S["On"]].mean())
                S["Amatch"] = sorted(outside, key=lambda q: abs(float(mass[q]) - m_on))[:k]
                rng = random.Random(f"ctrl-{domain}-{idx}-{need}")
                for j in range(3):
                    S[f"Rand{j}"] = rng.sample(outside, k)
                ans_tok = cand[it.answer("EMIT", need)]
                oth_tok = cand[it.answer("EMIT", oth)]
                base = torch.tril(torch.ones(T, T, dtype=torch.bool))[None, None]

                def mask(block):
                    m = base.clone()
                    for q in S["cue"]:
                        m[0, 0, q, block] = False
                    return m

                r = dict(i=idx, domain=domain, need=need, T=T, ans_tok=int(ans_tok), oth_tok=int(oth_tok),
                         sets={kk: S[kk] for kk in ("On", "Pn", "Oo", "Nn", "Vn", "Amatch", "Hq")},
                         mass_On=m_on, mass_Amatch=float(mass[S["Amatch"]].mean()))

                def rec_(nm, lg, extra=None):
                    lg = lg.float().log_softmax(-1)
                    r[nm] = dict(top1=int(lg.argmax()), lp_ans=float(lg[ans_tok]), lp_oth=float(lg[oth_tok]))
                    if extra is not None:
                        r[nm]["lp_x2"] = float(lg[extra])

                # Every knockout only changes what the cue tokens attend to, so all positions before the cue are
                # identical across conditions: run the prefix once and re-run only the cue tokens with a cached
                # prefix (exactly equivalent up to floating point; checked below on every prompt and, for the
                # first prompt of each domain, against full forward passes).
                c0 = min(S["cue"])
                assert S["cue"] == list(range(c0, T))
                with torch.inference_mode():
                    cache0 = hf(ids[:, :c0], use_cache=True).past_key_values

                def suf_batch(conds, cache=cache0, s=c0, max_b=24):
                    """conds: list of (name, block_positions or None, active layer set or None=all).
                    Each condition runs as one batch element; its knockout mask applies in its active layers and the
                    plain causal mask elsewhere.  The cached prefix is shared (exactly equivalent to separate runs)."""
                    out = {}
                    q = T - s
                    bs = base[:, :, s:, :]
                    for k0 in range(0, len(conds), max_b):
                        chunk = conds[k0:k0 + max_b]
                        B = len(chunk)
                        mks = [mask(blk)[:, :, s:, :] if blk is not None else bs for _, blk, _ in chunk]
                        per = [torch.cat([m if (act is None or l in act) else bs for m, (_, _, act) in zip(mks, chunk)], 0)
                               for l in range(L)]
                        hs = [layer.register_forward_pre_hook(
                            lambda mod, a_, kw, l=l: (a_, {**kw, "attention_mask": per[l]}), with_kwargs=True)
                            for l, layer in enumerate(lm.layers)]
                        try:
                            if B > 1:
                                cache.batch_repeat_interleave(B)
                            lg = hf(ids[:, s:].expand(B, -1), past_key_values=cache, use_cache=True,
                                    attention_mask=torch.cat([bs] * B, 0)).logits[:, -1]
                        finally:
                            for h in hs:
                                h.remove()
                            cache.crop(-q)
                            if B > 1:
                                cache.batch_select_indices(torch.tensor([0]))
                        for (nm, _, _), row in zip(chunk, lg):
                            out[nm] = row
                    return out

                with torch.inference_mode():
                    conds = [("clean", None, None), ("full_mask", None, set())]
                    if "A" in parts:
                        conds += [(f"ko_{nm}", S[nm], None)
                                  for nm in ("On", "Oo", "Nn", "Vn", "Amatch", "Rand0", "Rand1", "Rand2")]
                    if "B" in parts:
                        for nm in ("On", "Pn", "Oo", "car"):
                            for b_ in range(8):
                                conds.append((f"bin_{nm}_{b_}", S[nm], set(range(bins[b_], bins[b_ + 1]))))
                                if nm in ("On", "Pn"):
                                    conds.append((f"ge_{nm}_{b_}", S[nm], set(range(bins[b_], L))))
                        conds += [(f"lt_On_{c}", S["On"], set(range(0, c))) for c in cuts]
                    res = suf_batch(conds)
                    for nm, _, _ in conds:
                        rec_(nm, res[nm])
                    lg_clean = res["clean"]
                    assert close(float(eager_lg.float().log_softmax(-1)[ans_tok]), r["clean"]["lp_ans"])
                    if not recs:      # first prompt of the domain: batched cached passes vs full forward passes
                        full = hf(ids).logits[0, -1].float().log_softmax(-1)
                        assert close(float(full[ans_tok]), r["clean"]["lp_ans"])
                        if "A" in parts:
                            full = hf(ids, attention_mask=mask(S["On"])).logits[0, -1].float().log_softmax(-1)
                            assert close(float(full[ans_tok]), r["ko_On"]["lp_ans"])
                        if "B" in parts:
                            bp_full = capture_masks(hf, lm.layers, ids, base)
                            with LayerMask(lm.layers, bp_full, set(range(bins[6], L))):
                                full = hf(ids, attention_mask=mask(S["On"])).logits[0, -1].float().log_softmax(-1)
                            assert close(float(full[ans_tok]), r["ge_On_6"]["lp_ans"])
                            with LayerMask(lm.layers, bp_full, set(range(bins[2], bins[3]))):
                                full = hf(ids, attention_mask=mask(S["car"])).logits[0, -1].float().log_softmax(-1)
                            assert close(float(full[ans_tok]), r["bin_car_2"]["lp_ans"])
                if "C" in parts and args.rel and (args.rel_domains is None or domain in args.rel_domains.split(",")):
                    fm2.REL = RELS[args.rel]
                    good = valid(p, need)
                    prompt_b = build(p, "EMIT", need)
                    x2 = it.answer("EMIT", need) if good else None
                    fm2.REL = None
                    ids_b = encode(tok, prompt_b)
                    if good and ids_b.shape == ids.shape:
                        Tb = ids_b.shape[1]
                        fm2.REL = RELS[args.rel]
                        Sb, okb = token_sets_rel(tok, prompt_b, Tb, it, need, args.d, dom)
                        fm2.REL = None
                        if okb and Sb["On"] == S["On"] and Sb["Pn"] == S["Pn"]:
                            x2_tok = cand[x2]
                            r["x2_tok"] = int(x2_tok)
                            with torch.inference_mode(), ActivationRecorder(lm.layers, at=list(range(L))) as rec:
                                lg_b = hf(ids_b).logits[0, -1]
                            src_b = {l: rec.activations[l].detach() for l in range(L)}
                            s1 = min(S["On"])     # positions before the operand are unaffected by the transplant
                            tconds = []
                            for nm in ("On", "Pn"):
                                tconds.append((f"tp_{nm}_all", nm, set(range(L))))
                                tconds += [(f"tp_{nm}_lt_{c}", nm, set(range(0, c))) for c in cuts]
                                tconds += [(f"tp_{nm}_ge_{c}", nm, set(range(c, L))) for c in cuts]
                            B = len(tconds)
                            q1 = T - s1
                            with torch.inference_mode():
                                cache1 = hf(ids[:, :s1], use_cache=True).past_key_values
                                rec_("rel_clean", lg_b, x2_tok)
                                rec_("clean_x2", lg_clean, x2_tok)

                                def hook(mod, args_, output, l):
                                    h = output[0] if isinstance(output, tuple) else output
                                    h = h.clone()
                                    for e, (_, nm, act) in enumerate(tconds):
                                        if l in act:
                                            h[e, [x - s1 for x in S[nm]], :] = src_b[l][0, S[nm], :].to(h.dtype)
                                    return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h
                                hs = [layer.register_forward_hook(lambda m_, a_, o_, l=l: hook(m_, a_, o_, l))
                                      for l, layer in enumerate(lm.layers)]
                                try:
                                    cache1.batch_repeat_interleave(B)
                                    lg = hf(ids[:, s1:].expand(B, -1), past_key_values=cache1, use_cache=True).logits[:, -1]
                                finally:
                                    for h_ in hs:
                                        h_.remove()
                                for (nm_, _, _), row in zip(tconds, lg):
                                    rec_(nm_, row, x2_tok)
                                if not any("tp_On_all" in q for q in recs):
                                    with patch_positions(lm.layers, src_b, S["On"]):
                                        full = hf(ids).logits[0, -1].float().log_softmax(-1)
                                    assert close(float(full[x2_tok]), r["tp_On_all"]["lp_x2"])
                                    srcl = {l: v for l, v in src_b.items() if l >= cuts[-1]}
                                    with patch_positions(lm.layers, srcl, S["Pn"]):
                                        full = hf(ids).logits[0, -1].float().log_softmax(-1)
                                    assert close(float(full[x2_tok]), r[f"tp_Pn_ge_{cuts[-1]}"]["lp_x2"])
                        else:
                            skipped["rel_sets"] = skipped.get("rel_sets", 0) + 1
                    else:
                        skipped["rel"] = skipped.get("rel", 0) + 1
                assert close(r["full_mask"]["lp_ans"], r["clean"]["lp_ans"])
                if "B" in parts:
                    assert close(r["ge_On_0"]["lp_ans"], r["ko_On"]["lp_ans"]) if "A" in parts else True
                recs.append(r)
            if idx % 4 == 0:
                print(f"{domain} {idx}/{args.n_use} {time.time()-t0:.0f}s skipped={skipped}", flush=True)
        with open(os.path.join(args.out, f"{domain}.jsonl"), "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        summ = dict(domain=domain, n=len(recs), skipped=skipped)
        for kk in recs[0]:
            if isinstance(recs[0][kk], dict) and "top1" in recs[0][kk] and not kk.startswith(("bin_", "ge_")):
                rr = [r for r in recs if kk in r]
                summ[kk] = round(sum(r[kk]["top1"] == r["ans_tok"] for r in rr) / len(rr), 3)
        tp = [r for r in recs if "tp_On_all" in r and r["clean"]["top1"] == r["ans_tok"]
              and r["rel_clean"]["top1"] == r["x2_tok"]]
        if tp:
            summ["rel_clean_x2"] = round(sum(r["rel_clean"]["top1"] == r["x2_tok"] for r in recs if "rel_clean" in r)
                                         / sum("rel_clean" in r for r in recs), 3)
            summ["n_tp"] = len(tp)
            for kk in [k for k in tp[0] if k.startswith("tp_")]:
                summ["sw_" + kk] = round(sum(r[kk]["top1"] == r["x2_tok"] for r in tp) / len(tp), 3)
        print(json.dumps(summ), flush=True)
        json.dump(dict(dtype=args.dtype, tol=TOL, n_checks=len(DIFFS), max_abs_diff=max(DIFFS) if DIFFS else None),
                  open(os.path.join(args.out, "check.json"), "w"))


def token_sets_rel(tok, prompt, T, it, need, n_car, dom):
    """token_sets for a prompt rendered with fm2.REL: locate the needed operand and the full stop."""
    blk = prompt.rfind("\n\n") + 2
    lines = prompt[blk:].split("\n")
    d0 = blk + len(lines[0]) + 1
    dline = lines[1]
    sent = f"{need} is {fm2.REL[1].format(noun=dom.noun)} {dom.values[it.op[need]]}."
    if dline.count(sent) != 1:
        return None, False
    a_n = d0 + dline.index(sent)
    e_n = a_n + len(sent)
    opv = dom.values[it.op[need]]
    a_op = e_n - 1 - len(opv)
    enc = tok(prompt, add_special_tokens=True, return_offsets_mapping=True)
    shift = T - len(enc.input_ids)

    def toks(a, b):
        return [i + shift for i, (x, y) in enumerate(enc["offset_mapping"]) if y > x and x < b and y > a]
    return dict(On=toks(a_op, a_op + len(opv)), Pn=toks(a_op + len(opv), e_n)), True


if __name__ == "__main__":
    main()
