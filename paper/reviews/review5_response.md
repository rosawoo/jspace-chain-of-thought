# Response to review 5 (external review of draft 4)

Each point of the review is listed with what was changed and where to check it in `paper/main.pdf`. "Not done" items say why. Numbers come from the macros in `paper/numbers.tex`, which `paper/make_results.py` generates from the committed result files. They describe the draft at the time of writing; the paper text is authoritative.

## 2. Make the main finding prominent

- **Done.** The abstract, the introduction (running example, three-questions table, paragraph after it) and Fig. 1 (`fig:route`) now lead with the dissociation:
  - The operand token: knocking it out drops accuracy to ≤ 0.00.
  - The token after it: the successor is readable there, but knocking it out costs ≤ 0.12 and patching it shifts the log-odds by ≤ 0.044 nats.
- **Done.** The redirection to the other operand's successor (0.64–1.00 of prompts) is in the abstract, the introduction and §4.3.

## Weakness 1: when is the successor computed?

- **Done.** The introduction separates three questions: readable / depended on / applied.
  - The "applied" row says the question is not settled.
  - The discussion names both mechanisms (late application at the cue; a successor prepared at the operand in a format the lenses miss) and says the evidence does not distinguish them.
- **Done.** The sentence "We find no sign that small models compute it in advance…" was removed. `grep "no sign"` returns nothing.
- **Done, outcome negative.** The operation-swap transplant (addendum v3.6, pre-registered before any test run) ran.
  - The pre-registered rule, applied on dev items, chose *before*. On dev, *two after* reached at most 0.19 and *two before* 0. SmolLM2 letters fell below the gate for *before* (0.08), so its transplant was not run.
  - On test items the alternative prompt is answered correctly in only 0.23–0.41 of prompts.
  - Only 3–11 prompts per condition qualify (correct under both operations), short of the pre-registered 16. The sanity check fails in all 3 conditions run, and the transplant is reported as uninterpretable (§4.5, App. L).
  - Larger, more capable models were not feasible on this hardware (CPU, 15 GB).

## Weakness 2: "readable but unused" is too strong

- **Done.** "Unused", "not on the route" and "do not relay" were removed (`grep` returns nothing). The paper now says that carrier states have small, sometimes nonzero effects that do not redirect the answer.
- **Done.** Continuous log-odds shifts Δ (eq. 3) are reported for the operand, P_n, the definition line and the carriers (Table in App. H, plus the introduction and §4.3).
  - Operand patch: 2.7–5.7 nats.
  - P_n patch: ≤ 0.044 nats, at least 61 times smaller than the operand.
  - Carrier patch: −0.003 to 0.028 nats.
- **Done.** The carrier-knockout accuracy change (−0.19 to +0.11) is stated in §4.3, with both readings: some use of the carriers, or a side effect of the mask.

## Weakness 3: identity-control confound

- **Done.** The numerator and denominator are reported separately (§4.2, "ratio components").
  - At P_n, the value component D(0), successor minus identity, ranges from −0.26 to +0.07.
  - The operand component D(−1) ranges from −0.58 to −0.35.
  - So the higher ratio comes from a weaker operand component, not from more value content. The claim of an extra value trace was withdrawn.
- **Partly done.** A better-matched relational control was attempted: *before* is the same form as *after*. It failed its behavioural check, both as a control (v3.4) and in the transplant. This is stated in the limitations ("Readouts and controls").
- **Not done: arbitrary in-context mappings.** These are listed as the main open control in the limitations. The models here barely perform *before*, so an arbitrary mapping was not expected to pass a behavioural gate.

## Weakness 4: eligibility is weak

- **Done.** Paired accuracy, question sensitivity and conditional selection are reported for every condition (Table `tab:select`, §4.1).
  - Paired accuracy is 0.11–0.78 (at least 0.5 in 3 of 6 conditions). The text says the models use the question, but most not reliably.
- **Partly done.** The main knockouts and patches are repeated on items answered correctly for both needs (App. H; 2–24 items per condition). The operand knockout and the redirection are unchanged; smaller effects differ on the tiniest subsets (the P_n knockout costs up to 0.50 on 2 items). The discussion calls this check weak.

## Weakness 5: bare cue as the centrepiece

- **Done.** The bare cue is now the primary design (§§2–4.5). The standard cue is a comparison (§4.6, App. F).
- **Done.** The carrier bounds are split:
  - bare cue: 0/192 (the conditions whose positive control passes), upper bound 1.5%;
  - standard cue: 0/333, upper bound 0.9%.
  - Both are stated as treating prompts as independent.
- **Qualification.** The bare-cue runs cover only the conditions that pass the bare-cue gate. More items were not feasible.

## Weakness 6: novelty

- **Done.** The related-work section has a paragraph contrasting this paper with O'Neill & Reid, MicroLens (Zahedi et al.), Shalev Merin and Gurnee et al. Each claim was checked against the arXiv abstract.
- **Done.** The contributions were rewritten as four single-idea items centred on localisation, late operand access and redirection. The restricted J-lens is no longer a headline contribution; it is a method detail with a benchmark in App. B.
  - Benchmark (App. B): 21 times faster than the full per-prompt Jacobian (19 s vs 409 s on Qwen2.5-0.5B), relative error below 1e-4, similar peak memory.

## 4.1 Model coverage

- **Done.** Qwen2.5-3B now has bare-cue, identity-control, localisation, relation-swap (v3.4), question-route (v3.5) and knockout-control/timing/transplant (v3.6) results, so every bare-cue addendum covers 6 conditions (3 models; v3.6 transplant: the 5 conditions that passed the dev rule). The question-route run also covers SmolLM2-1.7B, and the standard-cue question-use test covers all three models. The other eligible models from the screen were not run with the bare cue for lack of compute; this is stated.
- **Not feasible.** A 7–8B model does not fit this hardware; this is stated in the limitations.

## 4.2 Timing

- **Done.** The language is qualified throughout: knockout timing shows when the cue's read matters, not where a representation forms.
- **Done.** The timing was rerun on all 64 prompts (v3.6 T′). T′ holds in 4 of 6 conditions (both Qwen models) and fails for SmolLM2-1.7B in both domains, where the sixth eighth of the layers also matters.
- **New result.** In every condition the single most important eighth of the layers is the seventh. Blocking the operand there alone removes at least 83% of the full effect, and no eighth in the first half matters (≤ 0.02). Heatmap in Fig. `fig:heatmap`.

## 4.3 Knockout side effects

- **Done.** Knockout controls (v3.6, Table `tab:controls`) block, in turn:
  - the noun of the needed definition;
  - its variable letter;
  - an attention-matched set;
  - three random sets;
  - the other operand.
- **Reported honestly.** In the two Qwen models, blocking the noun costs up to 0.17 accuracy, mostly just over the pre-registered tolerance of 0.15. So K1 holds in 3 of 6 conditions and K2 in 2 of 6 (both SmolLM2-1.7B). The text says the dependence is concentrated on the operand but, in the Qwen models, not confined to it. Every other control changes accuracy by at most 0.05.

## 4.4 Statistics

- **Done.**
  - The operand-pair cluster bootstrap widens CIs by a factor of at most 1.2.
  - Leave-one-value-out leaves the three causal contrasts qualitatively unchanged.
  - Onset with a three-consecutive-layer persistence rule changes 1 of 4 onsets (App. I).

## 4.5 Decoding metrics

- **Mostly done.** Table `tab:decode` and App. Table `tab:decodefull` report top-1, top-3, MRR and pairwise accuracy at O_n, P_n, the carriers and the cue, for the successor and identity conditions and both lenses. The correct/incorrect split is reported only for the cue (top-1 on correctly answered prompts).

## 5. Submission issues

| Issue | Status |
|---|---|
| ?? in behaviour screen / Table 9 | Filled: all 10 models screened (24 items per domain); 6 pass the gate in both domains, 8 in at least one; no MISSING macros |
| Table 2 / Table 5 overflow | Fixed: wide tables use `table*`; no overfull boxes in the log |
| Unresolved ?? reference | Fixed (`tab:need` exists; no undefined references) |
| Fourth addendum (v3.5) missing | Reported in App. K and §4.3 |
| Subset of models in App. G | The list of what ran is stated; deferred runs are listed |
| Main body ≤ 8 pages | Discussion ends on page 8 |
| Impact and AI-use statements | Added; AI-use wording revised at the author's request |
| Captions above tables | Checked by script: all tables have captions above |
| Figure 3 contradicts text | Fixed: it plotted the unconditional donor rate. It now plots the switch rate among clean-correct prompts, with an assert in `make_results.py` |

## 6. Writing

- The abstract is about 185 words. It is rewritten along the suggested lines.
- Task before method; the J-lens is introduced in two sentences before its equation.
- Running-example notation table (`tab:notation`).
- Explicit equations for N, D, D(k), R and Δ.
- Organised by research question (§§4.1–4.6). The chronology of the pre-registration addenda moved to App. A, which has a status table (`tab:prereg`).
- "Cells" replaced by "conditions" (`grep` finds no "cell").
- Limitations split into headed paragraphs.

## 7. Figures

- Fig. 1 (`fig:route`) is the flagship figure: lens readout, knockout accuracy and patch log-odds by position.
- The need-effect figure is split into separately scaled panels for the cue and the carriers, with CIs.
- Layer × position heatmap (`fig:heatmap`).
- k-profile figure in the main text (`fig:kprofile_bare`).

## 8–9. Abstract and title

- **Done.** The title is now "Early Readability, Late Retrieval: Where Lens Readouts and Causal Dependence Diverge".

## 11. The reviewer's five questions

1. **Items where the model follows both questions:** yes, App. H. The pattern holds, but these items are few in some conditions.
2. **A stronger model:** Qwen2.5-3B (bare-cue accuracy 0.73–0.89) shows the same dissociation. A 7–8B model is not feasible here.
3. **Precomputed versus cue computation:** attempted and uninterpretable (failed sanity check); stated as open.
4. **Association-breaking controls:** the identity control and the ratio components are reported. Arbitrary mappings were not done; this is a limitation.
5. **Continuous effects:** yes. The operand patch effect is at least 61 times the P_n effect; carrier effects are ≤ 0.028 nats.

## Independent audit (after the revision)

An independent audit agent re-checked the revised draft against `numbers.tex`, the generated tables and the result files. All of its findings were fixed except the two listed under "Not changed" at the end. The main ones:

- **Numbers and wording that didn't match the data:**
  - the ratio is higher in 3 of 4 conditions, not all;
  - the standard-cue onset is at relative depth 0.71–0.78;
  - the last-eighth effect is now reported;
  - the dev/test splits are stated;
  - the *two after* range is corrected;
  - the transplant failure is attributed correctly (too few prompts correct under both operations);
  - "61×" is stated as a lower bound;
  - k-profile peaks are about D, not N;
  - "mostly elicits" is fixed;
  - carrier value components are "at or below zero".
- **Overclaims:**
  - contribution 2 and the discussion no longer say that the definition (which contains O_n) is not needed;
  - a small successor-specific readout at O_n (bare minus identity, CI above zero in 3 of 4 conditions) is now reported;
  - the abstract says "two small open models";
  - the limitations say the causal results come from two 1.5–1.7B models;
  - the transplant is described as uninterpretable wherever it appears;
  - the probe claim is hedged;
  - "redundant" became "largely redundant", with the accuracy change from swapping the question;
  - the monitoring advice is scoped.
- **Pre-registration:**
  - post hoc analyses are labelled in the main text;
  - "each experiment was pre-registered" was corrected;
  - the v3.5 months sanity failure is stated in the main text;
  - the main-text carrier bound uses the 87 prompts that pass the controls;
  - the per-condition gate deviation is listed;
  - B1 is reported both by point estimate and by CI;
  - the v3.3 knockout sanity check was added to the status table.
- **Inconsistencies:** model coverage is stated per addendum; table captions document every column; the figure caption for the dotted line is fixed; unreferenced floats are now referenced.
- **Anonymity:**
  - internal file and function names were removed from the PDF;
  - the PDF metadata title was fixed and the author field is "Anonymous Authors";
  - the AI-use statement no longer names the assistant (changed at the author's request).
- **Not changed:**
  - the symbol overlaps D vs D_n and N vs N_n (subscripted, defined in Table 1);
  - a rounding display in the question-use table (0.23→0.26 vs +0.02; the true difference is 0.021).

## Final runs (added after the last two queued jobs finished)

- **v3.5 question route on SmolLM2-1.7B:** the pre-registered sanity check fails in both domains (patching every position between question and cue switches only 0.38 and 0.08 of answers, below the required 0.5). The sanity criterion therefore holds in 2 of 6 conditions (Qwen2.5-1.5B letters, Qwen2.5-3B months), where V2 holds and V1 does not. The paper's conclusion (the question reaches the cue through the definitions, not the filler) is stated only for those two.
- **Standard-cue question-use test on Qwen2.5-3B:** now included. Across the three models, swapping the question raises the rate of the other variable's value by at most +0.02 and changes accuracy by −0.21 to +0.07; deleting the question changes it by −0.13 to +0.22. "Largely redundant" is kept, with these ranges in the text.
- **Final build:** 16 pages; main text, including the impact statement, ends on page 8; no `??`, no undefined references, no overfull boxes.
