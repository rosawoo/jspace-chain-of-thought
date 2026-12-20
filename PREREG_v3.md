# Pre-registration (v3): question-first silent one-hop computation

Frozen before any main-run result was inspected. Prior data seen: a behaviour screen (24 items per
model/domain) and a 32-item months readout pilot on Qwen2.5-1.5B with a 4-prompt lens
(`results_v2/pilot_fm2/read_q15`). That pilot showed need effects of about 0 at carriers and a
late-layer effect at the answer cue. The pilot is excluded from all reported statistics.

## Design (code: `jcot/fm2.py`, `jcot/run_fm2.py`, `jcot/analyze_fm2.py`)
- Domains: months and letters. Exemplars come from the other domain (k=3). d=4 carrier sentences
  drawn per item from a split-specific pool. The question comes first.
- Cells per item: EMIT need P, EMIT need Q, NEITHER, and EMIT_CF for P and for Q (operand
  counterfactual for the needed variable).
- Items: n=96 per domain, split=dev, seed=0. Patching on the first 48 items.
- Models: those passing the eligibility gate. Gate: EMIT accuracy > chance + 0.20 in both domains
  on the behaviour screen. The screen is re-run with the final generator in
  `results_v2/screen`, and the paper reports that table.
- Lenses:
  - restricted J-lens: 24 FineWeb sample-10BT prompts, T=128, skip_first=16, final-block target;
  - logit lens;
  - split-half J-lenses (prompts 0–11 and 12–23) as a reliability check.

## Primary statistics (per model × domain; band = layers [floor(L/4), floor(3L/4)))
- H1 (no need-driven holding at carriers): N_carrier from the J-lens, band mean, item-bootstrap 95% CI.
  - Prediction from the pilot: the CI lies inside ±delta.
  - delta = 0.05 z, and also at most 5% of the peak cue-position need effect for that model/domain.
  - Report "equivalent to 0" only if the 95% CI lies inside ±delta (equivalent to TOST at
    alpha = 0.025 per side). Otherwise report "inconclusive" or "positive".
- H2 (no value-specific content at carriers): D_carrier, the operand-counterfactual contrast; same
  rule as H1.
- H3 (carriers are not causally used): the carriers ← counterfactual-definition patch.
  - Report Δlog p(answer) with CI and the flip rate to the counterfactual answer.
  - Predicted: |Δacc| ≤ 0.05, flip ≤ 0.05.
  - Positive controls (must succeed for H3 to be interpretable): definition-line ← counterfactual
    flips ≥ 50% of correctly answered items to X*, and cue-letter ← other-need flips ≥ 50%.
- H4 (timing): the need effect at the final cue position exceeds 0.5 z at some layer; we report the
  first layer (as relative depth) where its per-layer CI excludes 0. Descriptive.
- J vs logit: band and per-layer differences reported descriptively; no directional claim
  pre-registered.

## Multiple comparisons
H1 to H3 are tested per model × domain (≤ 12 cells each). For equivalence claims we require every
cell to pass, which is conservative and needs no correction. Any positive effect is reported with
Holm correction across cells.

## Lag decomposition (exploratory, labelled as such)
- Lag bins {0}, [1,4), [4,16), [16,64), [64,∞).
- 4 held-out FineWeb prompts, 16 stratified targets each.
- Report signed energy shares and top-1 agreement on 8 further held-out prompts.
- Report the need effect at cue positions decomposed by lag.

## Deviations
Every deviation will be listed in the paper appendix.

---

# Addendum v3.2: bare cue, identity control, relay test

Committed before any v3.2 readout or patching result was inspected. Seen beforehand:
- main v3 results for Qwen2.5-1.5B;
- an internal review of them;
- a 24-item behavioural feasibility check of the new styles on the test split.

## Why
- **Redundant question.** With the cue `Answer: P is` the question line is redundant (the cue names the variable), so a model need not use the advance question at all.
- **Carrier patch cannot separate the two accounts.** A value that is held at the carriers but redundant with the definition line would leave the answer unchanged, just as a value that is not held at all.
- **Operand spill-over (months).** Late-layer carrier readouts of the value (k=0) can come from spill-over of the operand (k=-1), which is present in the text, onto its neighbours.

## Design (code: `--style` in `jcot/run_fm2.py`, `jcot/fm2.py`)
- **`bare` style:** `Find P.` ... `Answer: the month is` (or `the letter is`). The cue does not name the variable, so the question is necessary.
  - Amended before any bare run: in the feasibility check the cue `Answer:` alone gave months accuracy 0.08 (Qwen2.5-1.5B), mostly non-month outputs that follow the letter-valued exemplars. `Answer: the month is` gave 0.48, with the needed value chosen 0.48 vs the other variable's 0.23.
  - Exemplars use the same style.
  - Split `test`, seed 0, n=64 per domain.
  - Patching on the first 32 items.
  - Same lenses, carriers and cells as v3.
- **`copy` style (control, readouts only):** identity definitions `P is March. Q is August.`, the same cue as `bare`, answer = operand.
  - Same items, n=64 (item order depends on n, so the same n is needed for exact pairing).
  - Item.X stays operand+1, so the k-profile is aligned with the bare run.
- **Relay test (bare, patched items):** the cue tokens (`Answer:` line) are blocked from attending to the question and definition lines at all layers (4D attention mask). The runs are:
  - `ko`: the knockout alone;
  - `ko_ctrl`: the cue is blocked from attending to the carriers instead;
  - `ko_carrier_cf`: knockout, plus carrier states from the counterfactual-definition prompt;
  - `ko_carrier_other`: knockout, plus carrier states from the other-question prompt.
- **Eligibility:** a model × domain enters the bare analyses if bare EMIT accuracy in the run itself exceeds chance + 0.20.

## Statistics (per model × domain; late layers = [floor(3L/4), L); item bootstrap)
- **B1 (need-driven value at carriers, bare):**
  - Late-layer carrier N at k=0, with CI. Holm-corrected across cells if any is positive.
  - Reported alongside N at k=-1 (the needed operand).
  - Prediction (just in time): N(k=0) at most 5% of the late cue N(k=0), and no larger than N(k=-1).
- **B2 (value beyond operand spill-over):**
  - Profile ratio R = D(k=0)/D(k=-1) at the carriers, late layers, for bare vs copy.
  - Report R_bare - R_copy with a paired bootstrap CI over shared items.
  - Prediction: the CI includes 0 or is negative.
- **B3 (relay):**
  - Accuracy under `ko` and `ko_ctrl`.
  - For `ko_carrier_cf`: the rate of switching to X*. For `ko_carrier_other`: the rate of switching to X_other.
  - Descriptive, with one pre-stated reading: if `ko` accuracy stays above chance + 0.20 and `ko_carrier_cf` switches ≥ 50% of the items that stay correct under `ko`, the carriers relay value-relevant content (the operand or the value; B1/B2 tell which).
- **B4:** the need probe on bare runs, descriptive.

## Robustness applied to all runs (v3 and v3.2)
- Carrier effects with and without the top-10 position exclusion.
- Exact (Clopper-Pearson) upper bounds for patch flip counts of 0.
