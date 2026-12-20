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
