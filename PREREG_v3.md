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

---

# Addendum v3.3: where does the cue read from? (committed before any v3.3 run)

**Motivation.** An internal review of the v3.2 results found, in data already collected but not inspected for this purpose, a need-dependent, value-like readout at the needed definition's own post-operand token (the `.` after `March`), late layers. The v3.2 knockout blocks the whole definition line, so it cannot tell whether the cue reads the operand and computes the value itself, or reads content placed at the post-operand token. Those definition-line readouts are reported as post hoc. This addendum adds a small causal localisation.

**Design.**
- `bare` style, test split, seed 0, generated with n=64 (so items match the v3.2 runs), first 32 items, both domains, `EMIT` only, both needs. Models: every model × domain that passed the v3.2 eligibility rule.
- Token sets in the test block (by character offsets):
  - `Hq`: question line.
  - `Dn`: the needed variable's definition sentence; within it, `On` = operand token(s), `Pn` = tokens after the operand up to the end of the sentence, the rest = `P is the month after`.
  - `Do`: the other variable's definition sentence.
  - cue = all tokens after the carriers (as in v3.2).
- Attention knockouts, at every layer, cue tokens blocked from:
  - `ko_all`: Hq ∪ Dn ∪ Do (replicates v3.2 `ko`);
  - `ko_On`, `ko_Pn`, `ko_Dn`, `ko_Do`: that set only;
  - `keep_Pn`, `keep_On`, `keep_Dn`: Hq ∪ Dn ∪ Do except that set.
- Patches (no mask), residual stream at every layer replaced at these positions by the operand-counterfactual prompt's (same tokens except the operand): `patch_Pn_cf`, `patch_On_cf`, `patch_Dn_cf`. Layer-0 keys/values at `On` keep the original embedding.

**Measures.** Top-1 accuracy (all prompts); for patches, the fraction of clean-correct prompts whose top-1 becomes X*; Δlog p(answer) and Δlog p(X*) relative to clean; item bootstrap.

**Pre-stated readings.**
- **Sanity / positive control for the knockout:** `keep_Dn` accuracy ≥ clean accuracy − 0.15 (the knockout mechanism leaves the computation intact when the needed definition stays visible).
- **R1 (read from the post-operand token):** `keep_Pn` accuracy > chance + 0.20 **and** `patch_Pn_cf` switches ≥ 25% of clean-correct prompts to X*.
- **R2 (operand route):** `keep_On` accuracy > chance + 0.20.
- Neither reading alone separates a value computed at `Pn` from operand information copied into `Pn`; for that we report, descriptively, the late-layer k-profile at `Pn` in bare vs copy runs.

# Addendum v3.4: does the cue apply the step, or read a successor prepared at the operand? (committed before any v3.4 run)

**Motivation.** An internal review of the v3.3 results noted that every v3.3 intervention acts on whole positions at all layers. "The cue reads the operand token" therefore cannot separate (a) the cue reading the operand's identity and applying the relation itself from (b) the cue copying a successor that the operand position (which follows `the month after`) has already computed. In `keep_On` the cue also cannot see the relation word, so it must take the relation from the operand's residual stream or from the exemplars. The review also noted that the v3.2 knockout margin cannot show whether the carriers relay *which variable was asked*. This addendum adds a relation swap, layer-restricted operand knockouts and a question-only knockout.

**Design.**
- Same prompts as v3.3: `bare` style, test split, seed 0, generated with n=64, first 32 items, both domains, `EMIT`, both needs. Models: every model × domain that passes the v3.2 eligibility rule.
- **Relation-swap prompt** ("before"): the needed definition's relation word is changed, `P is the month after March.` → `P is the month before March.`; the answer becomes the predecessor X⁻ of the operand. Nothing else changes. An item × need is skipped (and counted) if X⁻ is not a readout value (e.g. a banned letter), coincides with either operand or either computed value, or if the token sequences differ anywhere but at the relation token(s) (the set `R`).
- Conditions on the original ("after") prompt, unless stated:
  - `rel_clean`: the "before" prompt itself, no intervention.
  - `patch_On_rel`: residual stream at `On` replaced, at every layer, by that of the "before" prompt.
  - `patch_R_rel`: residual stream at `R` (the relation token) replaced, at every layer, by that of the "before" prompt.
  - `keep_On_rel`: the "before" prompt, cue blocked from the question and both definitions except `On` (as v3.3 `keep_On`).
  - `keep_On`: as v3.3 (replication).
  - Layer-restricted `ko_On`: cue tokens blocked from `On` only at layers in [ℓ, L) (`ko_On_ge_ℓ`) or only in [0, ℓ) (`ko_On_lt_ℓ`), for ℓ ∈ {⌊L/4⌋, ⌊L/2⌋, ⌊3L/4⌋}; implemented by passing the block mask to the model and restoring the unmodified causal mask at the other layers. Check: blocking at all layers reproduces v3.3 `ko_On`; blocking at no layer reproduces clean.
  - `ko_Hq`: cue blocked from the question line only.

**Measures.** Top-1 accuracy (answer = successor X); the rate at which the top-1 output is X⁻ (predecessor) and, for `ko_Hq`, the rate of the other variable's value; for patches, the fraction of clean-correct prompts whose output becomes X⁻; mean Δlog p; item bootstrap.

**Pre-stated readings** (per model × domain cell):
- **Sanity (relation):** `rel_clean` accuracy for X⁻ > chance + 0.20. Cells failing this are reported but the relation readings S1–S3 are uninterpretable for them.
- **S1 (step prepared at the operand position):** `patch_On_rel` switches ≥ 25% of clean-correct prompts to X⁻.
- **S2 (relation read by the cue from the relation token):** `patch_R_rel` switches ≥ 25% of clean-correct prompts to X⁻.
- **S3 (relation carried in the operand's residual stream):** under `keep_On_rel`, the X⁻ rate > chance + 0.20.
- **T (late read):** `ko_On_ge_⌊3L/4⌋` accuracy ≤ chance + 0.10 **and** `ko_On_lt_⌊3L/4⌋` accuracy ≥ clean − 0.15: the read of the operand that matters happens in the last quarter. Other ℓ are descriptive.
- **Q (question relayed):** descriptive only: `ko_Hq` accuracy and other-value rate vs clean.
- S1 and S2 are not mutually exclusive; if both fail, neither account is supported.

# Addendum v3.5: how does the asked variable reach the cue when the question is out of view? (committed before any v3.5 run)

**Motivation.** In the v3.4 run on Qwen2.5-1.5B (descriptive measure Q), blocking the cue from the question line (`ko_Hq`) left accuracy near its clean value for both needs (months 0.48 vs 0.50; letters 0.79 vs 0.85; P and Q similar), so the information about which variable was asked reaches the cue through positions after the question: the definition line, whose tokens can attend to the question, or the carriers, from which a probe recovers the asked variable. This addendum tests which route carries it. No other v3.4 result was used to design it.

**Design.** Same prompts, models and eligibility rule as v3.3/v3.4 (`bare` style, test split, seed 0, n=64, first 32 items, both domains, `EMIT`, both needs). The *other-need prompt* is the same prompt with the question letter swapped (`Find Q.`); an item × need is skipped (and counted) if the token sequences differ anywhere outside the question line. Conditions, all on the original prompt:
- `clean`; `ko_Hq`: cue blocked from the question line (as v3.4).
- `ko_Hq_C`: cue blocked from the question line and the carriers.
- Under `ko_Hq`, residual stream replaced at every layer by that of the other-need prompt at: the carriers (`koHq_patch_C`); the whole definition line (`koHq_patch_D`); the needed / other definition sentence (`koHq_patch_Dn`, `koHq_patch_Do`); every position between the question line and the cue (`koHq_patch_mid`).
- Without knockout: carriers patched from the other-need prompt (`patch_C`).
- Check: `koHq_patch_mid` must reproduce the other-need prompt under `ko_Hq` (`ko_Hq_other`) up to numerical tolerance.

**Measures.** Top-1 accuracy; rate of the other variable's value; for patches under `ko_Hq`, the fraction of prompts correct under `ko_Hq` whose output becomes the other variable's value ("switch rate").

**Pre-stated readings** (per eligible model × domain cell):
- **Sanity:** `ko_Hq` accuracy ≥ clean − 0.15 **and** `koHq_patch_mid` switch rate ≥ 0.50 (the asked variable reaches the cue without the question, through positions after it). Cells failing this are reported; V1–V2 are then uninterpretable.
- **V1 (relayed through the carriers):** `koHq_patch_C` switch rate ≥ 0.25.
- **V2 (relayed through the definition line):** `koHq_patch_D` switch rate ≥ 0.25.
- Descriptive: `ko_Hq_C` accuracy, `patch_C` switch rate without knockout, the `Dn`/`Do` split.
- V1 and V2 are not exclusive.

# Addendum v3.6: knockout controls, layer-resolved knockouts, operand transplant across operations (committed before any v3.6 run on test items)

**Motivation.** An external review of the draft (after v3.3–v3.4 results were known) raised four points this addendum tests: (i) the operand knockout could reflect a generic side effect of masking a token the cue attends to strongly, not operand-specific dependence; (ii) the v3.4 timing test used only the prompts admitted by the relation-swap rule (47 of 64 for letters) and only three cut points; (iii) the relation swap was uninterpretable, so where the successor is formed remains open; (iv) causal effects should be compared on a continuous scale. Code: `jcot/controls_fm2.py`. Behavioural feasibility of alternative relations was measured on the **dev split only** (`jcot/opswap_feas.py`, results in `results_v2/opswap_feas/`), never on test items.

**Design.** Same prompts and eligibility rule as v3.3–v3.5 (`bare` style, test split, seed 0, n=64, first 32 items, both domains, `EMIT`, both needs); all prompts are used (no relation-based exclusion outside Part C). Models: every model × domain cell that passes the v3.2 eligibility rule, in this order: Qwen2.5-3B (if eligible), Qwen2.5-1.5B, SmolLM2-1.7B.
- **Part A, knockout controls.** At every layer the cue tokens are blocked from: `On` (replication); `Oo` (the other definition's operand); `Nn` (the noun token of the needed definition, e.g. `month`); `Vn` (the variable letter of the needed definition); `Amatch` (the count-matched positions outside the question, definition and cue lines whose mean clean attention from the cue tokens, over layers and heads, is closest to that of `On`); `Rand0–2` (three count-matched random position sets outside those lines; fixed seeds).
- **Part B, layer-resolved knockouts.** With `b_j = round(jL/8)`, the cue is blocked from S ∈ {`On`, `Pn`, `Oo`, carriers} only at layers [b_j, b_{j+1}) for each of the 8 bins, and, for S ∈ {`On`, `Pn`}, at layers [b_j, L); and from `On` only at layers [0, c) for c ∈ {⌊L/4⌋, ⌊L/2⌋, ⌊3L/4⌋}. Checks: blocking from bin 0 onwards reproduces the full knockout.
- **Part C, operand transplant.** The *alternative-operation prompt* renders every definition of the prompt (test block and exemplars) with relation r* instead of "after" (e.g. `P is two months after March.`), with the same operands; its answer is X₂ (e.g. May). An item × need is skipped (and counted) if X₂ or the alternative answer of the other variable is not a valid readout value, equals an operand, coincides between the two variables, or is written in the test block, or if the two prompts differ in length or in the positions of `On`/`Pn`. The residual stream of the original prompt at `On` (and, as a control, `Pn`) is replaced by that of the alternative-operation prompt at all layers, only at [0, c), or only at [c, L) for the three cuts. Measures: rate at which the top-1 output becomes X₂ among prompts that are correct in the clean original prompt and whose alternative-operation prompt yields X₂ ("transplant switch rate"); log-odds shift towards X₂ (as defined below).
- **Choice of r\*** (fixed rule, applied per model to the dev-split feasibility runs before any Part C run): among {before, two_after, two_before}, the relation with the highest minimum (over the two domains) dev accuracy; Part C runs only in cells whose dev accuracy for r* exceeds chance + 0.20.

**Measures.** Top-1 accuracy; rate of the other variable's value; Δ accuracy vs clean; for patches and transplants, the log-odds shift Δ = [log p_patched(Y) − log p_patched(X)] − [log p_clean(Y) − log p_clean(X)] towards the donor answer Y; item bootstrap (both needs of an item averaged).

**Pre-stated readings** (per eligible cell):
- **K1 (operand-specific dependence):** `ko_On` accuracy ≤ chance + 0.10 **and** each of `ko_Nn`, `ko_Vn`, `ko_Amatch` and the mean of `ko_Rand0–2` has accuracy ≥ clean − 0.15.
- **K2 (other-operand redirection is specific):** under `ko_On` the other-variable rate exceeds clean by ≥ 0.25, and under each control knockout of K1 it exceeds clean by < 0.10.
- **T′ (late read, all prompts):** as v3.4's T on all 64 prompts: accuracy with the cue blocked from `On` at [⌊3L/4⌋, L) ≤ chance + 0.10 **and** blocked only at [0, ⌊3L/4⌋) ≥ clean − 0.15. Bin-wise knockouts are descriptive (heatmap).
- **Sanity C:** the alternative-operation prompt yields X₂ in > chance + 0.20 of prompts and ≥ 16 prompts enter the transplant switch rate. Otherwise C1–C2 are uninterpretable.
- **C1 (operation-specific content at the operand position):** the all-layer `On` transplant switch rate ≥ 0.25.
- **C2 (that content is read late):** C1 holds and the [⌊3L/4⌋, L) transplant switch rate is ≥ 0.5 × the all-layer rate while the [0, ⌊L/2⌋) rate is < 0.5 × the all-layer rate. Descriptive: the `Pn` transplant, the other cuts.
- Interpretation fixed in advance: C1 failing with Sanity C met means the cue does not take the operation from the operand position (consistent with the step being applied at or after the cue's read of the operand's identity); C1 holding means the operand position carries operation-specific content that the cue uses (compatible with the successor being prepared there, or with the operand state carrying the relation label); it does not by itself show where the step is applied.

# Addendum v3.7: two 7B base models on a GPU (committed before any run on these models)

**Motivation.** The review asked whether the findings hold in a larger model with higher accuracy. A 7–8B model does not fit the CPU machine used so far; this addendum runs the existing pre-registered design, unchanged, on a rented GPU. No result on either model below has been seen; the models were chosen before any run on them (one same-family scale-up of the main model, one fully open model from another family; neither gated).

**Models.** `Qwen/Qwen2.5-7B` (tag `q7`) and `allenai/OLMo-2-1124-7B` (tag `o7`), both base models, bfloat16 (as Qwen2.5-3B), on one CUDA GPU. The exact model revisions are recorded in each run's `meta.json`/log.

**Procedure (identical commands to the Qwen2.5-3B runs; script `scripts/gpu/run_pod.sh`).** Per model: behaviour screen (n=24, seed 1); restricted J-lens fit (24 FineWeb prompts, months and letters); v3.2 bare cue and identity control (test split, n=64, patches on the first 32 items) with the v3.2 eligibility rule per domain; v3.3 localisation; then v3.4 relation swap, v3.5 question route, v3.6 knockout controls / layer-resolved knockouts / transplant (r* chosen by the v3.6 dev-split rule; Part C only where that rule allows), and the standard-cue question-use test (dev split, n=96, descriptive). Every pre-stated reading of v3.2–v3.6 applies unchanged, including the v3.6 bf16 tolerance (deviation 13). The review analyses (`jcot/review_analyses.py`) are run on the new tags.

**Order and budget.** The GPU budget is capped at about $20. Steps run in this order: GPU reproducibility check; screen, lens fit, bare, identity control and localisation for `q7`, then for `o7`; then v3.4, v3.5, v3.6 and question use for `q7`, then for `o7`. Any step not completed within the budget is reported as not run; no step is dropped or re-run because of its result.

**GPU reproducibility check (before any 7B run).** Qwen2.5-1.5B's lens fit and v3.2 bare run are repeated on the GPU in float32 (TF32 off) with the original flags and compared with the committed CPU run (`jcot/gpu_check.py`). Pre-stated criterion: the top-1 output agrees on ≥ 0.98 of all (prompt, cell) records, patch records included, and every mid-band and late-layer mean of the lens contrasts differs by at most 0.005 z. If it fails, the 7B results are still reported, with the failure stated next to them.

**Reporting.** The 7B models are added as further model × domain conditions. Every range and count in the paper is recomputed over all conditions, and ineligible conditions are reported as such; no result is reported for one model and withheld for the other.
