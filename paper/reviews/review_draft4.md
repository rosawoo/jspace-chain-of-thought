# Review of draft 4: "Readable but Unused: Lens Signals of a Silent Hop Lie Off the Route to the Answer"

Scope: `paper/sec_*.tex`, `tab_*.tex`, `numbers.tex`, `make_results.py`, `PREREG_v3.md` (v3, v3.2–v3.5), raw files in `results_v2/`.
I ignored the pending v3.5 items (`%NEED*` lines, `\ref{sec:need}`) and the screen macros (`compAccMax`, `compEmitXMax`, `screenModels`, `screenPass`), as asked.

**Overall.** The numbers are reproducible: I regenerated `numbers.tex` and all `tab_*.tex` in a sandbox copy and got byte-identical output, and an independent recomputation of 12 macros from the raw jsonl/json files matches (see §4). The core dissociation (value-like lens readouts at the post-operand token and at the carriers, with no top-1 effect of patching or blocking them) is supported. The problems are in **scope and wording**:
- Several headline claims rest on 1 model, or on 2 models and 4 cells, but read as general.
- One claim used to justify the post hoc switch to late layers is factually wrong.
- A post hoc measure is presented under a "pre-registered" heading in the abstract and intro.
- Descriptive results that cut against the "uninformative relation swap" framing are left out.

I found no fatal issue.

---

## FATAL

None found. The main dissociation survives every check I ran.

---

## MAJOR

### M1. The "last quarter of layers" claim comes from one model but is stated generally
- **Where:** `sec_abstract.tex:7` ("…and only in the last quarter of the layers"); `sec_intro.tex:20` ("and only in the last quarter of the network's layers"); `sec_intro.tex:29-30`; `sec_discussion.tex:6`; `sec_results.tex:155-157`.
- **Evidence:**
  - `relModels = 1` and `relCells = 2`. The v3.4 timing run exists only for Qwen2.5-1.5B: `results_v2/relation/s17/` holds only `meta.json`, and that job is still running.
  - `sec_results.tex:155` says "\relCells{} cells" but never names the model.
- **Fix:** In every location, write "in Qwen2.5-1.5B (2 cells)", or wait for the SmolLM2 run and report `\relModels`. Drop "only" from the abstract and intro unless the claim holds in more than one model.

### M2. A post hoc measure is presented as a pre-registered localisation result
- **Where:**
  - `sec_abstract.tex:7`: "Pre-registered localisations show … blocking that read makes the model answer with the other variable's value".
  - `sec_intro.tex:29-30`: "(4) A pre-registered localisation of the read. Blocking the cue from the needed operand token makes the model answer with the other variable's value".
- **Evidence:**
  - The rate of answering with the other variable's value under `ko_On` is post hoc. The paper says so itself at `sec_results.tex:135` ("post hoc measure") and in `sec_appendix.tex:57`.
  - The v3.3 pre-registered readings are only R1, R2 and the sanity check (PREREG_v3.md:126-129). R2, operand sufficiency, holds in only 3 of 4 cells (`locRtwo = 3`; SmolLM2 letters `keep_On` = 0.08).
- **Fix:**
  - Abstract: "Pre-registered localisations show that the answer needs the cue to read the needed operand token (blocking it drops accuracy to 0 in all 4 cells; post hoc, the model then answers with the other variable's value)".
  - Intro (4): separate the pre-registered readings (R1: 0/4; R2: 3/4; T: 2/2 cells, one model) from the post hoc measures.

### M3. The stated reason for abandoning the pre-registered band is wrong in 5 of 6 cells
- **Where:**
  - `sec_discussion.tex:32`: "The pre-registered layer band ends before the depth at which the value appears even at the cue."
  - `sec_appendix.tex:50`: "In the main runs the need effect at the cue first appears after the pre-registered band".
- **Evidence:** recomputed from `results_v2/main/*/summary_*.json`, `zj/cue_last/EMIT`, `layer_lo > 0`. The first significant layer falls inside `[⌊L/4⌋, ⌊3L/4⌋)` in 5 of 6 cells.

  | Cell | First significant layer | Band |
  |---|---|---|
  | Qwen2.5-1.5B months | 19 | [7, 21) |
  | Qwen2.5-1.5B letters | 20 | [7, 21) |
  | Qwen2.5-3B months | 26 | [9, 27) |
  | SmolLM2-1.7B months | 16 | [6, 18) |
  | SmolLM2-1.7B letters | 17 | [6, 18) |
  | Qwen2.5-3B letters (only exception) | 27 | [9, 27) |

  Part of the confusion is notation. Onset is reported as (l+1)/L, so 0.71–0.78, while the band is given as layer indices. "0.75" therefore looks like the band edge when it is actually the band's last layer.
- **Fix:** Write: "the cue effect first becomes significant only in the last 1–2 layers of the band (5/6 cells) and exceeds 0.5 only after it". Use one depth convention throughout and state it in the H4 paragraph and the `tab_main` caption.

### M4. "Uses neither" and "does not rely on it" overstate the evidence; the carrier patch has measurable effects
- **Where:**
  - `sec_abstract.tex:5`: "Causal tests show that the model uses neither."
  - `sec_discussion.tex:5`: "we find no sign that small models compute it in advance in a form they later use".
  - `sec_results.tex:81` (heading: "Carrier states have no functional effect").
  - `sec_results.tex:137`: "is not used".
- **Evidence:**
  - Carrier patch from the counterfactual prompt: Δlog p(X\*) has a CI above zero in 5 of 10 cells and Δlog p(answer) has a CI below zero in 4 of 10 (`carLpSigXs = 5`, `carLpSigAns = 4`; `tab_carlp`, e.g. Qwen2.5-3B months +0.032 [+0.014, +0.050]). That is a small causal effect of carrier content on the output distribution.
  - Post-operand token: blocking or patching changes log p(answer) by up to 0.10 nats (`locPnDlpMax`) and accuracy by up to 0.06.
  - Carrier knockout: `ko_ctrl` lowers accuracy by 0.19 in Qwen2.5-1.5B letters.
- **Fix:** Use "neither is needed for, nor determines, the answer", or "top-1 behaviour does not depend on them; log-probability effects are ≤ 0.03 nats". Change the H3 heading to "Carrier states do not change the answer (H3)".

### M5. The carrier-patch null is presented without the redundancy confound the pre-registration names
- **Where:** `sec_results.tex:81-91`; `sec_abstract.tex:6` ("switched 0 of 420"); `sec_intro.tex:26`.
- **Evidence:**
  - PREREG v3.2 (line 65) says: "a value that is held at the carriers but redundant with the definition line would leave the answer unchanged, just as a value that is not held at all."
  - The paper raises only the other confound (a model that ignores the question, line 91) and never this one. The cue reads the unpatched definition line directly, so a null patch is expected even if the carriers hold the value.
- **Fix:** Add one sentence at line 91: "and even with the question needed, a null patch cannot separate a carrier value that is redundant with the definition line from no value; the relay knockout below addresses this." In the abstract, lead with the relay knockout, which is the stronger test, and present the 0/420 as secondary.

### M6. "In 3 models and both domains" overstates where H3 can be interpreted
- **Where:** `sec_intro.tex:26` ("In \nModels{} models and both domains, … overwriting them … does not change the answer"); `sec_abstract.tex:6`.
- **Evidence:**
  - SmolLM2-1.7B letters has no interpretable carrier patch in either design: the standard cue-letter control is 0.16 and the bare definition-line control is 0.478 (`tab_carlp`: "no" in both rows).
  - SmolLM2 months is interpretable only in the bare design.
  - The 420 pooled prompts come from 333 Qwen standard-cue prompts plus 87 bare-cue prompts (56 Qwen letters, 31 SmolLM2 months). I recomputed this from the jsonl files.
  - The abstract cites 420 as if it came from the standard design in 3 models.
- **Fix:** "In the 6 of 10 model–domain cells (3 models) whose positive controls pass, carrier patches switched 0 of 420…". State in the intro that SmolLM2 letters has no valid control.

### M7. The bare-design carrier patch (0/142) is reported without saying its positive control failed in half the cells
- **Where:** `sec_results.tex:124`: "switched 0 of 142 correct answers, while patching the definition line switches at least 0.47."
- **Evidence:** `bareDefsFail = 2` of 4 cells (Qwen months 0.469, SmolLM2 letters 0.478) fall below the pre-registered 0.5 criterion. This appears only in `sec_appendix.tex:52`. The standard design was treated more carefully (line 84).
- **Fix:** "…switches at least 0.47 (below the 0.5 criterion in 2 of 4 cells, so H3 is uninterpretable there; the pooled count above uses only passing cells)."

### M8. The relation-swap result is selectively summarised; some descriptive criteria were met
- **Where:** `sec_intro.tex:33` ("uninformative, because the models rarely compute predecessors"); `sec_results.tex:160-162`; `sec_discussion.tex:14`.
- **Evidence:** `tab_relation` and `relation/q15/*.jsonl` (recomputed):
  - With only the operand visible (`keep_On_rel`), Qwen2.5-1.5B months outputs the predecessor in **0.56** of prompts, far above the S3 threshold of 0.28 (`relSthreeDescr = 1`, unused in the text).
  - `patch_On_rel` switches exactly **0.25** (8/32) to X⁻ in months, which meets the S1 threshold descriptively (`relSwOnMax`, unused).
  - So the model *can* compute predecessors. The failure comes from interference: it answers with the other variable's value in 0.39–0.51 of prompts. These descriptive numbers lean towards the "prepared at the operand" accounts, which the paper says remain open.
  - "The models" (plural) refers to one model.
- **Fix:**
  - Report `relSthreeDescr` and `relSwOnMax` as descriptive results, explicitly not interpretable under the pre-registered sanity rule.
  - Replace "rarely compute predecessors" with "the 'before' prompt mostly elicits the other variable's value".
  - Name the model.

### M9. The value readout at the definition token is described as "the needed value", but it is not need-specific
- **Where:** `sec_abstract.tex:4` ("the needed value appears before the answer: at the end of its own definition"); `sec_intro.tex:17`.
- **Evidence:**
  - The readout is the definition effect D(0), which measures each variable's own value whether or not that variable is needed.
  - The need effect at that token is small (0.037–0.192, CI including 0 in Qwen letters) and of similar size in the identity control (`tab_defs`).
  - The paper says this itself at `sec_results.tex:69` ("emphasis on the asked definition rather than need-driven computation").
- **Fix:** "the value of each defined variable appears at the end of its definition (and that of the needed variable only marginally more)".

### M10. The question-use test, relay test and localisation cover a subset of models, but the text does not say which
- **Where:** `sec_results.tex:89-91` (question-use: `quModels = 2`, Qwen2.5-3B missing, model count not stated); `sec_results.tex:111-141` (bare/relay/locate: 2 models, Qwen2.5-3B never run); `sec_appendix.tex:27-32`.
- **Evidence:** The paper never explains why Qwen2.5-3B is absent from v3.2/v3.3. The v3.2 and v3.3 pre-registrations say "every model × domain that passed the v3.2 eligibility rule", which makes an unrun model a deviation.
- **Fix:** Name the models in each paragraph and table caption. Add the missing runs to the deviations list with the reason, e.g. compute.

### M11. Model selection against the pre-registered gate is unexplained (conditional on the pending screen)
- **Where:** `sec_results.tex:5-8` ("We therefore study the one-hop case in \nModels{} eligible models").
- **Evidence:**
  - The pre-registration says "Models: those passing the eligibility gate" (PREREG_v3.md:14).
  - `make_results.py:MODELS` lists six candidates (Qwen3-1.7B, SmolLM3-3B and Falcon3-3B as well), but main runs exist for only three.
  - If the final screen shows more than 3 models passing, the main study is a subset of the eligible models and this is an unlisted deviation.
- **Fix:** Once the screen finishes, state how many models pass and why only 3 were run. List the shortfall in Appendix F.

### M12. The deviation list is incomplete
- **Where:** `sec_appendix.tex:46-57`.
- **Missing items:**
  1. Addendum v3.4 (the "third addendum") is not mentioned at all. Line 48 says only "addenda v3.2 and v3.3 were committed before their runs".
  2. The pre-registered (exploratory) lag decomposition (PREREG_v3.md:45-49) was dropped. `results_v2/lag/` is empty, and commit 4de7776 says "drop unused lag decomposition".
  3. The v3.4 timing knockouts were run on the relation-swap subset: Qwen letters n = 47, not 64 (`tab_timing.tex:8`; `relSkipMax = 17` dropped prompts). The pre-registration applies the skip rule to the relation-swap prompt, but the table reuses it for the timing conditions. This is why `tab_timing` shows clean = 0.85 while `tab_locate` shows 0.88 for the same items, and `sec_results.tex:155` wrongly says "same items as above".
  4. The v3.4 post hoc measures: the other-variable rate for `rel_clean`, and the question-knockout other-value rate (`relHqOthMax`, computed but unreported; the pre-registration lists it as measure Q).
  5. The v3.4 consistency check (blocking at all layers or at none reproduces `ko_On` and clean) is pre-registered but not reported.
  6. The main-run late-layer carrier test reports "6 of 6 uncorrected". The v3 rule says "Any positive effect is reported with Holm correction". The band D effect is also significantly nonzero in 5 of 6 cells (4 positive, 1 negative; `tab_main`) but is only reported as "within margin".
- **Fix:** Add each item. Run the timing conditions on all 64 prompts, or state n = 47 in the text and explain why.

### M13. The localisation was "pre-registered" on the same items whose readouts motivated it
- **Where:** `sec_results.tex:71` and `:132`; `sec_task.tex:45-47`.
- **Evidence:** The v3.3 pre-registration (line 108) was motivated by the post-operand readouts on the test-split items, and it runs on the first 32 of those same items.
- **Effect and fix:** This is not a leak, because the measurements are new interventions, but a reviewer will want it stated. Add: "on the same items whose readouts motivated it (new interventions, not new items)".

---

## MINOR

### Numbers and wording against the data
- **m1.** `sec_results.tex:69`: "at least \pnOverCarMin{} [= 3] times that at the carriers". The actual minimum is 0.0610 / 0.0213 = **2.86** (Qwen months). `{:.0f}` rounds it up. **Fix:** format with `{:.1f}` ("2.9").
- **m2.** `sec_results.tex:135` "drops accuracy to 0.00 or below", `:156` "to at most 0.00", and `:82` "switched at most 0.00" are odd macro phrasings. **Fix:** "to 0 in every cell", "switched none".
- **m3.** `sec_results.tex:139`: "Nor does the operand token itself carry more successor content than when there is nothing to compute". The data are mixed (1 cell higher, 1 lower, 2 inconclusive), so this is absence of evidence, and the analysis is post hoc. **Fix:** "We find no consistent excess … (1 higher, 1 lower, 2 n.s.; post hoc)".
- **m4.** `sec_results.tex:157`: "(H4: relative depth 0.71–0.78 and later)". Those onsets come from the standard-cue runs in 3 models, while the timing result is bare-cue in one model, and 0.71 is earlier than the last quarter. **Fix:** cite the bare-cue cue onset for Qwen2.5-1.5B, or drop the parenthesis.
- **m5.** `sec_discussion.tex:39` (and `sec_results.tex:128`): "blocking the carriers changes accuracy by only −0.19 to +0.11". A 0.19 drop (0.88 → 0.69) is not "only". **Fix:** remove "only" and name the cell.
- **m6.** `sec_results.tex:185` and `sec_discussion.tex:20`:
  - The cue-position J-vs-logit difference of up to 0.47 z, against peaks of 0.50–2.44, is not "agreement" in magnitude. The discussion quotes only r ≥ 0.959.
  - **Fix:** say the two lenses agree in shape (r) and differ in scale by up to 0.47.
- **m7.** `sec_appendix.tex:17`: "differ by at most 0.08 … at any layer and position". `dABmax` covers only the carrier and three cue segments, not the definition positions. **Fix:** "at the carriers and cue positions".
- **m8.** `sec_results.tex:86`: "by at most 0.013 and 0.032 nats" are point estimates. CI bounds reach 0.050 (Qwen2.5-3B months X\*). **Fix:** say "mean changes of at most…".
- **m9.** `sec_results.tex:66-71` and `tab_defs`: the abstract and intro say "Read with the logit lens or the J-lens", but `tab_defs` is J-lens only. I checked `zl/Pn/*` in `defs_tokens_*.json`: the logit lens gives nearly the same values (D(0) 0.24–0.68 vs 0.27–0.76; N(0) 0.036–0.188). **Fix:** add one sentence or a column so the claim is supported.
- **m10.** `sec_results.tex:69`: "of similar size in the identity control". Per cell it is 0.061 vs 0.161, 0.037 vs 0.128, 0.188 vs 0.087, 0.192 vs 0.191, so it differs by about 2× either way in 3 cells. **Fix:** "of the same order".
- **m11.** `sec_discussion.tex:9` ("mostly because the operand is associated") and `:17` ("for an uninteresting reason"). The profile excess over the control is significant in 3 of 4 cells at the post-operand token (`tab_defs` last column) and in 4 of 4 at the carriers. **Fix:** "largely" plus "with a residual value-leaning component in 3/4 cells".
- **m12.** `sec_method.tex:16` vs `:20`: "the 12 months, or 22 letters" vs "38 instead of 1536 cotangents". The fit uses all 26 letters plus 12 months (`fit_restricted.py` builds `cand` over all value types), and only 22 letters are read out. **Fix:** "(the fit uses all 12 months and 26 letters, 38 cotangents; readouts use 22 letters)".
- **m13.** `sec_appendix.tex:10`: the leak check is described as excluding "every answer and their ±1 neighbours", but the operand *is* the −1 neighbour of the value and must appear. The code (`fm2.check_prompted`, line 380) removes operands from the banned set. **Fix:** "…other than the two operands". Also mention that the word check is case-sensitive and splits only on whitespace, full stops and commas.
- **m14.** `sec_method.tex:19-22`: "exact" holds for RMSNorm (all models used). For Qwen2.5-3B the fit ran in bf16 (`sec_method.tex:12`), where the head-identity error is up to 4×10⁻³. **Fix:** "exact up to floating-point precision (bf16 for the 3B model)".
- **m15.** `sec_results.tex:54` and `sec_appendix`: the probe's permutation null uses 20 permutations (`probe_need.py --perms 20`), which makes a 95th percentile crude. **Fix:** state 20, or raise it.

### Internal consistency and cross-references
- **m16.** `sec_results.tex:154`: `\label{sec:relation}` after `\paragraph` resolves to "Section 4" (`main.aux:63`), the section the reader is already in. `sec:need` will have the same problem. **Fix:** use `\subsection*` with `\phantomsection`, or refer to `\cref{tab:timing}`.
- **m17.** `sec_results.tex:127`: "(…\cref{sec:relation} tests that directly.)" The relation paragraph does not test whether the carriers relay which variable was asked; it defers to `sec:need`. **Fix:** point to `sec:need` once v3.5 is in.
- **m18.** Addendum naming is inconsistent:
  - `sec_task.tex:37,45` say "addendum" / "second addendum"; `sec_results.tex:154` says "third addendum"; the appendix uses "v3.2 / v3.3" and never mentions v3.4.
  - **Fix:** use one scheme, e.g. "addendum A1 (v3.2)…", and map it to the file once.
- **m19.** `sec_results.tex:85` pools "across both designs" before the bare design is introduced (line 111). **Fix:** move the pooled sentence after the bare paragraph, or add a forward pointer.
- **m20.** `sec_task.tex:14`: the heading says "Three minimal contrasts" but only two (Need, Definition) are defined. **Fix:** "Two minimal contrasts", or name the third (identity control).
- **m21.** The abstract uses "filler" (`sec_abstract.tex:3,4,6`) while the body uses "carrier". **Fix:** use one term, or write "filler (carrier) sentences" once.
- **m22.** `tab_locate` and `tab_timing`: the column `n` counts prompts (32 items × 2 needs = 64), while the text counts items (32). **Fix:** label it "$n$ prompts".
- **m23.** Overloaded symbols:
  - `d` is both the residual width (`sec_method.tex:5`) and the number of carriers (`sec_task.tex:10`).
  - `T` is the last block (`sec_method.tex:5`), the prompt length (`sec_appendix.tex:4`) and reading "T" (`sec_results.tex:156`).
  - `L` is never defined.
  - **Fix:** rename the carrier count (e.g. `m`), the reading T ("reading Late"), and define `L`.
- **m24.** `sec_task.tex:39`: bare-cue readouts use "the last three tokens of this cue", but the knockout blocks all five cue-line tokens (`run_fm2.py` `cue` = everything after the carriers). **Fix:** define "cue tokens" for the knockout explicitly at `sec_task.tex:43`.
- **m25.** `sec_appendix.tex:57` describes a behaviour-only gate (`results_v2/bare_beh`) that no current result uses; the directory does not exist. **Fix:** remove it, or keep it only once a 3B localisation is reported.
- **m26.** Provenance: the post-operand readouts (`defs_tokens_*.json`) were first committed at 09:47 (898defa), 10 minutes *after* the v3.3 pre-registration (09:37, b740878), even though v3.3 cites them as already seen. Probably harmless (computed but not yet committed), but a repo-reading reviewer will notice. **Fix:** say in Appendix F that they were computed before v3.3 and committed with its table code.

### Missing caveats
- **m27.** Low accuracy and weak variable selection. Several cells sit at 0.36–0.51 accuracy, with other-value rates up to 0.22–0.23 (`tab_question`, `locCleanOtherMax = 0.22`). SmolLM2's cue-letter control fails (0.02, 0.16), so SmolLM2 barely uses the letter to choose a variable. All readout effects average correct and incorrect prompts. **Fix:** add a robustness readout restricted to clean-correct prompts, and state the SmolLM2 caveat in the limitations.
- **m28.** z-units across candidate sets of different sizes (12 vs 22) are not comparable across domains. **Fix:** say so where months and letters magnitudes are compared, e.g. `sec_results.tex:50` and `tab_bare`.
- **m29.** The relay knockout's "format-agnostic" claim (`sec_discussion.tex:29`) holds only for formats the cue's existing circuits read under an off-distribution attention pattern. **Fix:** "information … that the cue's attention reads under the knockout".
- **m30.** Only one prompt template, one carrier count (d = 4) and base models are tested. **Fix:** add these to limitation (i).
- **m31.** Leak and confound assessment: I found no answer-in-prompt leak.
  - The leak check bans values and their neighbours.
  - Carrier tokens are asserted identical across cells.
  - Carrier spans include their newlines, so the carrier patch leaves no gap positions unpatched.
  - Probe CV is grouped by item.
  - The identity control puts the answer in the prompt by design, and the paper says so.
  - The disclosed "marched" carrier is the only near-leak.
  - The remaining confound is the operand→successor association itself, which the paper already treats as its main point.

### Writing
- **m32.** Jargon before definition:
  - "exact candidate-restricted rows" (`sec_abstract.tex:4`).
  - "J-readable", "J-space" (`sec_intro.tex:8`, `sec_related.tex:14-15`).
  - "cell" (first used `sec_results.tex:39`, defined at `:50`).
  - `EMIT` / `COMPOSE` (`sec_results.tex:6-7`).
  - "profile" and $R_\text{bare}-R_\text{copy}$, defined only in table captions.
  - $H_q$ and $D_n$ (used in tables; `sec_task.tex:46` defines $O_n$, $P_n$, $D_o$ but not $D_n$ or $H_q$).
- **m33.** Hard-to-parse sentences:
  - `sec_results.tex:127`: three clauses plus a parenthetical defining the relay measure. Split it into "Relay measure:" plus a definition sentence.
  - `sec_results.tex:141`: "…copies a successor already formed at the operand position, which follows the relation word". The antecedent of "which" is ambiguous; write "(the operand token follows the relation word, so it can attend to it)".
  - `sec_abstract.tex:4`: the main clause is buried under two qualifications. Consider splitting it into two sentences.
  - `sec_intro.tex:16`: "the disagreement is the point of this paper" is informal.
- **m34.** Units: "z units", "standard units" (`sec_results.tex:185`, `sec_discussion.tex:20`) and "standard deviations" (`sec_task.tex:25`) are used interchangeably. Pick "$z$ units".
- **m35.** `sec_intro.tex:31`: "where the lenses read value-like content most clearly". It is clearer than at the carriers, not clearer than at the cue. Add "before the cue".
- **m36.** `sec_intro.tex:24` vs `sec_method.tex:21`: contribution (2) claims "Exact candidate-restricted J-lens rows", but the method says "our contribution is only its use with dense candidate cotangents". Tone down contribution (2) to match.

---

## 4. Macro spot-checks (independent recomputation from raw files)

**Full regeneration.** I copied `make_results.py` to a sandbox with symlinked `results_v2/` and `jcot/` and ran it. `numbers.tex` and all ten `tab_*.tex` came out **byte-identical**; only the 4 screen macros are missing, as expected.

**Independent recomputation** with my own code reading the jsonl/json files directly:

| Macro | Paper | Recomputed | Source | OK |
|---|---|---|---|---|
| carValidFlips / carValidN / carValidUpper | 0 / 420 / 0.7 | 0 / 420 / 0.711 % (1−0.05^(1/420)); n_correct per cell 68+87+89+89 (main) + 56+31 (bare) | main/, bare/ `*.jsonl` patch records vs EMIT_CF answers | yes |
| carCfNTotal | 412 | 68+87+89+89+42+37 = 412 | main/ jsonl | yes |
| locKoOnOtherMin/Max | 0.64 / 1.00 | 0.641 / 1.000 | locate/*/*.jsonl | yes |
| locRtwo | 3 | 3 (SmolLM2 letters keep_On 0.078) | locate | yes |
| locPnDropMax | 0.06 | 0.0625 | locate | yes |
| relGeLateMax / relLtLateDiffMin / relT | 0.00 / −0.11 / 2 | 0.00 / −0.106 / 2 (letters n = 47) | relation/q15 | yes |
| koAccMax / koExcessMax | 0.08 / +0.016 | 0.078 / +0.0156 | bare/*.jsonl | yes |
| bareAccFullMin/Max | 0.41 / 0.80 | 0.406 / 0.805 | bare summaries | yes |
| pnOverCarMin | 3 | **2.86** (rounded up by `{:.0f}`) | bare defs_tokens + summary | **wrong wording (m1)** |
| quToOtherExcessMax / quMismatchDeltaMin | +0.02 / −0.18 | +0.021 / −0.182 | question_use jsonl | yes |
| onsetMin/Max, onsetHalfMin/Max, cueMaxMin | 0.71–0.78, 0.81–0.96, 0.50 | same; SmolLM2 letters peak 0.5001 (passes H4 by 1e-4) | main summaries | yes (but see M3) |
| "41 / 59 unordered value pairs" (Discussion iv) | 41 / 59 | 41 / 59 | main/q15 jsonl | yes |
| relSwOnMax / relSthreeDescr (unused in text) | 0.25 / 1 | 0.250 (8/32), keep_On_rel X⁻ = 0.562 | relation/q15 | see M8 |

Additional check: the patch_On and patch_Dn switch rates are identical in all 4 cells (`locOnDnDiffMax` = 0.00; same top-1 in 100 % of prompts), consistent with the post-operand patch being inert.

---

## Priority order for revision
1. Scope the timing claim and the localisation claims to the models that support them (M1, M2, M6, M10).
2. Correct the band-onset statement (M3) and unify the depth convention.
3. Soften "uses neither" and state the redundancy confound (M4, M5, M7).
4. Report the descriptive relation-swap results (M8).
5. Complete the deviation list, including v3.4, the lag decomposition, the n = 47 subset and Holm (M12, M13).
6. Fix the minor issues, especially m1, m9, m12, m13, m16 and m17.
