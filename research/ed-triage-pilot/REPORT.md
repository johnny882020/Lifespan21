# ED triage pilot: results (2026-12-09)

Protocol: `PROTOCOL.md`. It was frozen as v2 in commit 99b66d0, and Amendment A1 was added in commit 015f798, before
the test set was opened. The 2023 test set was scored **once**, in commit 8952544. All numbers come from `results.json`,
`results_ergo.json` and `dev_results.json`.

## Bottom line

1. **The pre-registered pilot met its success definition.** All three confirmatory gates passed at one-sided
   α = 0.0001.
2. **The result does not mean what it appears to.** Physiology alone (vitals, labs, age and sex) separates
   ESI 1–2 from ESI 3–5 almost perfectly: AUC 0.9994. Text alone (CLIP) is perfect: AUC 1.000.
   - Real triage tools sit around AUC 0.75–0.85, and even the dataset's own paper reports 0.923. A value of
     0.999 is the signature of the synthetic generator, which drew vitals and labs from distributions conditional
     on ESI and wrote one note template and one chief complaint per ESI level.
   - **This dataset can validate a pipeline, not a triage model.**
3. **FaceScore could not be run.** The dataset has no images. This was a declared deviation (protocol section 2).
   No substitute was used.
4. **Two genuine, actionable signals came out of the pilot anyway:**
   - Sensitivity collapses when labs are missing: 0.74 against 0.98 with labs present.
   - The pre-registered threshold rule wastes sensitivity, as explained in the M1 section below.

## H1, primary: M1 (LightGBM on structured data, no text), locked 2023 test

The test set has n = 21,781 encounters, of which 4,506 are ESI 1–2 (prevalence 20.7 %). The threshold, frozen on
2022 data, is 0.986.

| Gate | Target | Estimate | One-sided 99.99 % bound | Met |
|---|---|---|---|---|
| G1 AUC (DeLong) | > 0.80 | 0.9994 | lower 0.9991; p < 10⁻¹⁰⁰ | ✅ |
| G2 Sensitivity, ESI 1–2 | ≥ 0.85 | 0.907 | lower 0.890 | ✅ |
| G3 Specificity | ≥ 0.70 | 1.000 | lower 0.9992 | ✅ |

**Confusion matrix (2×2):**

| | Predicted ESI 1–2 | Predicted ESI 3–5 |
|---|---|---|
| True ESI 1–2 | TP 4,088 | FN 418 (under-triage 9.3 %) |
| True ESI 3–5 | FP 0 | TN 17,275 |

**Descriptive targets** (point estimate [95 % CI]):

| Metric | Target | Estimate | Met (point) |
|---|---|---|---|
| PPV (observed) | ≥ 0.40 | 1.000 [1.000, 1.000] | ✅ |
| NPV (observed) | ≥ 0.95 | 0.976 [0.974, 0.979] | ✅ |
| F1 | ≥ 0.55 | 0.951 [0.947, 0.956] | ✅ |
| Balanced accuracy | ≥ 0.78 | 0.954 [0.949, 0.958] | ✅ |
| MCC | ≥ 0.45 | 0.941 [0.936, 0.947] | ✅ |
| Brier score | ≤ 0.12 | 0.0069 [0.0061, 0.0078] | ✅ |
| Calibration slope | [0.8, 1.2] | 1.05 | ✅ |
| Calibration-in-the-large | ±0.10 | **−0.17** | ❌ (predictions run slightly high in 2023: drift between years) |
| Sensitivity, ESI 1 alone (n = 248) | ≥ 0.90 | 0.992 [0.971, 0.998] | ✅ |
| 5-class macro one-vs-rest AUC (M1-5) | > 0.80 | 0.961 | ✅ |
| Quadratic-weighted κ (M1-5) | ≥ 0.60 | 0.907 | ✅ |

Other checks on the H1 result:
- Site-block bootstrap of the AUC (6 clusters): 0.9991–0.9995. The independence assumption does not drive the result.
- M1-LR, the logistic-regression reference, gives AUC 0.9992, almost the same as LightGBM. The separation is close
  to linear, as you would expect from ESI-conditional sampling.

**5×5 matrix (M1-5; rows are true ESI 1–5, columns are predicted ESI 1–5):**

| True \ Predicted | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| 1 | 241 | 5 | 2 | 0 | 0 |
| 2 | 0 | 4,114 | 144 | 0 | 0 |
| 3 | 0 | 49 | 10,007 | 200 | 0 |
| 4 | 0 | 1 | 512 | 5,257 | 4 |
| 5 | 0 | 0 | 113 | 1,131 | 1 |

Two ESI-1 patients were under-triaged to ESI 3. ESI 5 is almost never predicted: 1,131 of 1,245 were predicted as
ESI 4. The physiology of ESI 4 and ESI 5 is indistinguishable in this generator.

**Threshold finding (post hoc observation, no re-analysis).** The frozen rule took the *highest* threshold with
validation sensitivity ≥ 0.90. Because the classes barely overlap, that rule bought specificity that was already 1.0
and gave up sensitivity: 418 missed high-acuity patients. A rule that sets a sensitivity *floor* and then maximises
sensitivity subject to a specificity target would serve under-triage better. This is a design lesson for the next
protocol. It was not applied here.

## H2: CLIP text arm (leakage demonstration)

M2 is a CLIP ViT-B/16 text tower with a logistic probe. Its test AUC is **1.000** (bootstrap 95 % CI 1.000–1.000).
This matches the structural audit: chief complaint and note template each fix the ESI level exactly. CLIP learned
the generator's lookup table, not clinical reasoning.

## H3: does CLIP text add to physiology?

M3 (physiology + CLIP) minus M1 gives ΔAUC = +0.0006, 95 % CI [+0.0005, +0.0008]. The gain is statistically clear and
clinically meaningless. It is the expected leakage from the text block.

## Controls

| Control | Result | Reading |
|---|---|---|
| C-shuf, 20 permutations, val only (Amendment A1) | Mean AUC 0.495; range 0.31–0.62 | The pipeline passes. The wide spread is why A1 was needed. |
| C-miss, missingness and site only, test | AUC 0.515 | No process leakage through missingness or site. |

## Bias and fairness: M1 at the frozen threshold

| Family | Best-minus-worst AUC gap | Best-minus-worst sensitivity gap | Flag > 0.05 |
|---|---|---|---|
| Sex (F/M) | 0.000 | 0.003 | – |
| Age (< 65 / ≥ 65) | 0.000 | 0.011 | – |
| Country (DK/TR/LV) | 0.000 | 0.011 | – |
| Site (1–6) | 0.001 | 0.020 | – |
| **Labs present / missing** | 0.006 | **0.239** (0.979 against 0.740) | **⚠️** |

- Calibration-in-the-large is negative in nearly every subgroup, ranging from −0.38 at site 1 to +0.01 at site 4.
  This is year-to-year drift.
- Transportability: trained on Denmark and Turkey, then tested on Latvia 2023 (n = 6,478). AUC 0.9994, sensitivity
  0.918, specificity 1.000. Nothing was lost across countries, again because the generator is the same everywhere.
- **Clinical meaning:** when labs are missing, about 1 in 4 high-acuity patients is under-triaged. In a real ED, labs
  are often still pending at triage. If a model like this were ever built on real data, it would need a
  dedicated vitals-only model or threshold, not one shared threshold.

## H4: Ergo-1.0 zero-shot (structured data only)

**Not completed: an infrastructure failure, not a model result.**

| Run | What happened |
|---|---|
| Run 1 (8 parallel workers) | 458 of 600 calls failed with Bedrock `ThrottlingException` on the new account. Kept unchanged in `results_ergo_run1_throttled.json` and `ergo_predictions_run1.csv`. |
| Run 2 (Amendment A2: sequential, backoff up to 8 attempts) | The throttling persisted: the first call failed after about 6.5 minutes of retries. The run was stopped. |

- The quota AWS lists is 10 M tokens/min, but the account's effective throughput is far lower. That pattern looks
  like a limit AWS places on new accounts.
- The 142 valid answers are not a usable sample. 118 of them are ESI 1, because the strata were processed in order
  and throttling began partway through. The protocol's rule (invalid counts as ESI 3) makes run 1's weighted figures
  (sensitivity 0.21, κ 0.21) an artefact. **They are not reported as an Ergo result.**
- Estimated spend: USD 0.17.
- To complete H4: wait for the account's limits to lift, or ask AWS for an increase, then run
  `python run_ergo.py <csv> --rerun-throttled`. The sample, prompt and settings stay unchanged.

## Limitations

- The data are synthetic and conditional on the label, so every performance number reflects the generator.
- `patient_id` is not a person. There are no repeat visits and no clustering.
- Sites are European only. ESI inter-rater variability was not modelled.
- Text arms are leaky by construction.
- FaceScore was not runnable.
- None of this supports a clinical claim. The next step is a real-world dataset with real triage labels and
  physiology, such as MIMIC-IV-ED, run under the same protocol.

## Data citation

Laitinen-Fredriksson Lundström-Imanov G.O.Y., Dulger S.B. FedMML Emergency Department Triage Dataset (2024),
Hugging Face, doi:10.57967/hf/7825, CC BY 4.0.
