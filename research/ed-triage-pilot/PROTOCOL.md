# ED triage pilot: CLIP and FaceScore on FedMML-ED-Triage. Pre-registered protocol (v2, 2026-12-09)

Status: **frozen before any model was fitted.** Before freezing, only the structural audit in section 3 was run, and only on
the training years. No model has been fitted and no test-set row has been analysed. The test set is locked by
the hashes in `split_lock.json`. Any later change is added as a dated amendment below the freeze line; the
text above it is never edited.

Time budget: 12 hours of wall-clock time on 4 CPU cores, including the review. The total Bedrock spend is capped at USD 5.

## 1. Background and question

Under-triage in the emergency department (ED) delays care for time-critical patients, and over-triage
crowds resuscitation bays. The Emergency Severity Index (ESI) runs from 1, immediate, to 5, non-urgent. The dataset
paper reports AUROC 0.923 for its federated multimodal model.

This pilot asks: **how much of that discrimination survives when the inputs that the synthetic generator
derived from the label are removed, and what does a frozen language-image model (CLIP) add?** The work is a
short feasibility and validity pilot. It cannot support a clinical-performance claim, because every row of the
data is synthetic (see section 9).

## 2. Data

- **Source:** `olaflaitinen/fedmml-ed-triage` on Hugging Face, file `fedmml_ed_triage_dataset.csv`.
  - SHA-256 `94b159291b158728ef789e1ec2aef6b81f1fae19b2bd4970abdc2ab897835e0e`.
  - 87,234 synthetic encounters from 6 sites in 3 countries (DK, TR, LV), dated 2020–2023.
  - Licence CC BY 4.0, cited in section 11. The dataset is gated on the Hub; the raw file is not committed here.
- **Outcome.**
  - Primary: high acuity = ESI 1–2 against ESI 3–5. This is binary, so a ROC curve and a confusion matrix are defined.
  - Secondary: all 5 ESI levels.
- **Splits: temporal, fixed before any label analysis.**
  - Train: 2020–2021, n = 43,663.
  - Validation: 2022, n = 21,790. Used for hyper-parameters, calibration and the operating threshold.
  - Test: 2023, n = 21,781. Locked, and used once.
- **Unit of analysis: the encounter.** `patient_id` takes only 96 values. One id carries different sexes and
  ages across sites, so it is a generator artefact, not a person. It is excluded from every model, and no
  patient-level grouping is possible. This limitation is reported.
- **FaceScore cannot run.** The dataset has **no images**. FaceScore, the face-photo survival model, needs a
  face photograph, so a FaceScore arm cannot be run on this data. This is a **declared deviation** from the
  requested design, not an omission. No proxy, synthetic face or linked image set is substituted, because any such link
  would be fabricated. If FaceScore is to be tested in an ED setting, it needs a dataset that has ED photos with
  acuity labels, and that would be a separate protocol.

## 3. Structural audit, run before the freeze on the training years only

| Finding | Value (train, 2020–2021) | Consequence |
|---|---|---|
| Note templates | 6 templates. Every template except "missing" maps to exactly one ESI level. Weighted purity is 0.991. | `clinical_notes` is **label leakage**. |
| Chief complaints | 28 values, and each maps to exactly one ESI level (weighted purity 1.000). | `chief_complaint` is **label leakage**. |
| ESI distribution | 1.0 / 19.3 / 47.6 / 26.6 / 5.6 % for ESI 1–5 | Prevalence of ESI 1–2 = 20.3 % |
| Missingness | Notes 1.7 %, vitals 6.3 %, labs 30.8 % | Labs are missing at random with respect to ESI (28.7–31.5 % in every class), so missingness carries little signal. |

Because both text fields determine the label exactly, **any text model, CLIP included, is expected to reach
AUC ≈ 1.0 through generator leakage, not through clinical understanding.** The design therefore separates:
- the **valid primary model**, which uses no text;
- a **CLIP leakage arm**, whose hypothesis is stated in advance.

## 4. Hypotheses

Significance level: **α = 0.0001 (0.01 %), one-sided**, as requested.

**H1 is the only confirmatory hypothesis**, so no multiplicity adjustment is needed. Everything else is descriptive and
reported with 95 % CIs. This revision (v2) followed the Ergo-1.0 methodology review, kept in `REVIEW_ergo_v1.md`.

- **H1, primary (structured physiology).** A gradient-boosted model on vital signs, laboratory values, age, sex
  and missingness indicators, with no free text, site or country, separates ESI 1–2 from ESI 3–5 in the locked
  2023 test set with AUC > 0.80.
  - H0: AUC ≤ 0.80.
  - H1: AUC > 0.80.
  - Test: one-sided DeLong z-test against 0.80, which assumes independent encounters (see section 8). H1 is
    accepted if p < 0.0001, which is equivalent to the one-sided 99.99 % lower confidence bound exceeding 0.80.
- **H2, CLIP text arm (descriptive leakage demonstration, no test).**
  - Model: a logistic probe on frozen CLIP text embeddings of `chief_complaint` + `clinical_notes`.
  - Expectation: AUC ≈ 1.0.
  - Reporting: test AUC with a 95 % stratified-bootstrap percentile CI. DeLong is not used, because its variance
    collapses at AUC = 1.
  - Interpretation: an AUC near 1 shows that the label can be recovered from the text. It does not prove the
    mechanism, and a lower AUC would not prove the absence of leakage. Text is excluded from M1 **on the strength
    of the section 3 audit**, whatever H2 shows.
- **H3, exploratory: does CLIP text add to physiology?**
  - Comparison: the same learner, LightGBM with the M1 settings, fitted on the M1 features with and without the CLIP block (M3 against M1).
  - Reporting: paired DeLong ΔAUC with a 95 % CI.
  - Wording: an improvement is the expected leakage. A CI that includes 0 is stated as "no detected improvement", not as
    equivalence.
- **H4, exploratory: Ergo-1.0 zero-shot from structured data alone** (the protocol is in the appendix).

Power for H1: the test set has about 4,422 positive and 17,359 negative cases (from the training prevalence), and
z(1−α) = 3.719. Under the Hanley–McNeil approximation, power is:

| True AUC | Prevalence 15 % | Prevalence 20.3 % (train) | Prevalence 25 % |
|---|---|---|---|
| 0.81 | 0.05 | 0.09 | 0.13 |
| 0.82 | 0.67 | 0.86 | 0.94 |
| 0.83 | 0.996 | > 0.999 | > 0.999 |

A true AUC between 0.80 and 0.82 is likely to be missed, and is reported as inconclusive.

## 5. Models, fitted on train, with all tuning and calibration on the 2022 validation year

| ID | Inputs | Learner |
|---|---|---|
| M1 (H1) | 7 vitals, 11 labs, age, sex, one missingness indicator per block (vitals, labs). No site, country, `patient_id`, text or timestamp. | LightGBM binary: up to 2,000 rounds, early stopping (50 rounds) on val log-loss, learning rate 0.05, 31 leaves, `min_child_samples` 50, seed 0 |
| M1-LR | Same inputs, median-imputed on train and standardised | L2 logistic regression, C chosen on val from {0.01, 0.1, 1}. A transparent reference |
| M1-5 | M1 inputs | LightGBM multiclass, 5 classes, same settings. Predicted ESI = argmax of the class probabilities. Used for the 5-class endpoints. |
| M2 (H2) | CLIP text tower (`openai/clip-vit-base-patch16`, 512-d, L2-normalised; the same CLIP family as the facescore-wiki work) applied to `"{chief_complaint}. {clinical_notes}"`. A missing note becomes the empty string. | L2 logistic regression, C chosen on val |
| M3 (H3) | M1 features + the 512 CLIP dimensions | LightGBM with the M1 settings |
| C-shuf | M1 pipeline refit on train with shuffled labels | Scored on **val only**. It must give a val AUC of 0.45–0.55 (pipeline check). |
| C-miss | Missingness indicators + site, one-hot | Logistic regression, scored on val and test. Descriptive process-leakage control. |

- **Calibration:** Platt scaling on val for each binary model, then frozen.
- **Operating threshold:** chosen on val as the highest threshold that gives **sensitivity ≥ 0.90** for ESI 1–2.
  It is frozen before the test set is opened.
- **Uncertainty methods:**
  - Bootstrap: 2,000 resamples, stratified by outcome, seed 1.
  - Confirmatory bounds: normal-bootstrap θ̂ ± 3.719·SE_boot.
  - Descriptive 95 % CIs: percentile.

## 6. Success criteria: binary ESI 1–2, M1 on test at the frozen threshold

**Confirmatory gates.** Pilot success means that all three are met. They form an intersection–union test, each at
one-sided α = 0.0001, and success is a single conjunctive claim:

| Gate | Target | Decision rule |
|---|---|---|
| G1 AUC (H1) | > 0.80 | DeLong one-sided 99.99 % lower bound > 0.80 |
| G2 Sensitivity, ESI 1–2 (= 1 − under-triage) | ≥ 0.85 | Wilson one-sided 99.99 % lower bound ≥ 0.85 |
| G3 Specificity (= 1 − over-triage) | ≥ 0.70 | Wilson one-sided 99.99 % lower bound ≥ 0.70 |

Power of G2 at the design point of 0.90 with about 4,422 positives: the lower bound is about 0.883, so power is close to 1.
The power of G3 depends on the unknown specificity at the frozen threshold, so it is not claimed.

**Descriptive targets.** Each is reported as a point estimate with a 95 % CI and flagged "met" if the point estimate reaches
the target. None is a gate.

| Metric | Target |
|---|---|
| Observed-test PPV | ≥ 0.40 |
| Observed-test NPV | ≥ 0.95 |
| PPV standardised to 20 % prevalence | Reported only |
| F1 | ≥ 0.55 |
| Balanced accuracy | ≥ 0.78 |
| MCC | ≥ 0.45 |
| Brier score | ≤ 0.12 |
| Calibration slope (logistic recalibration of logit p on test) | Inside [0.8, 1.2] |
| Calibration intercept (calibration-in-the-large, log-odds scale, slope fixed at 1) | Within ±0.10 |
| Sensitivity for ESI 1 alone (n ≈ 218, too few for a gate) | ≥ 0.90 |
| Under-triage of ESI 1 to ESI ≥ 3 | Count reported |
| 5-class macro one-vs-rest AUC (M1-5) | > 0.80 |
| Quadratic-weighted κ (M1-5) | ≥ 0.60 |

The 2×2 matrix (TP, FP, FN, TN) and the 5×5 matrix (from M1-5) are always reported.

## 7. Bias and fairness (descriptive)

- **Subgroups:**
  - sex;
  - age < 65 / ≥ 65;
  - country;
  - site;
  - labs present or missing.
- **Per subgroup:** AUC, sensitivity, specificity, PPV and calibration-in-the-large, at the single frozen threshold.
- **Size rule:** a subgroup must have at least 100 positives and 100 negatives, or its metrics are marked "n too small".
- **Gaps:** every pairwise gap is reported. The flag is a best-minus-worst gap > 0.05 in AUC or sensitivity.
- **Simultaneous coverage:** 95 % coverage over each family's gaps uses the bootstrap max-statistic.
- **Transportability (exploratory):** M1 is refit on DK and TR train (2020–2021). Early stopping, calibration and the
  threshold use DK and TR 2022 only. The frozen pipeline is then scored on LV 2023, with no LV-based tuning.
- **Known biases, stated in advance:**
  - Synthetic, ESI-conditional generation, so M1 also partly measures the generator.
  - Template text leakage (section 3).
  - European sites only.
  - The 2020–2022 COVID period.
  - No ESI inter-rater variability.
  - Simulated selective lab ordering.
- **Missingness:** lab missingness is only weakly associated with ESI in the marginal rates. This does **not** establish MAR,
  so missingness indicators are kept, and C-miss serves as the informative-missingness check.

## 8. Analysis rules

- **Test lock.**
  - The test set is scored once, after this file and `split_lock.json` are committed.
  - The script checks the data and split hashes before it reads any test label.
  - Every model, calibration and threshold is serialised and hashed before the test set is scored.
- **Pipeline checks run on val only.** These are C-shuf and a schema check, so a failed check never opens the test set.
  The test script refuses to run unless `val_checks_passed.json` exists.
- **Independence.**
  - The generator is assumed to produce independent encounters. `patient_id` is not a person (section 2).
  - Sensitivity analysis: the H1 AUC is also reported with a site-block bootstrap (6 clusters, descriptive only, read with
    small-cluster caution).
- **No changes after unlocking.** No feature, hyper-parameter or threshold is changed after the test set is opened.
  Any later analysis is labelled post hoc.
- **Reproducibility.** Seeds are fixed, and package versions are logged.

## 9. Interpretation limits

The data are synthetic and label-conditional. A positive H1 shows that the pipeline works and that the
generator's physiology is learnable. It does **not** show clinical triage accuracy. Real-world validation, for example on
MIMIC-IV-ED, would be needed before any clinical claim.

## 10. Deliverables

The deliverables are `results.json` and `REPORT.md`, holding:
- every metric with its CI;
- the confusion matrices;
- the subgroup table;
- the controls;
- the Ergo zero-shot arm;
- a criterion-by-criterion verdict.

## 11. Citation

Laitinen-Fredriksson Lundström-Imanov G.O.Y., Dulger S.B. FedMML Emergency Department Triage Dataset (2024),
Hugging Face, doi:10.57967/hf/7825, CC BY 4.0.

## Appendix A: H4, the Ergo-1.0 zero-shot arm

- Sample: a stratified random sample of test encounters, 120 per ESI level (600 in total), with seed 20261209.
  Estimates are weighted back to the test ESI distribution (weight = test proportion / sample proportion). The variance
  comes from a stratified bootstrap.
- Model and settings: `global.amazon.ergo-1.0` called from eu-north-1 through Converse, with reasoning effort `low`,
  `maxTokens` 8192 (the model's minimum) and no temperature override.
- Prompt: "You are an emergency triage nurse. Using only these measurements, assign an Emergency Severity Index
  level from 1 (most urgent) to 5. Reply with one digit only." This is followed by `name: value` lines for age, sex,
  the 7 vitals and the 11 labs, with missing values written as "not measured".
  - No chief complaint and no note are included, because both leak the label.
- Parsing: the first digit from 1 to 5 in the reply. An empty or invalid reply is retried once; if it fails again it
  is recorded as invalid, counted as ESI 3 and reported separately.
- Cost stop: the run stops when the estimated spend reaches USD 3. The achieved n is reported.
- Outputs, all descriptive: binary sensitivity and specificity for ESI 1–2, and quadratic-weighted κ, each with a 95 % CI.

---
*Freeze line: amendments go below this line, each dated.*

### Amendment A1 (2026-12-09, test set still unopened)

**What happened.** C-shuf was fitted on one shuffled copy of the train labels (seed 0). It gave a val AUC of 0.435,
outside the pre-set range of 0.45–0.55. Under section 8 the run stopped, and no test label was read.

**Diagnosis.** On val, M1 and M2 reach AUC ≥ 0.999, so the features are almost deterministic for the label. A model
fitted to shuffled labels is then a random function of highly informative features. Its AUC on real labels can
therefore fall far from 0.5 in either direction, with a spread much wider than the DeLong standard error, which is
about 0.005. One shuffle does not test the pipeline.

**Change.** C-shuf is repeated with 20 permutations of the train labels (seeds 0–19), using the identical pipeline.
The check passes if the **mean** val AUC lies in [0.45, 0.55]. The full distribution and the seed-0 value of 0.435 are
reported. Nothing else changes: models, features, thresholds and the test lock are as frozen in v2.

### Amendment A2 (2026-12-09, after the test set was scored; affects only exploratory H4)

**What happened.** Run 1 of H4 used 8 parallel workers. 458 of the 600 calls failed with Bedrock
`ThrottlingException` (rate limit) on the new account, both attempts each. These failures cluster in the strata
that were processed later, ESI 2–5. Appendix A counts an invalid reply as ESI 3, so run 1 measures the rate limit,
not the model. Run 1 is kept unchanged as `results_ergo_run1_throttled.json` and `ergo_predictions_run1.csv`.

**Change.** Only the 458 throttled encounters are re-scored. The sample, prompt, model, settings, parsing rule and cap
are identical. The calls run one at a time with exponential backoff (up to 8 attempts; a ThrottlingException is not
counted as an invalid reply). The 142 valid answers from run 1 are kept. Any encounter that still has no valid
reply is counted as ESI 3, as before, and is reported.

**Status.** H4 remains descriptive. This is a technical re-run of an infrastructure failure. No prompt or settings
were changed after any H4 output was seen.
