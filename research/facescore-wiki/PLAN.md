# FaceScore on Wiki: data, training and statistics plan (v1, for approval)

Goal: train the paper's mortality model on the public Wiki cohort, using the paper's
recipe as closely as the public data allows, and evaluate it with the paper's
Wiki analyses (Supplementary Fig. 8) plus the controls the paper does not report.
Nothing here runs until this plan is approved.

## 0. What "as close as possible to the paper" can and cannot mean

* In the paper, Wiki is an **external validation set only**: the model was trained on
  27,660 Danish emergency-department patients and then applied to Wiki. Those weights
  are not public, so we cannot repeat that exact step.
* What we can repeat exactly is the paper's **training protocol** (split by photo date,
  fixed epoch count with no model selection, 10-member ensemble, same network,
  loss, hyper-parameters and augmentation), applied to Wiki, and the paper's
  **Wiki analyses**.
* So the result answers: "does the paper's recipe learn a mortality signal from faces
  that holds up on later, unseen photos?" It does not reproduce the paper's numbers.

## 1. Data

| Item | Paper | Ours | Action |
|---|---|---|---|
| Source | IMDB-WIKI, wiki subset | same | none |
| Quality filters | one face, face score > 1.0, has name | same | none |
| Person → Wikidata | Wikipedia page id → QID | name + exact birth date (the Wikipedia API rate-limited us) | keep; report the match rate and spot-check 100 matches by hand |
| Censoring date | 1 Jan 2025 | was 1 Nov 2026 | **switch to 1 Jan 2025**: matches the paper and avoids recent deaths Wikidata has not caught up with |
| Exclusions | death before photo; survival > 100 y; image < 150 px | same, plus age 10-100 and birth after 1850 | drop our extra age filter to match the paper; also drop 13 people who would be over 100 with no recorded death |
| Size | 30,726 | 29,354 | report the gap (matching method) |
| Photos per person | not stated | one (earliest) | keep: one row per person means no person can appear in train and test |

Photo dates are year-only (stored as 1 July), so time is uncertain by ±6 months. Horizons
under 1 year are reported but marked unreliable; **1 year is the shortest primary horizon.**

## 2. Split (the paper's design: split by photo date)

The paper trained on photos taken before a cut-off date (62%) and tested on the rest (38%).
Candidate cut-offs on Wiki (censored 1 Jan 2025):

| Train = photos up to | Train n (share) | Train deaths | Test n | Test deaths | 1y / 3y / 5y / 10y test deaths |
|---|---|---|---|---|---|
| 2010 | 16,280 (55%) | 6,106 | 13,074 | 570 | 49 / 152 / 226 / 447 |
| **2011 (proposed)** | **19,005 (65%)** | **6,279** | **10,349** | **397** | **34 / 109 / 161 / 326** |

* **Proposed: train up to 2011, test 2012-2015.** It is the closest to the paper's 62/38 split.
  The cost is fewer test deaths: a 5-year AUC CI of about ±0.04.
* The **test set is locked**: built once with its file hash recorded, and scored once, at the end.
* Inside the training period, a **diagnostic split** (train ≤ 2009, check on 2010-2011) is used
  only for the pilot in section 3. The final models never see a validation set, as in the paper.
* Side effect of splitting by date: every pre-1990 photo (5,633 people, mostly deceased,
  often black-and-white) is in training, and the test set is 2012-2015 only. A
  "this photo looks old" shortcut can therefore help in training but cannot help on the test set.
  The test set measures the face, not the photo era. Section 5 also checks this directly.

## 3. Training

Recipe = paper text (where the paper and the authors' code disagree, the paper wins):

| Setting | Paper text | Authors' code default | We use |
|---|---|---|---|
| Network | EfficientNet-B3, ImageNet weights | same | same |
| Loss | DeepSurv Cox partial likelihood | same | same (Breslow ties) |
| Input | 299 px | 299, square resize | 299, square resize |
| Epochs | 40, fixed | 50 on a 40% subsample per epoch | **40 full epochs, fixed** |
| Optimiser | Adam, lr 5e-4 | Adam, lr 1e-3, wd 1e-4 | Adam lr 5e-4, wd 1e-4 |
| Batch / dropout | 32 / 0.3 | 32 / 0.3 | 32 / 0.3 |
| Augmentation | rotate 0-20°, crop 80-100%, flip, colour jitter 0.2 | same | same |
| Ensemble | 10 random inits, mean of outputs | 10 | **10** |

Stages:

1. **Pilot** (1 model, about 1.2 GPU-hours): train on photos ≤ 2009 and score 2010-2011
   after every epoch. Log training and validation loss and C-index.
   The pilot is used only for the over/under-fitting checks in section 4 and for timing.
   The test years are not touched.
2. **Final ensemble** (10 models, about 12 GPU-hours): train on all photos ≤ 2011 for 40 epochs,
   saving only the last epoch (as the paper does). Seeds 0-9.
3. **Controls** (about 4 GPU-hours):
   * **Shuffled labels**: one model trained with survival times shuffled. Its test C-index must be
     about 0.50; if it is not, there is leakage.
   * **Era arm**: 3 models trained only on photos from 1990-2011 (no old photos), to show how much
     of the signal depends on old-photo images.
4. **Test**: one scoring pass of the ensemble on 2012-2015, then the statistics in section 5.

Total about 17-20 T4 GPU-hours: too long for free Colab sessions, but it fits in one week of
the Kaggle free quota (30 h). Each model saves a checkpoint after every epoch and resumes,
so the 12-hour Kaggle session limit is not a problem. The pilot measures the real timing first.

## 4. Over-fitting, under-fitting and other checks

Decision rules are fixed before the pilot runs:

* **Over-fitting**: validation C-index peaks and then falls by more than 0.02 by epoch 40, while
  training C-index keeps rising. → Declared deviation: the final models use the peak epoch,
  reported side by side with the 40-epoch paper result. Otherwise keep 40.
* **Under-fitting**: training C-index at epoch 40 is not clearly above the age-only baseline
  (+0.03), or the loss is still falling steeply at epoch 40. → Report as a finding; do not tune
  on the test years.
* **Generalisation gap**: training vs test C-index, reported per model.
* **Stability**: spread of test C-index across the 10 seeds (SD); ensemble vs mean single model.
* **Floor**: the fine-tuned ensemble should beat a frozen ImageNet embedding + Cox model trained on
  the same split (cheap, already being computed). If it does not, fine-tuning added nothing.
* **Leakage**: one photo per person; near-duplicate images between train and test, found with
  embedding similarity, are listed and removed before training; shuffled-label control.
* **Reproducibility**: fixed seeds, logged config, package versions, data-file hash, and code commit
  for every run.

## 5. Statistics

Primary endpoint (one, declared now): **added value of the face over age + sex on the test set** =
the difference in Harrell's C-index between the model with the face score and age + sex, and the
model with age + sex alone. The Cox combination is fitted on the training years only.
The result is positive if the 95% bootstrap CI (500 resamples, paired) is above 0.

Paper analyses repeated (Supplementary Fig. 8):

* a-d: cohort description, age/sex distribution, Kaplan-Meier overall.
* e: time-dependent (cumulative/dynamic) AUC from 30 to 1,000 days (under 1 year marked
  unreliable), 500 bootstrap resamples.
* f: age-adjusted: hazard ratio per SD of face score, adjusted for age and sex.
* g: 5-year mortality by face-score quartile within age groups.
* h: Kaplan-Meier upper vs lower half of face score within each age group, log-rank test.
* i: ROC curves at 1-10 years.

Beyond the paper:

* Time-dependent AUC at 1, 3, 5 and 10 years: face only, age + sex, and both together.
* Calibration at 5 years: baseline hazard fitted on the training years, calibration curve and
  IPCW Brier score on test.
* Confusion matrices at 5 years at two pre-set cut-offs: the riskiest 25%, and a threshold set
  on the training years for 80% sensitivity. Report sensitivity, specificity, PPV and NPV.
* Decision-curve analysis at 5 years.
* Subgroups: sex, age band (<40, 40-60, 60+). The test set has few older people (about 1,140 aged
  60+), so these are descriptive, with CIs, and no claims.
* Sensitivity analyses: excluding people over 95 with no recorded death; the era-arm models; the
  2010 cut-off.
* Everything except the primary endpoint is secondary, so no multiple-testing claims are made.

## 6. Order of work after approval

1. Update the dataset build (censoring 1 Jan 2025, paper filters, `split` column), and record its hash.
2. Run the near-duplicate check and the frozen-embedding baseline on the new split (CPU, here).
3. Update the training script (paper epochs, `split` column, per-epoch logging for the pilot,
   shuffled-label option) and a Kaggle notebook.
4. GPU: pilot → review the curves together → ensemble + controls.
5. Test scoring, statistics, write-up.

---

## Amendment 1 (8 Dec 2026, before any real GPU run): independent review

An independent reviewer (senior data scientist role) checked this plan, the dataset and the
training code before the pilot. It found 2 blockers, 9 major and 6 minor findings. What changed:

**Fixed in the code before the pilot**
1. *Network*: the Hugging Face port of EfficientNet-B3 had broken batch-norm settings (momentum 0.99 in
   54 of 78 layers) and different input scaling. Now `timm` `efficientnet_b3.ra2_in1k`, exactly as the
   authors' code (`timm.create_model(..., drop_rate=0.3)` with a new 1-output head).
2. *Stale results*: every checkpoint and output is tagged with a hash of the data and settings; a run
   never resumes or skips because of files from another configuration. Smoke tests get their own prefix.
3. *Loss*: summed over events, as the authors' code (was averaged; that changed the effective weight decay).
4. *Time zero*: photo dates are year-only, so time zero is now 1 January of the year after the photo.
   People who died in the photo year are excluded (before, only half of them were). Dataset now:
   29,259 people, 6,560 deaths; train 18,916 / 6,174 deaths; test 10,343 / 386 deaths.
5. *Pilot curves*: losses on sets of different size are not comparable, so the pilot logs, per epoch:
   face C-index, mean log-likelihood gain per event over a null model (in batches of 32), age-only C,
   C of age + sex + face, and the face hazard ratio per SD adjusted for age and sex (with its z-value).
6. Predictions are also saved at epochs 16 and 20. The authors' code trains 50 epochs on a 40% sample
   each, i.e. 20 passes, while the paper text says 40 epochs. **Epoch 40 stays the primary result**;
   16 and 20 are reported as a sensitivity analysis.
7. Kaggle sessions on this account have no internet. Images come from a public Kaggle copy of
   `wiki_crop`, and every image is checked against our MD5 checksums before training. Weights come from
   a private dataset.

**Statistics (replaces parts of section 5)**
* *Primary test*: in the test years, a Cox model with age (spline) + sex + face score. The face score's
  hazard ratio per SD and its likelihood-ratio test. This is the paper's own age-adjusted analysis
  (Supplementary Fig. 8f).
* *Primary effect size*: the change in Uno's C-index (truncated at 9 years) from adding the face to age + sex,
  estimated with repeated 5-fold cross-validation *inside the test years*, with CIs from 500 bootstrap
  resamples, the cross-validation redone in each one. Weights fitted on the training years are not used,
  because face scores there are in-sample.
* *Horizons*: 1, 3, 5 and 9 years (the shortest test follow-up is about 9 years). Nothing under 1 year.
* Calibration baseline and decision thresholds come from cross-validation inside the test years, or from
  fixed quantiles; never from the training years.
* *Generalisation gap*: compared on similar case mix (training photos from 2005 on), as the face's gain
  over age, not as the raw training C.

**Decision rules for the pilot (replace section 4's)**
* Over-fitting (exact metric, fixed before the pilot): on the check set (2010-2011 photos), the log hazard
  ratio per SD of face score in a Cox model with age, age² and sex (`check_log_hr_sd`, its standard
  error `check_log_hr_sd_se`). Let M(e) be its 3-epoch moving average. If M(40) is at least
  2 × SE(40) below max over e of M(e) → epoch 20 becomes a co-primary result, declared before the test.
  Training-set metrics (`trainsample_*`, `train_gain`) are in-sample and descriptive only.
* Under-fitting: at epoch 40 the check-set face hazard ratio per SD is not above 1 (`check_hr_sd_z` < 2) → report it;
  no tuning on the test years.

**Controls (relabelled)**
* The shuffled-label model checks the *evaluation pipeline* (the split leaves no path for test labels into
  training). Pass: |test C − 0.5| < 0.03.
* The era arm (3 models) is compared with seeds 0-2 of the main ensemble, not with all 10.

**Sensitivity analyses added (CPU, before the test is opened)**
* Greyscale or scanned-looking test photos (about 2% of a sample, with a higher death rate): flagged and
  excluded, as these are likely archival photos with a wrong photo year.
* Fame: number of Wikipedia language editions per person from Wikidata, as an adjustment. Deaths may be
  recorded less often for less famous people. Observed vs expected deaths (life tables) by age and sex.
* Ages under 10 excluded; conflicting Wikidata death dates; deaths recorded on 1 January (year-only
  precision); sex missing as its own category.

**Test-set sealing**: the training script never computes test metrics. The evaluation script refuses to
open the test years until every planned model is present and the settings hash is frozen.

**Fidelity gaps to disclose**: the paper's own photos had the background masked to an oval, while Wiki
crops keep the background. People are matched to Wikidata by name + birth date instead of page id.
Runs are seeded but not bit-for-bit reproducible.

### Amendment 1b (8 Dec 2026, after the reviewer's re-check; still before any real GPU run)
Reviewer verdict on the fixes: go for the pilot. Also changed: the over-fitting metric is defined exactly
(above). The run hash now also covers the training script, the weights file and the pre-resize size.
Kaggle checkpoints are saved as kernel output, so a seed cut off by the 12-hour limit resumes in the
next run. The training gain over a null model is logged on the same scale as the check-set gain.

### Amendment 1c (8 Dec 2026, reviewer's second re-check; still before the pilot)
Verdict: go, after a 2-epoch Kaggle smoke test. Added: the rule plot judges the rules only at epoch 40 and
reports "not evaluable" for missing or non-finite values. The Kaggle runner stops its models at 11.5 hours
so the session's output (with checkpoints) is saved. Sensitivity analyses also exclude ages over 95 at the
photo (11 people up to age 121, likely misdated). The frozen EfficientNet baseline lacks 38 people (8 in test)
who were outside the first dataset's age range; it is re-embedded or reported with its own n.

### Amendment 1d (9 Dec 2026, after pilot v1 epoch 1; before any curve is read)
Pilot v1 (run daebaecfdb) is superseded and its outputs are never used or resumed: at epoch 1, seed 0's
check-set risk scores overflowed half precision (16-bit floats), giving NaN gain and Cox estimates. Changes (reviewer: pass with notes):
* Scoring runs in full 32-bit precision. In training only the backbone runs in 16-bit mixed precision; the output head (pooling,
  dropout, linear) runs in 32-bit. Fidelity gap: the authors trained in 32-bit throughout.
* Each epoch logs, per scored set: the number of non-finite scores (dropped before metrics), the
  risk SD, max |risk|, 1st/99th percentiles and the largest distance from the median in SDs. Training
  logs the number of non-finite loss steps and the GradScaler's loss scale.
* A rank-based twin of the over-fitting metric is logged: the age- and sex-adjusted log HR per SD of the
  normal scores of the face risk. **Pre-declared switch**: if any epoch has a check-set score more than
  10 SD from the median, both pilot rules use the rank-based version instead of the raw one.
* If any check score was non-finite at any epoch, both rules are reported as not evaluable.
* The scale-dependent gain over a null model is descriptive only. A negative held-out gain means an
  over-confident scale, not poor ranking. It never triggers the under-fitting rule, which stays z < 2.
* Ensemble: the primary stays the paper's plain mean of raw outputs. Sensitivity: the mean of per-model
  z-scored outputs, and the mean rank.
* If seed 0 again shows outliers or skipped steps while seed 1 is clean, this is reported as
  seed-specific instability; the recipe is not tuned.

### Amendment 1e (9 Dec 2026, pilot v2 at epoch 10 of 40; before the final ensemble and before any test score exists)
Both pilot seeds give a few extreme scores (35-71 SD from the median) at most epochs, so the outlier
handling is carried through to the test analysis. Pilot rules and the pilot run itself are unchanged.
* **Primary test score**: each of the 10 models' scores is turned into normal scores (rank-based)
  within the scored set, then averaged. The test HR per SD and ΔC use this score.
* **Secondary**: the paper's plain mean of raw outputs, reported alongside (closest to the paper).
  The z-scored mean stays a sensitivity analysis (1d).
* The final ensemble runs as planned whatever the pilot shows; it is not dropped or changed because of a
  weak pilot signal.
* At epoch 40, a flat check signal means the over-fitting rule cannot fire (no peak to fall from). The
  under-fitting rule then reads "no held-out face signal beyond age". That is a valid outcome.
  check_gain and check_c_age_face are hit by the outliers and are descriptive only.
* After the pilot, the images with |z| > 20 in the epoch 16/20/40 prediction files are listed and checked
  for recurrence and image quality (greyscale, tiny, odd crops). Reported as a data-quality finding; the
  recipe is not tuned on it.
* Skipped training steps: later runs count them exactly (the loss scale drops exactly when a step was
  skipped). For pilot v2, the scale fell from 65,536 to 16 in epoch 1, so at least 12 of ~430 steps were skipped there.

### Pilot outcome (9 Dec 2026, pilot v2, run c12c070bb4; recorded before the final ensemble starts)
Pilot (single models trained on photos ≤2009, checked on 2010-11; 380 deaths): the face score's hazard
ratio per SD, adjusted for age and sex (rank-based, as pre-declared), was 1.16 (95% CI 0.99-1.36; z = 1.86)
for seed 0 and z = 1.90 for seed 1. This is below the pre-registered z ≥ 2, so the under-fitting rule
triggered. It is reported as a finding and the recipe was not tuned. The over-fitting rule did not trigger
(3-epoch average at epoch 40 is 1.06 SE below its peak at epoch 13; seed 1: 0.62 SE), so epoch 40 stays
primary. The models memorised the training data heavily: training-sample C was 0.954 vs 0.80 for age
alone, while the check-year C was 0.80-0.82 vs 0.865 for age alone. Held-out gain over a null model was
negative at epoch 40, meaning an over-confident score scale. This is not evidence that no signal exists;
the pre-specified 10-model ensemble, trained on photos ≤2011, is evaluated on the test years as planned.
The two pilot seeds share data and check set, so they are not independent evidence.
Extreme scores were transient: no image had |z| > 20 in the saved epoch 16/20/40 predictions, and at
epoch 40 every |z| ≤ 4. Pilot runs took 2.63 GPU-hours per model; no non-finite score or loss occurred.
The final runs' code differs from the pilot's only by an exact count of skipped training steps (new run
hash). Reviewer: GO.

### Amendment 1f (9 Dec 2026, evaluation script review; before freeze and before the test years are opened)
* **Cox fitting**: lifelines' CoxPHFitter failed to converge or gave wrong estimates on this data (pilot
  seed 0: z 0.15 vs 2.25). Every Cox fit in the evaluation uses the Newton-Raphson fitter of the training
  monitor (Breslow ties), which reproduces the monitor exactly; Wald z² ≈ LR χ². lifelines is used only for
  Kaplan-Meier and log-rank.
* **One-time test, hardened**: every input (prediction files, one run hash per stage, seeds 0-9 at
  epoch 40, embeddings and their row maps, sensitivity flags) is loaded and checked before the test years
  are opened. Secondary analyses record errors instead of stopping the run. An exact re-run of the frozen
  inputs is allowed and every attempt is logged in TEST_OPENED; the inputs are hashed, so a re-run cannot
  change anything.
* **Sensitivity flags** are a side file (`sensitivity_flags.csv`, built by `build_flags.py`, hashed into
  the freeze): greyscale/scanned photo, age < 10, age > 95, conflicting Wikidata death dates, death
  recorded on 1 January, number of Wikidata sitelinks (fame, fetched 9 Dec 2026). Analyses on the
  primary score: each exclusion in turn, and adjustment for log(1 + sitelinks).
* **Deferred, not run before the test**: observed vs expected deaths from life tables by age and sex.
  It describes the cohort's death recording and does not use face scores; if done, it is reported as
  descriptive and was not used for any decision.
* **Generalisation gap** (descriptive): in-sample gain in C from adding the face to age + sex, training
  photos from 2005 on, vs the same quantity in the test years.
* **Disclosures**: minimum test follow-up is 9.0 years, so 5-year status is known for everyone and the
  5-year confusion matrix and decision curve need no censoring weights. In the bootstrap, a resampled
  person can fall in both training and held-out folds (negligible optimism with about 6 parameters); one
  cross-validation repeat per resample adds Monte Carlo noise only. Breslow ties in arbitrary order.

## Amendment 1g: image-harvest landmark, frozen-CLIP confirmation, confounders (2026-12-09, before freeze)

**Why.** Exploration E1 is in `explore/EXPLORE.md`. It used training years only and is
hypothesis-generating. It found that a frozen CLIP image score predicted mortality much more strongly
than the fine-tuned recipe did. The reviewer then pointed out a source of bias that affects the test too.
The IMDB-WIKI images were harvested around 2015 (`wiki.mat` is dated 2016-01-16). For anyone who died
before then, the infobox photo may have been chosen by editors who knew about the death. In the test
years (photos 2012-15), some deaths fall before the harvest.

**Unchanged.** The primary endpoint, its score, its model, its family and its decision rule are exactly
as before. The CLIP result in E1 does not change them. The frozen-embedding baselines keep their
pre-registered specification: PCA-64, ridge 1, Cox on the components only, fitted on photos up to 2011.

**Added (all computed in the one test run):**
1. **One confirmatory CLIP hypothesis, H-CLIP, in its own family (two-sided α = 0.05).**
   - Uses the pre-registered frozen-CLIP baseline, unchanged.
   - Test-year people still alive on 2016-01-01, followed to 2025-01-01, with time and age re-based to the landmark.
   - Reports HR per SD, adjusted for an age spline, sex and sex missing.
   - Gives Wald and LR results, and the number of deaths before and after the harvest.
2. **The 2016-01-01 landmark for every model**, both the primary ensemble and every baseline: unadjusted
   and adjusted for set C. Descriptive.
3. **Set C in the test.** Occupation group (P106) and citizenship region (P27) use the fixed mapping in
   `covars.py`, which is identical to E1. Also log1p(sitelinks) (fetched after the outcome, as already
   disclosed) and greyscale. Covariates were fetched for all 29,259 people on 2026-12-09; they are
   metadata only, with no dates or outcomes. They are hashed into the freeze inventory. The HR adjusted
   for C is reported for every model. Descriptive.
4. **E1-style CLIP and DINOv2 scores**, labelled as secondary, alongside the pre-registered baselines and
   never in their place.
   - The first stage uses age spline, sex, sex missing and photo-year spline, unpenalised, plus PCA-64
     of the embedding with ridge 1 on the components only.
   - It is fitted on training photos 2005-2011 with 10-year censoring.
   - The score is the components' contribution.
5. **Masked-face CLIP baseline.** Same specification as the frozen-CLIP baseline, but on embeddings of
   the central face oval (`explore/embed_masked.py`, which is hashed in the freeze through `--aux`).
   The oval still contains hair, head-wear, glasses and upper clothing. Descriptive.
6. **Lag bands.** HR within 0-3 years and 3-9 years after time zero (the second as a landmark at 3
   years), for every model. Descriptive.
   - In training, the lag-matched check (E1d, 4-10 years after the photo) was inconclusive: CLIP gave
     HR 1.48 before the harvest and 1.06 (0.76-1.48) after it, from only 73 deaths after.

**Reading.**
- H-CLIP is the only new inferential claim.
- If H-CLIP is positive, it would support the hypothesis that a frozen, text-supervised image model
  carries mortality information beyond age and sex, in people photographed and harvested while alive.
- It would not show that the signal is causal or biological, or that it comes from the face alone.
- Everything else under this amendment is descriptive.

**Dry run** on the pilot check years (2010-11, already seen):
- 4,945 people were alive at the landmark, with 251 deaths after and 129 before.
- After the landmark, CLIP gives HR 1.34 (1.05-1.72), the E1-style CLIP 1.32, and the pilot fine-tuned
  ensemble 1.12.

## Amendment 1h: CLIP together with FaceScore (H-COMB) and paper-matched metrics (2026-12-09, before freeze)

**Why.** The question is now whether CLIP and FaceScore *together* predict mortality better than FaceScore
alone, i.e. whether a frozen text-supervised image model adds information to the paper's recipe. The
medRxiv preprint (Heckenbach et al., 2026) also reports metrics we do not yet compute. This amendment
follows the reviewer's conditions on draft 1h (PASS-WITH-CONDITIONS, 2026-12-09); final 1h: reviewer PASS, 2026-12-09.

**Unchanged.** The primary endpoint, H-CLIP, the pre-registered baselines, the 2016 landmark and the set-C
analyses stay exactly as before.

**Families.** Three separate confirmatory families, each two-sided α = 0.05, with no correction across them:
1. the primary endpoint;
2. H-CLIP;
3. H-COMB.

H-CLIP and H-COMB use the same population and the same CLIP score, so their results are positively
dependent. Two positives are not independent confirmations.

Everything else in 1g and 1h is descriptive. Every metric is fixed now. No alternative version is chosen
after the test.

**H-COMB (confirmatory, its own family).**
- **Population:** the H-CLIP landmark population. That is test-year people (photos 2012-15) still alive on
  2016-01-01, followed to 2025-01-01, with time and age re-based to the landmark.
- **Scores.** Both are rank-normal transformed within the population, then z-scored:
  - FS is the primary ensemble score (rank-normal mean of seeds 0-9, epoch 40);
  - CLIP is the pre-registered frozen-CLIP baseline score.
  - H-CLIP itself stays as frozen.
- **Test.** A Cox model with age spline, sex, sex missing and FS, against the same model plus CLIP, compared
  by a likelihood-ratio test (1 df). This is the nested form of "FS and CLIP together beat FS alone": any
  fixed-weight combination of FS and CLIP spans the same space as FS plus CLIP.
- **Reading.**
  - Positive means CLIP adds mortality information beyond age, sex and FaceScore.
  - A null result means inconclusive. It does not mean "no added value": no equivalence margin was set.
  - A positive result alone does not show that CLIP is better than FS.
  - "CLIP outperforms FS" may be stated only if H-COMB is positive **and** the pre-declared paired-bootstrap
    95% CI of log HR(CLIP) − log HR(FS) excludes 0. Each HR is adjusted for age and sex separately, with
    500 resamples.
- **Effect sizes, with no extra test:**
  - HR per SD of each score, adjusted for age and sex;
  - mutually adjusted HRs;
  - the equal-weight score COMB = z(FS_rn + CLIP_rn), with its HR and ΔC against FS. ΔC uses Uno's C
    truncated at 9 years, with the Cox combination fitted by repeated 5-fold CV inside the population,
    as in the primary effect size;
  - the weights from that CV fit.
- **Power (planned, recorded before the test; scripts in `explore/power/`).**
  - **Data:** the pilot check-year landmark set (photos 2010-11, which are training years: n = 4,945,
    251 deaths).
  - **Estimates from it:**
    - corr(CLIP, pilot FS) = 0.665;
    - HR adjusted for age and sex: CLIP 1.40, FS 1.14;
    - mutually adjusted HR: CLIP 1.36, FS 1.06.
  - **Method:** outcomes simulated from a Cox model on resampled check-year score pairs (100 replicates),
    with n = 10,250 and 255 or 300 events.
  - **Expected events:** 386 test deaths in total, known from the dataset build log. No outcome-by-score
    information from the test was used.
  - **Results (power of the H-COMB LR test):**

    | Conditional HR of CLIP (FS 1.05-1.06) | Power, 255 events | Power, 300 events |
    |---|---|---|
    | 1.36 | 0.26 | 0.35 |
    | 1.20 | 0.17 | 0.15 |
    | 1.15 | 0.08 | 0.10 |
    | 1.50 | 0.61 | 0.68 |

  - Monte Carlo SE is about ±0.045. Taken at face value, the check-year mutual-adjustment result
    (z ≈ 1.97 on 251 deaths) implies power near 0.5.
  - **Stated range: power about 0.25-0.5. H-COMB is under-powered, and this is stated before the test.** The 1.36 estimate also comes from the
    years that prompted the hypothesis, so it may be inflated. The pilot FS (2 seeds, trained ≤2009)
    understates the final ensemble.

**Paper-matched metrics (descriptive, every model and COMB).**
- **Age-residual score:**
  - the residual of a linear regression of the score on age, fitted on the evaluation population itself;
  - this is label-free, so it leaks nothing, and it avoids FS's in-sample training-year scores;
  - an age-spline version is reported as a check;
  - Kaplan-Meier curves and median survival by quartile.
- **Top-decile odds ratio:**
  - the top decile against the lower 90% of the age-residual score;
  - death within 1 and 3 years of time zero;
  - unadjusted logistic model, as in the preprint;
  - population: the full test set, with time zero at 1 Jan of photo_year + 1;
  - administrative follow-up is at least 9 years, so nobody is censored before the horizon and the OR is
    exact;
  - the 1-year horizon has few deaths and is flagged as unreliable.
- **AUC by age band** (40-54, 55-69, 70-79, 80+):
  - at 1 and 3 years, in the full test set;
  - cumulative/dynamic AUC with IPCW, with the naive fixed-horizon AUC as in the preprint next to it;
  - bands with fewer than 20 events are flagged.

**Resize (recorded).** The paper text says the segmented face is resized proportionally to 299 px. The
authors' code square-resizes (`transforms.Resize((size, size))`). Their segmented crops were already fitted
proportionally, so the code's square resize changed nothing for them. We match the code (square resize of
`wiki_crop`). This is a paper-text vs code difference, noted in the report.

**Out of scope.** The preprint's signal is short-term (3-30 days) in acutely ill emergency-department
patients. Wiki photos show well people and carry year-only dates. Nothing here is evidence for
emergency-department use. The acute-distress study is a separate plan: `PAIN_PLAN.md`.
