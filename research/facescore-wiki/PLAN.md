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
