# Exploratory analysis E1: what does the frozen-CLIP signal capture?

Written 2026-12-09, before any of the analyses below were run. Exploratory and hypothesis-generating;
it does not change the pre-registered replication (PLAN.md) or its sealed test.

## Why
In the pilot check years (2010-11, 380 deaths) a linear Cox model on frozen CLIP ViT-B/16 image features
(PCA 64, ridge 1, fitted on photos up to 2009) gave HR 1.65 per SD (z 4.7) beyond age and sex. That is much
stronger than the fine-tuned paper recipe (z 1.96) and frozen DINOv2 (z -0.33). Is this signal biological
(e.g. looking older or less healthy than one's age), or does it come from things a picture reveals
that are not about the face: occupation, country, fame, photo era and style?

## Data boundary (hard rule)
- Only the training years: `split == "train"` (photo year up to 2011; 18,916 people, 6,174 deaths).
  The script filters on this at load and asserts that no test row remains. Test-year rows, their
  embeddings and their outcomes are never read.
- The pilot check years (2010-11) are inside this set and were already seen once. This is a further
  reason why everything here is exploratory.

## Covariates
- Base model, used everywhere: age restricted cubic spline (knots at the 5/35/65/95th percentiles),
  sex, sex missing, and a photo-year restricted cubic spline (same knot rule). Photo year is added
  because the training years span 1940-2011 and the era of the photo is a strong confounder there.
- Confounder set C (all fixed before the outcome):
  - occupation group from Wikidata P106. Each person gets one of 12 groups by a fixed keyword mapping,
    first match in this order: military; athlete; politician/government; religious; actor/entertainer;
    musician; visual artist; writer/journalist; academic/scientist/physician; business/law; other;
    missing.
  - citizenship region from P27: 9 regions by a fixed country mapping, plus missing.
  - log1p(Wikidata sitelinks). Fetched in 2026, so partly post-outcome, as already disclosed.
  - greyscale photo flag.
- Occupation and country were fetched once by SPARQL on 2026-12-09 and frozen in
  `explore/wd_covars.json`.

## Analyses
A. **CLIP signal in the training years.** Out-of-fold CLIP score from 5-fold CV, repeated 5 times with
   the folds stratified by event. Within each fold, PCA 64 and ridge-1 Cox (as in
   evaluate_temporal.emb_scores) are fitted on the training folds. The out-of-fold score is averaged
   over repeats. Report HR per SD of that score in the base model. DINOv2 and frozen EfficientNet are
   done the same way, as comparators.
B. **Confounding.** Refit A's model with the base plus set C, and also with each part of C alone.
   Report the attenuation of log HR. Descriptive check: how well CLIP predicts the occupation group
   (5-fold multinomial logistic regression, balanced accuracy).
C. **Zero-shot probes.** Image features are projected into CLIP's joint space with the model's own
   projection head, and the 14 prompt pairs are fixed in `explore/probes.py` before running. Each
   probe score is the cosine with the positive prompt minus the cosine with the negative prompt. No
   fitting, so no CV is needed. Report HR per SD in the base model and in the base model plus C, with
   Holm correction across the 14 probes.
   - Probes grouped as "biological": sick vs healthy, looks older vs younger than their age, tired vs
     rested, smoker, overweight, wrinkled, grey hair, pale skin.
   - Probes grouped as "context": black-and-white, studio portrait, athlete, soldier in uniform,
     politician in a suit, smiling.
D. **Apparent-age gap.** Ridge regression of age on CLIP features, out of fold (5-fold, alpha by inner
   CV). The gap is predicted minus actual age, residualised on the age spline to remove regression to
   the mean. Report HR per SD of the gap in the base model and in the base model plus C.

## Reading rule (fixed now)
- The CLIP signal is "plausibly not explained by the measured confounders" if, after adjusting for C,
  it keeps at least 50% of its log HR and has z ≥ 3.
- It is "largely confounding" if it keeps less than 50%.
- Either way the result is exploratory. Confirmation can only come from the sealed 2012-15 test.
  Any new score (for example the apparent-age gap or the C-adjusted CLIP model) may be added to the
  test only as a secondary analysis. That would be declared in a PLAN.md amendment and reviewed
  before the freeze, never after.

## Not done
No tuning of the fine-tuned network, no prompt search beyond the 14 fixed pairs, no look at test
years.

---------------------------------------------------------------------------------------------------
## Amendment E1a: the reviewer's required changes (2026-12-09, before anything was run)

These rules replace the sections above wherever the two disagree.

1. **Population.** The primary exploratory set is training-split photos from 2005-2011, censored
   administratively at 10 years after time zero. This matches the narrow window where the finding came
   from and the test's follow-up of up to 9 years. The full 1940-2011 set is secondary only. There, the
   Cox models are stratified by photo decade (a separate baseline hazard per era) instead of using a
   photo-year spline. In the primary set the base model keeps the photo-year spline.
2. **First stage.**
   - Each embedding score comes from a Cox model with the base covariates (unpenalised) plus PCA-64 of
     the embedding, with ridge 1 on the components only.
   - The score is the components' contribution to that model. It is fitted out of fold, inside the
     evaluation set: 5-fold, repeated 5 times, stratified by event. Each fold's score is z-scored before
     averaging over the repeats.
   - Variant: set C is also in the first stage, unpenalised. Both versions are reported.
   - Second-stage standard errors ignore the uncertainty from the first stage.
3. **Primary estimand.** The share of the CLIP log HR retained after full adjustment for C:
   log HR(score | base + C) / log HR(score | base), using the base-only first-stage score, on the
   primary set.
   - 95% CI from 1,000 bootstraps of the second stage only, stated as such.
   - Reading rule: "not explained by the measured confounders" if the lower CI bound is ≥ 0.5; "largely
     confounding" if the upper CI bound is < 0.5; otherwise inconclusive.
   - C is reported both with and without sitelinks, which are post-outcome.
   - Everything else is descriptive and is reported whatever it shows.
4. **Probes.** Expected sign, declared now: every "biological" probe has HR > 1. The context probes
   have no expected sign. Read effect sizes; Holm is still reported. This exploration was prompted by
   one surprising result among three embeddings, so CLIP's HR in the check years is subject to the
   winner's curse.
   - The frozen-CLIP baseline in the sealed test stays exactly as pre-registered (PCA-64, ridge 1, Cox
     on components only, fitted on photos up to 2011). Nothing learned here changes it.
5. **Age gap.**
   - The age regressor is trained only on colour photos with age 10-95.
   - The gap is residualised on the age spline and the photo-year spline.
   - Results are also reported with |gap| > 15 years excluded. Archival photos can make a person look
     much younger, which could create a "looks younger, higher risk" effect that is not biological.
6. **Write-up.** Name the photo-availability pathway: whether a person's Wikipedia image is recent or
   archival is itself selected, through activity, health and news timing. CLIP is text-supervised, so a
   large share explained by C would not be surprising.

## Clarification E1b (before running)
- The secondary all-years set uses the same 10-year administrative censoring as the primary set.
- Primary set size: 12,047 people, 857 deaths within 10 years. That is fewer than the reviewer's
  estimate of about 1,200, because of the censoring.
- The Cox fitter for this exploration adds two things to the evaluation fitter: a separate ridge penalty
  per coefficient, and strata. It was checked against the evaluation fitter before use.

---------------------------------------------------------------------------------------------------
## E1c: robustness checks required by the reviewer after E1 (written before running them)

E1 found a CLIP out-of-fold score with HR 1.58 per SD, keeping a 0.95 share after adjustment for set C.
The reviewer rated this valid as an exploratory computation, but listed five possible artefacts. The
label "not explained by measured confounders" is withheld until these checks are done.
Primary set throughout; the E1 CLIP score is recomputed exactly (same folds and seeds).

1. **Post-death image selection.** The images were harvested around 2015 (wiki.mat is dated
   2016-01-16). For people who had already died, editors could have chosen the infobox photo knowing
   about the death.
   - (a) Pre-harvest: follow-up censored at 2016-01-01 (594 deaths).
   - (b) Post-harvest landmark: people alive on 2016-01-01, followed to 2025-01-01 (11,453 people,
     712 deaths). Age is taken at the landmark.
   - (b) is analysed with the E1 score and with a score refitted out of fold inside the landmark set
     only, so the score model never sees a death from before the harvest. DINOv2 is done the same way
     for comparison.
   - **Rule:** the signal is an artefact of image selection if the post-harvest 95% CI includes 1, or
     the post-harvest log HR is less than half the pre-harvest log HR. It is robust to it if the lower
     CI is above 1 and the post-harvest log HR is at least half the pre-harvest log HR.
2. **Leftover age.** The second stage is refitted with a 7-knot age spline, age × sex, and a 4-knot
   spline of CLIP-predicted age (out of fold, from E1 D). Each is shown with and without set C.
3. **Misrecorded age.**
   - Exclude people CLIP judges more than 10 years older than their recorded age (gap > +10).
   - Exclude birth dates of 01-01 (44 people), as a stand-in for dates known only to the year.
4. **Coarse confounders.**
   - Within-occupation HRs for athletes, actors, musicians and politicians.
   - Adjustment for CLIP-predicted occupation probabilities (out of fold, multinomial). This is a
     strong-adjustment bound: it over-adjusts, so the result is reported as a range together with E1.
5. **Face vs context.** CLIP embeddings of oval-masked faces (everything outside the central oval set
   to grey; examples in mask_examples.png).
   - Repeat E1 A/B, plus check 1(b), with the masked embedding.
   - **Rule:** "mainly context" if the masked log HR is less than half the unmasked log HR; "mainly the
     face" if it is at least half.

Until all five checks are done the wording is the reviewer's: exploratory; image selection after death
and background context not yet excluded.

## E1d: lag-matched check of image selection (descriptive, the reviewer's audit item b; written before running)

The comparison is within the same band of time since the photo: 4-10 years after time zero. Every
group starts at a landmark 4 years after time zero and is followed for 6 years.

| Group | Photos | People at risk | Deaths in the band |
|---|---|---|---|
| Pre | 1996-2005 | 1,307 | 166 |
| Post | 2011 | 2,666 | 73 |

- In the pre group, the whole band falls before the 2016 harvest, so editors choosing the photo could
  already know about these deaths.
- In the post group, the whole band falls after the harvest, so the photo was taken and harvested
  while the person was alive.
- The score is refitted out of fold on the two groups together. The first stage uses the base
  covariates plus CLIP PCA-64, as in E1a.
- Reported: the HR per SD in each group, and a score × group interaction. DINOv2 is done the same way
  for comparison.
- No decision rule. The post group has only 73 deaths, so the result is descriptive. The two groups
  also differ in photo era.
