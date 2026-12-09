"""E1c robustness checks (EXPLORE.md). usage: explore_e1c.py wiki_survival.csv flags.csv wd_covars.json emb_dir out.json [masked.npy]  (masked is argv[6])"""
import sys
MASKED = sys.argv[6] if len(sys.argv) > 6 else None; sys.argv = sys.argv[:6]
src = open("/tmp/claude-0/s/530533053280/scratchpad/explore/explore_clip.py").read()
exec(src[:src.index('res = {"horizon_days"')])        # shared definitions only (data, Study, coxfit, mappings)
LM = pd.Timestamp("2016-01-01"); END_DAYS = (pd.Timestamp("2025-01-01") - LM).days
fmt = lambda r: f"HR {r['hr_sd']:.2f} ({r['lo']:.2f}-{r['hi']:.2f}) z {r['z']:+.1f} [n {r['n']}, d {r['deaths']}]"
res = {}

P = Study(d0[d0.photo_year >= 2005], stratify_decade=False)
EMB = {n: load_emb(n, P.d) for n in ["emb_clip", "emb_dino"]}
SC = {n: P.oof(X, False) for n, X in EMB.items()}               # identical to E1 (same folds, seeds)
print("E1 reproduced: CLIP", fmt(P.hr(SC["emb_clip"])), flush=True)
if MASKED:
    Em = np.load(MASKED); pm = open(MASKED + ".paths.txt").read().split("\n"); pos = pd.Series(np.arange(len(pm)), index=pm)
    EMB["emb_clip_masked"] = Em[pos[P.d.path.values].values]; SC["emb_clip_masked"] = P.oof(EMB["emb_clip_masked"], False)

# ---------- 1. harvest landmark ----------
off = (LM - pd.to_datetime((P.d.photo_year + 1).astype(str) + "-01-01")).dt.days.values
pre = P.d.copy(); pre["event"] = ((pre.event == 1) & (pre.duration_days <= off)).astype(int)
pre["duration_days"] = np.minimum(pre.duration_days.values, off)
Spre = Study(pre, stratify_decade=False)
alive = P.d.duration_days.values > off
post = P.d[alive].copy(); post["duration_days"] = post.duration_days.values - off[alive]
post["age"] = post.age.values + (2016 - post.photo_year.values - 0.5)
Spost = Study(post, stratify_decade=False); ia = np.flatnonzero(alive)
res["harvest"] = {}
for n in SC:
    a = Spre.hr(SC[n]); b = Spost.hr(SC[n][ia]); b2 = Spost.hr(Spost.oof(EMB[n][ia], False)); bC = Spost.hr(SC[n][ia], Spost.C)
    ratio = b["log_hr"] / a["log_hr"]; ratio2 = b2["log_hr"] / a["log_hr"]
    verdict = "robust" if (b2["lo"] > 1 and ratio2 >= 0.5) else ("artefact" if (b2["lo"] <= 1 or ratio2 < 0.5) else "between")
    res["harvest"][n] = {"pre": a, "post_E1score": b, "post_refit": b2, "post_E1score_plus_C": bC,
                         "ratio_logHR_post_E1score": ratio, "ratio_logHR_post_refit": ratio2, "verdict": verdict}
    print(f"[1] {n:16s} pre-harvest {fmt(a)}\n    post (E1 score) {fmt(b)} | post refit {fmt(b2)} | post +C {fmt(bC)}"
          f"\n    ratio post/pre logHR {ratio:.2f} (refit {ratio2:.2f}) -> {verdict}", flush=True)

# ---------- 2. leftover age ----------
s = SC["emb_clip"]; Xc = EMB["emb_clip"]
elig = (P.d.greyscale.values == 0) & (P.age >= 10) & (P.age <= 95); predage = np.zeros(len(P.d))
for tr, te in KFold(5, shuffle=True, random_state=0).split(Xc):
    trn = tr[elig[tr]]; predage[te] = RidgeCV(alphas=np.logspace(-1, 4, 11)).fit(Xc[trn], P.age[trn]).predict(Xc[te])
sexv = np.nan_to_num(P.d.gender.values.astype(float), nan=0.5)
A7 = rcs(P.age, np.percentile(P.age, [2.5, 18.33, 34.17, 50, 65.83, 81.67, 97.5]))
AGE_X = np.column_stack([A7, P.age * sexv, rcs(predage, np.percentile(predage, [5, 35, 65, 95]))])
res["age"] = {"base_plus_age_extras": P.hr(s, AGE_X), "base_plus_age_extras_plus_C": P.hr(s, np.column_stack([AGE_X, P.C]))}
res["age"]["share_vs_base"] = res["age"]["base_plus_age_extras_plus_C"]["log_hr"] / P.hr(s)["log_hr"]
print(f"[2] +7-knot age, age×sex, apparent-age spline: {fmt(res['age']['base_plus_age_extras'])} | +C {fmt(res['age']['base_plus_age_extras_plus_C'])}"
      f" | share vs base {res['age']['share_vs_base']:.2f}", flush=True)

# ---------- 3. misrecorded age ----------
gap = predage - P.age
k1 = np.flatnonzero(gap <= 10); k2 = np.flatnonzero(P.d.dob.str[5:].values != "01-01")
res["misdated"] = {"excl_gap_gt10": P.hr(s, None, k1), "excl_gap_gt10_plus_C": P.hr(s, P.C, k1),
                   "excl_dob_0101": P.hr(s, None, k2), "n_excl_gap": int(len(P.d) - len(k1))}
print(f"[3] excl gap>+10 ({res['misdated']['n_excl_gap']} people): {fmt(res['misdated']['excl_gap_gt10'])} | +C "
      f"{fmt(res['misdated']['excl_gap_gt10_plus_C'])} | excl dob 01-01: {fmt(res['misdated']['excl_dob_0101'])}", flush=True)

# ---------- 4. coarse confounders ----------
res["within_occupation"] = {}
for g in ["athlete", "actor", "musician", "politician"]:
    idx = np.flatnonzero(P.d.occ.values == g)
    res["within_occupation"][g] = P.hr(s, np.column_stack([P.parts["region"], P.parts["log_sitelinks"], P.parts["greyscale"]]), idx)
    print(f"[4] within {g:10s} {fmt(res['within_occupation'][g])}", flush=True)
Xp = PCA(64, random_state=0).fit_transform(Xc); yo = P.d.occ.values; classes = sorted(set(yo))
prob = np.zeros((len(yo), len(classes)))
for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Xp, yo):
    m = LogisticRegression(max_iter=3000, class_weight="balanced").fit(Xp[tr], yo[tr]); prob[te] = m.predict_proba(Xp[te])
lp = np.log(np.clip(prob, 1e-6, 1))[:, 1:] - np.log(np.clip(prob[:, :1], 1e-6, 1))   # log-odds vs first class
r4 = P.hr(s, np.column_stack([P.C, lp])); res["occ_prob_bound"] = {**r4, "share_vs_base": r4["log_hr"] / P.hr(s)["log_hr"]}
print(f"[4] +C + CLIP-predicted occupation log-odds (over-adjusting bound): {fmt(r4)} | share {res['occ_prob_bound']['share_vs_base']:.2f}", flush=True)

# ---------- 5. face vs context ----------
if MASKED:
    sm = SC["emb_clip_masked"]; rm = P.adjusted(sm); ru = P.hr(s)
    ratio = rm["base"]["log_hr"] / ru["log_hr"]
    res["masked"] = {**rm, "ratio_logHR_masked_vs_unmasked": ratio, "r_masked_unmasked_scores": float(np.corrcoef(sm, s)[0, 1]),
                     "verdict": "mainly the face" if ratio >= 0.5 else "mainly context"}
    print(f"[5] masked face: base {fmt(rm['base'])} | +C {fmt(rm['base_plus_C'])} | ratio vs unmasked {ratio:.2f} "
          f"| r(scores) {res['masked']['r_masked_unmasked_scores']:.2f} -> {res['masked']['verdict']}", flush=True)
json.dump(res, open(sys.argv[5], "w"), indent=1); print("wrote", sys.argv[5])
