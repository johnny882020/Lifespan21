"""Exploratory analysis E1 + amendment E1a (explore/EXPLORE.md): what does the frozen-CLIP signal capture?
Training split only. usage:
  explore_clip.py wiki_survival.csv sensitivity_flags.csv wd_covars.json emb_dir out.json [n_boot]
"""
import sys, json, re, time
sys.path.insert(0, "/tmp/claude-0/s/530533053280/scratchpad/work")
sys.path.insert(0, "/tmp/claude-0/s/530533053280/scratchpad/explore")
import numpy as np, pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from evaluate_temporal import rcs, zscore
from probes import PROBES

csv, flags_csv, cov_json, emb_dir, out = sys.argv[1:6]
NBOOT = int(sys.argv[6]) if len(sys.argv) > 6 else 1000
HORIZON = 3652.5   # administrative censoring at 10 years after time zero (E1a.1)
T0 = time.time()


# ---------- Cox with per-coefficient ridge and optional strata (Breslow; ties in arbitrary order) ----------
def coxfit(X, t, e, pen=None, strata=None, iters=60, full=False):
    n, p = X.shape
    pen = np.full(p, 1e-4) if pen is None else np.maximum(np.asarray(pen, float), 1e-4)
    strata = np.zeros(n, int) if strata is None else np.asarray(strata)
    groups = []
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s); o = idx[np.argsort(-t[idx], kind="stable")]
        if e[o].sum() > 0:
            groups.append((X[o] - X[o].mean(0), e[o].astype(float)))

    def parts(b):
        ll = -0.5 * (pen * b * b).sum(); g = -pen * b; H = np.diag(pen).astype(float)
        for Xc, es in groups:
            eta = Xc @ b; c = eta.max(); w = np.exp(eta - c); W = np.cumsum(w)
            ll += (es * (eta - c - np.log(W))).sum()
            m = np.cumsum(w[:, None] * Xc, 0) / W[:, None]
            g += (es[:, None] * (Xc - m)).sum(0)
            cj = np.cumsum((es / W)[::-1])[::-1]          # sum over events i >= j of 1/W_i
            H += (Xc * (w * cj)[:, None]).T @ Xc - (m * es[:, None]).T @ m
        return ll, g, H

    b = np.zeros(p); ll, g, H = parts(b)
    for _ in range(iters):
        step = np.linalg.solve(H, g); s = 1.0
        while True:
            ll2, g2, H2 = parts(b + s * step)
            if ll2 >= ll - 1e-10 or s < 1e-6:
                break
            s /= 2
        b = b + s * step; done = abs(ll2 - ll) < 1e-9; ll, g, H = ll2, g2, H2
        if done:
            break
    if full:
        return b, np.sqrt(np.diag(np.linalg.inv(H)))
    return b


def std_cols(B):
    B = B[:, B.std(0) > 1e-8]
    return (B - B.mean(0)) / B.std(0)


# ---------- data ----------
d0 = pd.read_csv(csv)
d0 = d0[d0.split == "train"].reset_index(drop=True)
assert (d0.split == "train").all() and d0.photo_year.max() <= 2011, "test-year rows present"
d0 = d0.merge(pd.read_csv(flags_csv), on="qid", how="left", validate="many_to_one")
cov = json.load(open(cov_json))
assert all(q in cov for q in d0.qid), "covariates missing for some qids"

OCC = [("military", r"soldier|military|army|officer|general|admiral|naval|air force|marine|pilot"),
       ("athlete", r"player|athlete|footballer|cricketer|boxer|wrestler|cyclist|runner|swimmer|skier|racing|driver|"
                   r"jockey|golfer|coach|sport|olymp|rower|tennis|hockey|basketball|baseball|skater|gymnast|fencer|"
                   r"sprinter|jumper|thrower|canoeist|sailor|climber|mountaineer|referee|martial"),
       ("politician", r"politic|diplomat|minister|senator|mayor|governor|judge|civil servant|monarch|president|"
                      r"legislator|statesperson|aristocrat|noble|royal"),
       ("religious", r"priest|bishop|cleric|rabbi|imam|theolog|monk|nun|pastor|missionary|religious|catholic"),
       ("actor", r"actor|actress|comedian|television presenter|model|dancer|film director|presenter|entertainer|"
                 r"film producer|screenwriter|director"),
       ("musician", r"musician|singer|composer|guitarist|pianist|drummer|conductor|rapper|songwriter|violinist|"
                    r"record producer|organist|bassist|disc jockey"),
       ("visual_artist", r"painter|sculptor|photographer|artist|architect|illustrator|designer|cartoonist"),
       ("writer", r"writer|journalist|poet|novelist|author|editor|playwright|translator|essayist|columnist|critic"),
       ("academic", r"scientist|professor|physician|historian|economist|mathematician|physicist|chemist|biologist|"
                    r"engineer|philosopher|researcher|university teacher|academic|surgeon|psychologist|linguist|"
                    r"astronomer|botanist|geologist|sociologist|anthropolog|archaeolog|lecturer|teacher"),
       ("business_law", r"businessperson|entrepreneur|lawyer|banker|executive|manager|industrialist|"
                        r"merchant|investor|accountant|attorney|jurist")]
REG = {"north_america": ["United States of America", "Canada"],
       "uk_ireland": ["United Kingdom", "Ireland", "United Kingdom of Great Britain and Ireland", "Kingdom of Great Britain"],
       "western_europe": ["France", "Germany", "Netherlands", "Belgium", "Switzerland", "Austria", "Luxembourg",
                          "West Germany", "Kingdom of the Netherlands", "German Reich", "Kingdom of Prussia",
                          "Nazi Germany", "Weimar Republic", "Liechtenstein", "Monaco"],
       "southern_europe": ["Italy", "Spain", "Portugal", "Greece", "Malta", "Kingdom of Italy", "Cyprus", "San Marino",
                           "Andorra"],
       "nordic": ["Sweden", "Norway", "Denmark", "Finland", "Iceland"],
       "eastern_europe": ["Poland", "Russia", "Soviet Union", "Czech Republic", "Czechoslovakia", "Hungary", "Romania",
                          "Ukraine", "Bulgaria", "Serbia", "Croatia", "Slovenia", "Slovakia", "Yugoslavia", "Belarus",
                          "Lithuania", "Latvia", "Estonia", "Bosnia and Herzegovina", "North Macedonia", "Albania",
                          "Moldova", "East Germany", "Russian Empire", "Austria-Hungary", "Georgia", "Armenia",
                          "Montenegro", "Kosovo", "Azerbaijan", "Kingdom of Yugoslavia", "Polish People's Republic",
                          "Socialist Federal Republic of Yugoslavia", "Second Polish Republic"],
       "latin_america": ["Brazil", "Argentina", "Mexico", "Chile", "Colombia", "Peru", "Uruguay", "Venezuela", "Cuba",
                         "Ecuador", "Paraguay", "Bolivia", "Costa Rica", "Puerto Rico", "Dominican Republic",
                         "Jamaica", "Trinidad and Tobago", "Panama", "Guatemala", "Honduras", "El Salvador",
                         "Nicaragua", "Haiti"],
       "asia": ["Japan", "India", "People's Republic of China", "China", "South Korea", "Israel", "Turkey", "Iran",
                "Pakistan", "Philippines", "Indonesia", "Thailand", "Malaysia", "Singapore", "Taiwan", "Vietnam",
                "Republic of China", "Bangladesh", "Sri Lanka", "Lebanon", "Iraq", "Saudi Arabia", "Kazakhstan",
                "Uzbekistan", "Hong Kong", "Syria", "Jordan", "Nepal", "Afghanistan", "Mongolia", "North Korea",
                "Egypt", "United Arab Emirates", "Qatar", "Kuwait", "Empire of Japan", "Ottoman Empire",
                "Mandatory Palestine", "Palestine"]}
C2R = {c: r for r, cs in REG.items() for c in cs}


def occ_group(q):
    labels = [l.lower() for _, l in cov[q]["occ"] if l]
    if not labels:
        return "missing"
    for g, pat in OCC:
        if any(re.search(pat, l) for l in labels):
            return g
    return "other"


def region(q):
    cs = [l for _, l in cov[q]["country"] if l]
    if not cs:
        return "missing"
    for c in cs:
        if c in C2R:
            return C2R[c]
    return "other"


d0["occ"] = [occ_group(q) for q in d0.qid]; d0["region"] = [region(q) for q in d0.qid]


def load_emb(name, d):
    E = np.load(f"{emb_dir}/{name}.npy"); paths = open(f"{emb_dir}/{name}.npy.paths.txt").read().split("\n")
    assert len(paths) == len(E)
    pos = pd.Series(np.arange(len(paths)), index=paths)
    return E[pos[d.path.values].values]


class Study:
    """one evaluation set: covariates, 10-year censoring, optional strata"""
    def __init__(self, d, stratify_decade):
        self.d = d.reset_index(drop=True); d = self.d
        t = d.duration_days.values.astype(float)
        self.e = ((d.event.values == 1) & (t <= HORIZON)).astype(int); self.t = np.minimum(t, HORIZON)
        age = d.age.values.astype(float); py = d.photo_year.values.astype(float); sex = d.gender.values.astype(float)
        self.age = age; self.py = py
        ka = np.percentile(age, [5, 35, 65, 95])
        cols = [rcs(age, ka), np.nan_to_num(sex, nan=0.5), np.isnan(sex).astype(float)]
        self.age_basis = rcs(age, ka)
        kp = np.unique(np.percentile(py, [5, 35, 65, 95]))
        self.py_basis = rcs(py, kp) if len(kp) >= 3 else py[:, None]
        if stratify_decade:
            self.strata = (d.photo_year.values // 10).astype(int)
        else:
            self.strata = None; cols.append(self.py_basis)
        self.base = np.column_stack(cols)
        occ = pd.get_dummies(d.occ).drop(columns=["other"]).astype(float).values
        reg = pd.get_dummies(d.region).drop(columns=["north_america"]).astype(float).values
        sl = np.log1p(d.sitelinks.values.astype(float))[:, None]; gr = d.greyscale.values.astype(float)[:, None]
        self.parts = {"occupation": occ, "region": reg, "log_sitelinks": sl, "greyscale": gr}
        self.C = np.column_stack([occ, reg, sl, gr]); self.C_nosl = np.column_stack([occ, reg, gr])

    def hr(self, score, extra=None, idx=None):
        idx = np.arange(len(self.d)) if idx is None else idx
        B = self.base if extra is None else np.column_stack([self.base, extra])
        B = std_cols(B[idx]); st = None if self.strata is None else self.strata[idx]
        b, se = coxfit(np.column_stack([B, zscore(score[idx])]), self.t[idx], self.e[idx], strata=st, full=True)
        return {"hr_sd": float(np.exp(b[-1])), "lo": float(np.exp(b[-1] - 1.96 * se[-1])),
                "hi": float(np.exp(b[-1] + 1.96 * se[-1])), "log_hr": float(b[-1]), "se": float(se[-1]),
                "z": float(b[-1] / se[-1]), "p": float(2 * stats.norm.sf(abs(b[-1] / se[-1]))),
                "n": int(len(idx)), "deaths": int(self.e[idx].sum())}

    def adjusted(self, score):
        r = {"base": self.hr(score), "base_plus_C": self.hr(score, self.C),
             "base_plus_C_no_sitelinks": self.hr(score, self.C_nosl)}
        for k, v in self.parts.items():
            r["base_plus_" + k] = self.hr(score, v)
        r["share_retained"] = r["base_plus_C"]["log_hr"] / r["base"]["log_hr"]
        r["share_retained_no_sitelinks"] = r["base_plus_C_no_sitelinks"]["log_hr"] / r["base"]["log_hr"]
        return r

    def oof(self, X, with_C, reps=5):
        """first stage (E1a.2): Cox on base (+C) unpenalised + PCA-64 with ridge 1 on the components; the score is
        the components' contribution, out of fold, z-scored per fold, averaged over repeats"""
        F = self.base if not with_C else np.column_stack([self.base, self.C])
        S = np.zeros((reps, len(X)))
        for r in range(reps):
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(X, self.e):
                pca = PCA(64, random_state=0).fit(X[tr]); A, At = pca.transform(X[tr]), pca.transform(X[te])
                mu, sd = A.mean(0), A.std(0)
                keep = F[tr].std(0) > 1e-8; fm, fs = F[tr][:, keep].mean(0), F[tr][:, keep].std(0)
                Z = np.column_stack([(F[tr][:, keep] - fm) / fs, (A - mu) / sd])
                pen = np.r_[np.zeros(keep.sum()), np.ones(64)]
                st = None if self.strata is None else self.strata[tr]
                b = coxfit(Z, self.t[tr], self.e[tr], pen=pen, strata=st)
                S[r, te] = zscore(((At - mu) / sd) @ b[keep.sum():])
        return S.mean(0)

    def boot_share(self, score, extra, nboot, seed=0):
        """bootstrap of the second stage only: share = logHR(score | base+extra) / logHR(score | base)"""
        rng = np.random.default_rng(seed); out = []
        for _ in range(nboot):
            idx = rng.integers(0, len(self.d), len(self.d))
            out.append(self.hr(score, extra, idx)["log_hr"] / self.hr(score, None, idx)["log_hr"])
        out = np.array(out)
        return {"lo": float(np.percentile(out, 2.5)), "hi": float(np.percentile(out, 97.5)), "nboot": nboot}


res = {"horizon_days": HORIZON}
fmt = lambda r: f"HR {r['hr_sd']:.2f} ({r['lo']:.2f}-{r['hi']:.2f}) z {r['z']:+.1f}"

# ==================== primary set: photos 2005-2011 ====================
P = Study(d0[d0.photo_year >= 2005], stratify_decade=False)
res["primary_set"] = {"n": int(len(P.d)), "deaths_10y": int(P.e.sum()),
                      "occupation": P.d.occ.value_counts().to_dict(), "region": P.d.region.value_counts().to_dict()}
print(f"PRIMARY 2005-2011: {len(P.d)} people, {P.e.sum()} deaths within 10 y", res["primary_set"]["occupation"], flush=True)

EMB = {n: load_emb(n, P.d) for n in ["emb_clip", "emb_dino", "emb_effb3_v2"]}
res["A_B_primary"] = {}
for name, X in EMB.items():
    for withC in [False, True]:
        key = f"{name}{'_firststage_C' if withC else ''}"
        s = P.oof(X, withC); r = P.adjusted(s); res["A_B_primary"][key] = r
        if name == "emb_clip" and not withC:
            clip_oof = s
        print(f"{key:28s} base {fmt(r['base'])} | +C {fmt(r['base_plus_C'])} | share {r['share_retained']:.2f}"
              f" (no sitelinks {r['share_retained_no_sitelinks']:.2f})  [{time.time() - T0:.0f}s]", flush=True)

# primary estimand with bootstrap CI
pe = res["A_B_primary"]["emb_clip"]
pe["share_ci"] = P.boot_share(clip_oof, P.C, NBOOT)
pe["share_ci_no_sitelinks"] = P.boot_share(clip_oof, P.C_nosl, NBOOT, seed=1)
lo, hi = pe["share_ci"]["lo"], pe["share_ci"]["hi"]
verdict = ("not explained by the measured confounders" if lo >= 0.5 else
           "largely confounding" if hi < 0.5 else "inconclusive")
res["PRIMARY_ESTIMAND"] = {"share_retained": pe["share_retained"], "ci": [lo, hi], "verdict": verdict,
                           "no_sitelinks": [pe["share_retained_no_sitelinks"], pe["share_ci_no_sitelinks"]["lo"],
                                            pe["share_ci_no_sitelinks"]["hi"]]}
print(f"PRIMARY ESTIMAND share retained {pe['share_retained']:.2f} (95% CI {lo:.2f}-{hi:.2f}) -> {verdict}", flush=True)

# descriptive: CLIP -> occupation
Xp = PCA(64, random_state=0).fit_transform(EMB["emb_clip"]); yo = P.d.occ.values; pred = np.empty(len(yo), dtype=object)
for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Xp, yo):
    pred[te] = LogisticRegression(max_iter=3000, class_weight="balanced").fit(Xp[tr], yo[tr]).predict(Xp[te])
res["clip_predicts_occupation"] = {"balanced_acc": float(balanced_accuracy_score(yo, pred)), "chance": 1 / len(set(yo))}
print("CLIP -> occupation", res["clip_predicts_occupation"], flush=True)

# ---------- probes (E1 C / E1a.4) ----------
W = np.load("/tmp/claude-0/s/530533053280/scratchpad/explore/clip_head_W.npy")
T = np.load("/tmp/claude-0/s/530533053280/scratchpad/explore/probe_text.npy")
I = EMB["emb_clip"] @ W.T; I /= np.linalg.norm(I, axis=1, keepdims=True)
res["probes"] = {}
for k, (name, grp, _, _) in enumerate(PROBES):
    s = I @ T[k, 0] - I @ T[k, 1]
    res["probes"][name] = {"group": grp, "expected": "HR>1" if grp == "biological" else "none",
                           "base": P.hr(s), "base_plus_C": P.hr(s, P.C), "r_with_clip_score": float(np.corrcoef(s, clip_oof)[0, 1])}
for key in ["base", "base_plus_C"]:
    ps = np.array([res["probes"][n][key]["p"] for n, *_ in PROBES]); order = np.argsort(ps); run = 0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i])); res["probes"][PROBES[i][0]][key]["p_holm"] = float(run)
for n, *_ in PROBES:
    r = res["probes"][n]
    print(f"probe {n:12s} {r['group']:10s} base {fmt(r['base'])} | +C {fmt(r['base_plus_C'])} p_holm "
          f"{r['base_plus_C']['p_holm']:.2g} | r(clip) {r['r_with_clip_score']:+.2f}", flush=True)

# ---------- apparent-age gap (E1 D / E1a.5) ----------
Xc = EMB["emb_clip"]; elig = (P.d.greyscale.values == 0) & (P.age >= 10) & (P.age <= 95); predage = np.zeros(len(P.d))
for tr, te in KFold(5, shuffle=True, random_state=0).split(Xc):
    trn = tr[elig[tr]]
    predage[te] = RidgeCV(alphas=np.logspace(-1, 4, 11)).fit(Xc[trn], P.age[trn]).predict(Xc[te])
gap = predage - P.age
R = np.column_stack([np.ones(len(P.d)), P.age_basis, P.py_basis])
gap_res = gap - R @ np.linalg.lstsq(R, gap, rcond=None)[0]
small = np.flatnonzero(np.abs(gap) <= 15)
g = {"age_mae_years_eligible": float(np.abs(gap[elig]).mean()), "age_r": float(np.corrcoef(predage, P.age)[0, 1]),
     "excluded_abs_gap_gt15": int(len(P.d) - len(small)), "r_with_clip_score": float(np.corrcoef(gap_res, clip_oof)[0, 1]),
     **P.adjusted(gap_res),
     "abs_gap_le15_base": P.hr(gap_res, None, small), "abs_gap_le15_base_plus_C": P.hr(gap_res, P.C, small)}
res["age_gap"] = g
print(f"age gap: MAE {g['age_mae_years_eligible']:.1f} y r {g['age_r']:.2f} | base {fmt(g['base'])} | +C {fmt(g['base_plus_C'])}"
      f" | |gap|<=15 (drops {g['excluded_abs_gap_gt15']}): base {fmt(g['abs_gap_le15_base'])} +C {fmt(g['abs_gap_le15_base_plus_C'])}",
      flush=True)

# ==================== secondary set: all training years, stratified by photo decade ====================
S2 = Study(d0, stratify_decade=True)
print(f"SECONDARY 1940-2011 (strata = photo decade): {len(S2.d)} people, {S2.e.sum()} deaths within 10 y", flush=True)
res["secondary_all_years"] = {"n": int(len(S2.d)), "deaths_10y": int(S2.e.sum())}
for name in ["emb_clip", "emb_dino", "emb_effb3_v2"]:
    X = load_emb(name, S2.d); s = S2.oof(X, False); r = S2.adjusted(s); res["secondary_all_years"][name] = r
    print(f"{name:28s} base {fmt(r['base'])} | +C {fmt(r['base_plus_C'])} | share {r['share_retained']:.2f}"
          f"  [{time.time() - T0:.0f}s]", flush=True)

json.dump(res, open(out, "w"), indent=1); print("wrote", out)
