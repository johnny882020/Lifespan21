"""FaceScore on Wiki: evaluation for the photo-date split (PLAN.md section 5, Amendments 1, 1d, 1e).

Modes
  dryrun : pilot models, scored on the pilot check years (2010-11). The test years are never read.
           Used to validate the pipeline before the test is opened.
  freeze : record hashes of this script, the data, every prediction file and the settings in
           <out>/eval_freeze.json. Run after the reviewer has passed the script and after all final
           and control runs are in. Refuses if eval_freeze.json or TEST_OPENED already exists.
  test   : the one-time test evaluation. Refuses unless eval_freeze.json matches exactly, all 10 final
           models are present and the test has not been opened before. Writes <out>/TEST_OPENED.

usage: evaluate_temporal.py <mode> --csv wiki_survival.csv --preds DIR --flags sensitivity_flags.csv [--emb name=emb.npy ...]
                            --out DIR [--boot 500] [--repeats 5]
"""
import argparse, glob, hashlib, json, os, re, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from sksurv.metrics import concordance_index_ipcw, cumulative_dynamic_auc, brier_score
from sksurv.util import Surv
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold, StratifiedKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import covars as COV   # Amendment 1g: fixed occupation/region groups

YEAR = 365.25
TAU = 9 * YEAR                       # Uno's C truncation (shortest test follow-up is about 9 years)
HORIZONS = [1, 3, 5, 9]              # years; nothing under 1 year
H5 = 5 * YEAR
AGE_BANDS = [(0, 40), (40, 60), (60, 200)]
N_FINAL = 10
HARVEST = pd.Timestamp("2016-01-01")   # Amendment 1g: IMDB-WIKI images harvested about 2015 (wiki.mat dated 2016-01-16)


# ---------------------------------------------------------------- small numerics
def cox_fit(X, t, e, ridge=1e-4, iters=50, full=False):
    """Newton-Raphson Cox (Breslow ties) with step halving; returns beta (X used as given: centring only
    shifts the baseline), or (beta, se, loglik) with full=True. Same fitter as the training monitor."""
    order = np.argsort(-t, kind="stable"); Xs, es = X[order], e[order].astype(float)
    mu = Xs.mean(0); Xc = Xs - mu

    def parts(b):
        eta = Xc @ b; c = eta.max(); w = np.exp(eta - c); W = np.cumsum(w)
        ll = (es * (eta - c - np.log(W))).sum() - 0.5 * ridge * b @ b
        m = np.cumsum(w[:, None] * Xc, 0) / W[:, None]
        g = (es[:, None] * (Xc - m)).sum(0) - ridge * b
        S = np.cumsum(w[:, None, None] * Xc[:, :, None] * Xc[:, None, :], 0) / W[:, None, None]
        H = (es[:, None, None] * (S - m[:, :, None] * m[:, None, :])).sum(0) + ridge * np.eye(len(b))
        return ll, g, H

    b = np.zeros(X.shape[1]); ll, g, H = parts(b)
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
        return b, np.sqrt(np.diag(np.linalg.inv(H))), float(ll + 0.5 * ridge * b @ b)
    return b


def breslow_s(lp_tr, t_tr, e_tr, horizon):
    """baseline survival at `horizon` (Breslow) for linear predictor lp_tr"""
    order = np.argsort(t_tr); t, e, r = t_tr[order], e_tr[order], np.exp(lp_tr[order] - lp_tr.max())
    at_risk = np.cumsum(r[::-1])[::-1]
    h = np.where((e == 1) & (t <= horizon), 1.0 / at_risk, 0.0).sum()
    return np.exp(-h), lp_tr.max()


def rcs(x, knots):
    """restricted cubic spline basis (Harrell), len(knots)-2 non-linear columns plus x"""
    k = np.asarray(knots, float); K = len(k); cols = [x]
    norm = (k[-1] - k[0]) ** 2
    p = lambda u: np.clip(u, 0, None) ** 3
    for j in range(K - 2):
        cols.append((p(x - k[j]) - p(x - k[K - 2]) * (k[K - 1] - k[j]) / (k[K - 1] - k[K - 2])
                     + p(x - k[K - 1]) * (k[K - 2] - k[j]) / (k[K - 1] - k[K - 2])) / norm)
    return np.column_stack(cols)


def normal_scores(x):
    r = stats.rankdata(x, method="average")
    return stats.norm.ppf((r - 0.375) / (len(x) + 0.25))


def zscore(x):
    return (x - x.mean()) / x.std()


def harrell(t, e, r):
    from sksurv.metrics import concordance_index_censored
    return float(concordance_index_censored(e.astype(bool), t, r)[0])


# ---------------------------------------------------------------- the analysis of one face score
class Evaluator:
    def __init__(self, d, boot, repeats, seed=0):
        self.d = d.reset_index(drop=True); self.boot, self.repeats = boot, repeats
        self.t = self.d.duration_days.values.astype(float); self.e = self.d.event.values.astype(int)
        self.age = self.d.age.values.astype(float)
        self.knots = np.percentile(self.age, [5, 35, 65, 95])
        sex = self.d.gender.values.astype(float)
        self.sex_missing = np.isnan(sex).astype(float)
        self.base = np.column_stack([rcs(self.age, self.knots), np.nan_to_num(sex, nan=0.5), self.sex_missing])
        self.base = self.base[:, self.base.std(0) > 0]
        self.y = Surv.from_arrays(self.e.astype(bool), self.t)
        self.seed = seed
        if "occ" in self.d:   # Amendment 1g set C: occupation, region, log1p(sitelinks), greyscale
            occ = pd.get_dummies(self.d.occ).drop(columns=["other"], errors="ignore").astype(float).values
            reg = pd.get_dummies(self.d.region).drop(columns=["north_america"], errors="ignore").astype(float).values
            self.C = np.column_stack([occ, reg, np.log1p(self.d.sitelinks.values.astype(float)), self.d.greyscale.values.astype(float)])

    # primary test: Cox with age spline + sex + face (lifelines, Wald CI, LR test)
    def cox_primary(self, face, idx=None, extra=None):
        idx = np.arange(len(self.d)) if idx is None else idx
        z = zscore(face[idx])
        B = self.base[idx] if extra is None else np.column_stack([self.base[idx], extra[idx]])
        B = B[:, B.std(0) > 1e-8]                                # e.g. sex is constant within a sex subgroup
        B = (B - B.mean(0)) / B.std(0)
        t, e = self.t[idx], self.e[idx]
        _, _, ll0 = cox_fit(B, t, e, ridge=0.0, full=True)
        b1, se1, ll1 = cox_fit(np.column_stack([B, z]), t, e, ridge=0.0, full=True)
        b, se = b1[-1], se1[-1]
        lr = 2 * (ll1 - ll0)
        return {"n": int(len(idx)), "deaths": int(self.e[idx].sum()), "hr_sd": float(np.exp(b)),
                "hr_lo": float(np.exp(b - 1.96 * se)), "hr_hi": float(np.exp(b + 1.96 * se)),
                "z": float(b / se), "lr_chi2": float(lr), "lr_p": float(stats.chi2.sf(lr, 1))}

    # out-of-fold linear predictors of A (age+sex) and B (age+sex+face) for one fold split
    def _oof(self, face, idx, rs):
        Xa = self.base[idx]; Xb = np.column_stack([Xa, zscore(face[idx])])
        lpa, lpb = np.zeros(len(idx)), np.zeros(len(idx))
        for tr, te in KFold(5, shuffle=True, random_state=rs).split(idx):
            ba = cox_fit(Xa[tr], self.t[idx][tr], self.e[idx][tr])
            bb = cox_fit(Xb[tr], self.t[idx][tr], self.e[idx][tr])
            lpa[te], lpb[te] = Xa[te] @ ba, Xb[te] @ bb
        return lpa, lpb

    def _uno(self, idx, lp):
        y = self.y[idx]
        return float(concordance_index_ipcw(y, y, lp, tau=TAU)[0])

    def delta_uno(self, face):
        """primary effect size: change in Uno's C (tau 9 y), repeated 5-fold CV inside the evaluation years,
        CI from bootstrap with the CV redone in each resample"""
        idx = np.arange(len(self.d)); ca, cb = [], []
        for r in range(self.repeats):
            lpa, lpb = self._oof(face, idx, rs=r)
            ca.append(self._uno(idx, lpa)); cb.append(self._uno(idx, lpb))
        est = float(np.mean(cb) - np.mean(ca))
        rng = np.random.default_rng(self.seed); boots = []
        for _ in range(self.boot):
            bi = rng.integers(0, len(idx), len(idx))
            lpa, lpb = self._oof(face, bi, rs=int(rng.integers(1 << 30)))
            boots.append(self._uno(bi, lpb) - self._uno(bi, lpa))
        lo, hi = (np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan))
        return {"uno_c_age_sex": float(np.mean(ca)), "uno_c_age_sex_face": float(np.mean(cb)),
                "delta_uno_c": est, "ci_lo": float(lo), "ci_hi": float(hi), "boot": len(boots),
                "repeats": self.repeats}

    def td_auc(self, face):
        idx = np.arange(len(self.d)); lpa, lpb = self._oof(face, idx, rs=0)
        times = np.array([h * YEAR for h in HORIZONS])
        out = {}
        for name, r in (("face", face), ("age_sex", lpa), ("age_sex_face", lpb)):
            auc, _ = cumulative_dynamic_auc(self.y, self.y, r, times)
            out[name] = {f"{h}y": float(a) for h, a in zip(HORIZONS, auc)}
        return out

    def calibration_5y(self, face):
        """5-year risk from out-of-fold Cox (baseline from the training folds), deciles observed (KM) vs
        predicted, IPCW Brier score for A and B; confusion at the top 25% predicted risk"""
        idx = np.arange(len(self.d)); out = {}
        for name, X in (("age_sex", self.base), ("age_sex_face", np.column_stack([self.base, zscore(face)]))):
            risk = np.zeros(len(idx))
            for tr, te in KFold(5, shuffle=True, random_state=0).split(idx):
                b = cox_fit(X[tr], self.t[tr], self.e[tr]); lp_tr = X[tr] @ b
                s0, ref = breslow_s(lp_tr, self.t[tr], self.e[tr], H5)
                risk[te] = 1 - s0 ** np.exp(X[te] @ b - ref)
            dec = pd.qcut(risk, 10, labels=False, duplicates="drop"); rows = []
            for q in np.unique(dec):
                m = dec == q; km = KaplanMeierFitter().fit(self.t[m], self.e[m])
                rows.append({"decile": int(q), "pred": float(risk[m].mean()),
                             "obs": float(1 - km.survival_function_at_times(H5).iloc[0])})
            _, bs = brier_score(self.y, self.y, 1 - risk, H5)
            out[name] = {"brier_5y": float(bs[0]), "deciles": rows}
            if name == "age_sex_face":
                known = (self.t >= H5) | (self.e == 1)          # 5-year status known
                died = (self.e == 1) & (self.t < H5); flag = risk >= np.quantile(risk, 0.75)
                k = known
                tp = int((flag & died & k).sum()); fp = int((flag & ~died & k).sum())
                fn = int((~flag & died & k).sum()); tn = int((~flag & ~died & k).sum())
                out["confusion_top25_5y"] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                                             "sens": tp / max(tp + fn, 1), "spec": tn / max(tn + fp, 1),
                                             "ppv": tp / max(tp + fp, 1), "npv": tn / max(tn + fn, 1),
                                             "excluded_unknown_status": int((~k).sum())}
                thr = np.array([0.01, 0.02, 0.05, 0.1, 0.2])
                prev = died[k].mean(); n = k.sum(); nb = []
                for p in thr:
                    f = (risk >= p) & k
                    nb.append({"threshold": float(p), "net_benefit": float(((f & died).sum() - (f & ~died).sum() * p / (1 - p)) / n),
                               "treat_all": float(prev - (1 - prev) * p / (1 - p))})
                out["decision_curve_5y"] = nb
        return out

    def age_groups(self, face):
        """paper Supp. Fig. 8g-h: 5-year mortality by face-score quartile within age band; KM halves + log-rank"""
        rows = []
        for lo, hi in AGE_BANDS:
            m = (self.age >= lo) & (self.age < hi)
            if m.sum() < 40 or self.e[m].sum() < 5:
                continue
            f = face[m]; t, e = self.t[m], self.e[m]
            q = pd.qcut(f, 4, labels=False, duplicates="drop")
            mort = {}
            for k in np.unique(q):
                km = KaplanMeierFitter().fit(t[q == k], e[q == k]); mort[f"Q{int(k) + 1}"] = float(1 - km.survival_function_at_times(H5).iloc[0])
            hi_half = f >= np.median(f)
            lr = logrank_test(t[hi_half], t[~hi_half], e[hi_half], e[~hi_half])
            rows.append({"age_band": f"{lo}-{hi if hi < 200 else ''}", "n": int(m.sum()), "deaths": int(e.sum()),
                         "mort5y_by_quartile": mort, "logrank_p_halves": float(lr.p_value)})
        return rows

    def subgroups(self, face):
        out = {}
        g = self.d.gender.values
        for name, m in (("female", g == 0), ("male", g == 1)) + tuple(
                (f"age_{lo}-{hi if hi < 200 else ''}", (self.age >= lo) & (self.age < hi)) for lo, hi in AGE_BANDS):
            if m.sum() >= 100 and self.e[m].sum() >= 10:
                out[name] = self.cox_primary(face, np.flatnonzero(m))
        return out

    # ---------------- Amendment 1g ----------------
    def _hr(self, face, t, e, age, idx, extra=None):
        """HR per SD of face with an age spline (knots from these rows) + sex + sex missing (+ extra), Wald + LR"""
        a = age[idx]; sex = self.d.gender.values.astype(float)[idx]
        B = np.column_stack([rcs(a, np.percentile(a, [5, 35, 65, 95])), np.nan_to_num(sex, nan=0.5), np.isnan(sex).astype(float)])
        if extra is not None:
            B = np.column_stack([B, extra[idx]])
        B = B[:, B.std(0) > 1e-8]; B = (B - B.mean(0)) / B.std(0)
        z = zscore(face[idx]); tt, ee = t[idx], e[idx]
        _, _, ll0 = cox_fit(B, tt, ee, ridge=0.0, full=True)
        b1, se1, ll1 = cox_fit(np.column_stack([B, z]), tt, ee, ridge=0.0, full=True)
        b, se = b1[-1], se1[-1]; lr = 2 * (ll1 - ll0)
        return {"n": int(len(idx)), "deaths": int(ee.sum()), "hr_sd": float(np.exp(b)), "hr_lo": float(np.exp(b - 1.96 * se)),
                "hr_hi": float(np.exp(b + 1.96 * se)), "z": float(b / se), "p": float(2 * stats.norm.sf(abs(b / se))),
                "lr_chi2": float(lr), "lr_p": float(stats.chi2.sf(lr, 1))}

    def _landmark(self, days):
        """people alive `days` (array or scalar) after time zero; time and age re-based there"""
        days = np.broadcast_to(np.asarray(days, float), self.t.shape)
        idx = np.flatnonzero(self.t > days)
        t2 = self.t - days; age2 = self.age + days / YEAR
        return idx, t2, age2

    def harvest_offsets(self):
        tz = pd.to_datetime((self.d.photo_year + 1).astype(str) + "-01-01")
        return np.maximum((HARVEST - tz).dt.days.values.astype(float), 0.0)

    def landmark_harvest(self, face, with_C=False, photo_year_factor=False):
        off = self.harvest_offsets(); idx, t2, age2 = self._landmark(off)
        extra = self.C if with_C else None
        if photo_year_factor:   # descriptive sensitivity: photo year as a factor (time since the photo at the landmark)
            extra = pd.get_dummies(self.d.photo_year.astype(int)).astype(float).values[:, 1:]
        r = self._hr(face, t2, self.e, age2, idx, extra)
        r["deaths_before_harvest"] = int(((self.e == 1) & (self.t <= off)).sum()); r["deaths_after_harvest"] = int(self.e[idx].sum())
        return r

    def lag_bands(self, face):
        """descriptive: HR within 0-3 y and 3-9 y after time zero (the second band as a landmark at 3 y)"""
        b1 = 3 * YEAR; out = {}
        t1 = np.minimum(self.t, b1); e1 = ((self.e == 1) & (self.t <= b1)).astype(int)
        out["0_3y"] = self._hr(face, t1, e1, self.age, np.arange(len(self.t)))
        idx, t2, age2 = self._landmark(b1)
        out["3_9y"] = self._hr(face, t2, self.e, age2, idx)
        return out

    def amendment_1g(self, face):
        r = {"landmark_2016": guarded(self.landmark_harvest, face), "lag_bands": guarded(self.lag_bands, face),
             "landmark_2016_adj_photo_year_factor": guarded(self.landmark_harvest, face, False, True)}
        if hasattr(self, "C"):
            r["adj_C"] = guarded(self._hr, face, self.t, self.e, self.age, np.arange(len(self.t)), self.C)
            r["landmark_2016_adj_C"] = guarded(self.landmark_harvest, face, True)
        return r

    def full(self, face, secondary=True):
        res = {"harrell_c_face": harrell(self.t, self.e, face), "harrell_c_age": harrell(self.t, self.e, self.age),
               "cox": self.cox_primary(face), "delta_uno": self.delta_uno(face)}
        if secondary:
            for k, fn in (("td_auc", self.td_auc), ("calibration_5y", self.calibration_5y),
                          ("age_groups", self.age_groups), ("subgroups", self.subgroups)):
                res[k] = guarded(fn, face)
        return res


def guarded(fn, *a, **kw):
    """secondary analyses must never stop the one-time test run: an error is recorded instead"""
    try:
        return fn(*a, **kw)
    except Exception as ex:
        return {"error": f"{type(ex).__name__}: {ex}"}


# ---------------------------------------------------------------- inputs
PRED_RE = re.compile(r"pred_(?P<stage>[a-z]+)_(?P<mode>[a-z]+)_seed(?P<seed>\d+)_(?P<hash>[0-9a-f]+)_ep(?P<ep>\d+)\.csv$")
FLAG_COLS = ["greyscale", "age_lt10", "age_gt95", "death_conflict", "death_jan1", "sitelinks"]


def pred_files(pred_dir):
    return sorted(f for f in glob.glob(str(Path(pred_dir) / "**" / "pred_*.csv"), recursive=True)
                  if PRED_RE.search(os.path.basename(f)) and not os.path.basename(f).startswith("pred_smoke"))


def load_preds(files):
    """{(stage, epoch): {seed: DataFrame(qid, role, risk)}} and {stage: run hash}; one run hash per stage"""
    fam, hashes = {}, {}
    for f in files:
        m = PRED_RE.search(os.path.basename(f)); st = m["stage"]
        if hashes.setdefault(st, m["hash"]) != m["hash"]:
            raise SystemExit(f"refused: stage {st} has prediction files from two runs ({hashes[st]}, {m['hash']})")
        key, seed = (st, int(m["ep"])), int(m["seed"])
        if seed in fam.get(key, {}):
            raise SystemExit(f"refused: duplicate {key} seed {seed}: {f}")
        fam.setdefault(key, {})[seed] = pd.read_csv(f)
    return fam, hashes


def align(p, rows, role):
    """scores of `rows` (by qid) from prediction frame p restricted to `role`; None if the role is absent"""
    q = p[p.role == role]
    if q.empty:
        return None
    r = rows[["qid"]].merge(q[["qid", "risk"]], on="qid", how="left").risk.values
    if np.isnan(r).any() or not np.isfinite(r).all():
        raise SystemExit(f"refused: {int((~np.isfinite(r)).sum())} missing or non-finite scores for role {role}")
    return r


def ensemble(scores):
    S = np.column_stack([scores[k] for k in sorted(scores)])
    return {"rank_normal_mean": np.column_stack([normal_scores(c) for c in S.T]).mean(1),   # primary (Amendment 1e)
            "raw_mean": S.mean(1),                                                           # paper
            "z_mean": np.column_stack([zscore(c) for c in S.T]).mean(1)}                     # sensitivity (1d)


def emb_scores(emb_path, df, fit_mask, eval_mask, ncomp=64):
    """frozen-embedding baseline: PCA(64) + Cox on face PCs only, fitted on the training years"""
    E = np.load(emb_path); paths = open(emb_path + ".paths.txt").read().split("\n")
    if len(paths) != len(E):
        raise SystemExit(f"refused: {emb_path} has {len(E)} rows but {len(paths)} paths")
    pos = pd.Series(np.arange(len(paths)), index=paths)
    have = df.path.isin(pos.index).values
    rows_fit = np.flatnonzero(fit_mask & have); rows_eval = np.flatnonzero(eval_mask)
    if not have[rows_eval].all():
        raise SystemExit(f"refused: {emb_path}: {int((~have[rows_eval]).sum())} evaluation people have no embedding")
    Xf = E[pos[df.path.values[rows_fit]].values]; Xe = E[pos[df.path.values[rows_eval]].values]
    p = PCA(ncomp, random_state=0).fit(Xf); A, B = p.transform(Xf), p.transform(Xe)
    mu, sd = A.mean(0), A.std(0)
    b = cox_fit((A - mu) / sd, df.duration_days.values[rows_fit].astype(float), df.event.values[rows_fit], ridge=1.0)
    return ((B - mu) / sd) @ b, int(len(rows_fit))


def check_emb(emb_path, df):
    """Amendment 1g condition: every embedding covers exactly the CSV's people, one row per unique path"""
    E = np.load(emb_path, mmap_mode="r"); paths = open(emb_path + ".paths.txt").read().split("\n")
    if len(paths) != len(E):
        raise SystemExit(f"refused: {emb_path} has {len(E)} rows but {len(paths)} paths")
    if len(set(paths)) != len(paths):
        raise SystemExit(f"refused: {emb_path} has duplicate paths")
    if set(paths) != set(df.path):
        raise SystemExit(f"refused: {emb_path} paths differ from the CSV ({len(set(df.path) - set(paths))} missing, "
                         f"{len(set(paths) - set(df.path))} extra)")


def emb_scores_e1(emb_path, df, fit_mask, eval_mask, ncomp=64):
    """Amendment 1g, secondary: E1-style first stage. Fitted on training photos 2005-2011 with 10-year
    administrative censoring: Cox on age spline + sex + sex missing + photo-year spline (unpenalised) and PCA-64 of
    the embedding (ridge 1 on the components only). The score is the components' contribution."""
    E = np.load(emb_path); paths = open(emb_path + ".paths.txt").read().split("\n")
    pos = pd.Series(np.arange(len(paths)), index=paths)
    rows_fit = np.flatnonzero(fit_mask & (df.photo_year.values >= 2005)); rows_eval = np.flatnonzero(eval_mask)
    Xf = E[pos[df.path.values[rows_fit]].values]; Xe = E[pos[df.path.values[rows_eval]].values]
    p = PCA(ncomp, random_state=0).fit(Xf); A, Bm = p.transform(Xf), p.transform(Xe); mu, sd = A.mean(0), A.std(0)
    f = df.iloc[rows_fit]; t = f.duration_days.values.astype(float); e = ((f.event.values == 1) & (t <= 10 * YEAR)).astype(int)
    t = np.minimum(t, 10 * YEAR); age = f.age.values.astype(float); py = f.photo_year.values.astype(float)
    sex = f.gender.values.astype(float)
    F = np.column_stack([rcs(age, np.percentile(age, [5, 35, 65, 95])), np.nan_to_num(sex, nan=0.5), np.isnan(sex).astype(float),
                         rcs(py, np.unique(np.percentile(py, [5, 35, 65, 95])))])
    F = F[:, F.std(0) > 1e-8]; F = (F - F.mean(0)) / F.std(0)
    b = cox_fit_pen(np.column_stack([F, (A - mu) / sd]), t, e, np.r_[np.full(F.shape[1], 1e-4), np.ones(ncomp)])
    return ((Bm - mu) / sd) @ b[F.shape[1]:], int(len(rows_fit))


def cox_fit_pen(X, t, e, pen, iters=60):
    """Newton Cox (Breslow) with a per-coefficient ridge; checked against cox_fit to 1e-8 (exploration E1b)"""
    order = np.argsort(-t, kind="stable"); Xc = X[order] - X[order].mean(0); es = e[order].astype(float)

    def parts(b):
        eta = Xc @ b; c = eta.max(); w = np.exp(eta - c); W = np.cumsum(w)
        ll = (es * (eta - c - np.log(W))).sum() - 0.5 * (pen * b * b).sum()
        m = np.cumsum(w[:, None] * Xc, 0) / W[:, None]; g = (es[:, None] * (Xc - m)).sum(0) - pen * b
        cj = np.cumsum((es / W)[::-1])[::-1]
        H = (Xc * (w * cj)[:, None]).T @ Xc - (m * es[:, None]).T @ m + np.diag(pen)
        return ll, g, H
    b = np.zeros(X.shape[1]); ll, g, H = parts(b)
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
    return b


def c_gain(ev, face):
    """descriptive in-sample gain in Harrell's C from adding the face to age + sex (Cox fitted on the same rows)"""
    Xa = ev.base; Xb = np.column_stack([Xa, zscore(face)])
    ca = harrell(ev.t, ev.e, Xa @ cox_fit(Xa, ev.t, ev.e)); cb = harrell(ev.t, ev.e, Xb @ cox_fit(Xb, ev.t, ev.e))
    return {"c_age_sex": ca, "c_age_sex_face": cb, "gain": cb - ca, "n": len(ev.d), "deaths": int(ev.e.sum())}


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["dryrun", "freeze", "test"])
    ap.add_argument("--csv", required=True); ap.add_argument("--preds", required=True)
    ap.add_argument("--flags", required=True, help="sensitivity_flags.csv from build_flags.py")
    ap.add_argument("--emb", nargs="*", default=[]); ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=500); ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--covars", required=True, help="Amendment 1g: wd_covars.json (Wikidata P106/P27)")
    ap.add_argument("--aux", nargs="*", default=[], help="Amendment 1g: other files hashed into the freeze (e.g. embed_masked.py)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.mode == "freeze":
        if (out / "TEST_OPENED").exists():
            raise SystemExit("refused: the test has been opened; the freeze cannot be changed")
        if (out / "eval_freeze.json").exists():
            raise SystemExit("refused: eval_freeze.json exists and is never overwritten")
    df = pd.read_csv(a.csv)
    flags = pd.read_csv(a.flags)
    df = df.merge(flags, on="qid", how="left", validate="many_to_one")
    if df[FLAG_COLS].isna().any().any():
        raise SystemExit("refused: some people have no sensitivity flags")
    cov = json.load(open(a.covars))
    if not all(q in cov for q in df.qid):
        raise SystemExit("refused: some people have no Wikidata covariates")
    df["occ"] = [COV.occ_group(cov, q) for q in df.qid]; df["region"] = [COV.region(cov, q) for q in df.qid]
    settings = {"boot": a.boot, "repeats": a.repeats, "tau_years": TAU / YEAR, "horizons": HORIZONS,
                "emb": sorted(a.emb)}
    files = pred_files(a.preds)
    inventory = {"script": sha(__file__), "csv": sha(a.csv), "flags": sha(a.flags), "settings": settings,
                 "covars": sha(a.covars), "covars_py": sha(COV.__file__), "aux": {os.path.basename(x): sha(x) for x in a.aux},
                 "preds": {os.path.basename(f): sha(f) for f in files},
                 "emb": {e.split("=", 1)[0]: [sha(e.split("=", 1)[1]), sha(e.split("=", 1)[1] + ".paths.txt")]
                         for e in a.emb}}

    if a.mode == "dryrun":
        eval_mask, fit_mask, role_val, fit_role, main_stage = ((df.pilot_role == "check").values,
                                                               (df.pilot_role == "fit").values, "check", "fit", "pilot")
        if (df.split[eval_mask] != "train").any():
            raise SystemExit("dry run must not touch the test years")
    else:
        eval_mask, fit_mask, role_val, fit_role, main_stage = ((df.split == "test").values,
                                                               (df.split == "train").values, "test", "train", "final")

    # ---- load and check every input before the test years are opened
    if a.mode != "dryrun" and "clip" not in [e.split("=", 1)[0] for e in a.emb]:
        raise SystemExit("refused: H-CLIP (Amendment 1g) needs an embedding named exactly `clip`")
    for e in a.emb:
        check_emb(e.split("=", 1)[1], df)
    fam, hashes = load_preds(files)
    if a.mode != "dryrun":
        have = sorted(fam.get(("final", 40), {}))
        if have != list(range(N_FINAL)):
            raise SystemExit(f"refused: final epoch-40 seeds are {have}, need 0-{N_FINAL - 1}")
        if any(st == "pilot" for st, _ in fam):
            raise SystemExit("refused: pilot prediction files must not be in --preds for freeze/test")
    if a.mode == "freeze":
        (out / "eval_freeze.json").write_text(json.dumps(inventory, indent=1))
        print("frozen:", out / "eval_freeze.json", "| run hashes", hashes); return

    d = df[eval_mask].reset_index(drop=True)
    insample = df[fit_mask & (df.photo_year >= 2005)].reset_index(drop=True)   # generalisation gap, similar case mix
    scores, ins_scores = {}, {}
    for key, seeds in fam.items():
        al = {s: align(p, d, role_val) for s, p in seeds.items()}
        if any(v is None for v in al.values()):
            continue                                       # e.g. a file without evaluation rows
        scores[key] = al
        if key == (main_stage, 40):
            ins_scores = {s: align(p, insample, fit_role) for s, p in seeds.items()}
    if (main_stage, 40) not in scores:
        raise SystemExit(f"refused: no {main_stage} epoch-40 scores for the evaluation rows")
    embs = {}
    for e in a.emb:
        name, path = e.split("=", 1)
        embs[name] = emb_scores(path, df, fit_mask, eval_mask)
        embs[name + "_e1style"] = emb_scores_e1(path, df, fit_mask, eval_mask)

    if a.mode == "test":
        if not (out / "eval_freeze.json").exists():
            raise SystemExit("refused: no eval_freeze.json; run `freeze` after the reviewer has passed the script")
        frozen = json.loads((out / "eval_freeze.json").read_text())
        if frozen != inventory:
            diff = [k for k in inventory if inventory[k] != frozen.get(k)]
            raise SystemExit(f"refused: inputs differ from eval_freeze.json in {diff}")
        log = out / "TEST_OPENED"
        if log.exists():
            print("NOTE: the test years were opened before; this is an exact re-run of the frozen inputs:\n" + log.read_text())
        with open(log, "a") as fh:     # every attempt is logged; inputs are frozen, so a re-run cannot change them
            fh.write(time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()) + "\n")

    # ---- analyses
    print(f"{a.mode}: {len(d)} people, {int(d.event.sum())} deaths in the evaluation years; boot {a.boot}; "
          f"run hashes {hashes}", flush=True)
    ev = Evaluator(d, a.boot, a.repeats)
    res = {"mode": a.mode, "inventory": inventory, "run_hashes": hashes, "n": len(d), "deaths": int(d.event.sum()),
           "min_followup_days": float(d.duration_days[d.event == 0].min()), "models": {}}
    for (stage, ep), seeds in sorted(scores.items()):
        ens = ensemble(seeds)
        primary = stage == main_stage and ep == 40
        key = f"{stage}_ep{ep}"; r = {"seeds": sorted(seeds), "run_hash": hashes[stage]}
        print(f"[{key}] {len(seeds)} models", flush=True)
        r["primary_rank_normal"] = ev.full(ens["rank_normal_mean"], secondary=primary)
        for k in ("raw_mean", "z_mean"):
            r[k] = {"harrell_c_face": harrell(ev.t, ev.e, ens[k]), "cox": ev.cox_primary(ens[k])}
            if primary:
                r[k]["delta_uno"] = guarded(ev.delta_uno, ens[k])
        per = {s: {"harrell_c_face": harrell(ev.t, ev.e, v), "cox": guarded(ev.cox_primary, v)} for s, v in sorted(seeds.items())}
        r["per_model"] = per
        cs = [p["harrell_c_face"] for p in per.values()]
        r["stability"] = {"c_face_mean": float(np.mean(cs)), "c_face_sd": float(np.std(cs, ddof=1)) if len(cs) > 1 else None,
                          "c_face_ensemble": r["primary_rank_normal"]["harrell_c_face"]}
        if primary and len(seeds) >= 3:
            r["first3_rank_normal"] = guarded(ev.cox_primary, ensemble({s: seeds[s] for s in sorted(seeds)[:3]})["rank_normal_mean"])
        if primary:
            f = ens["rank_normal_mean"]; sens = {}
            for name, col in (("excl_age_gt95", "age_gt95"), ("excl_age_lt10", "age_lt10"), ("excl_greyscale", "greyscale"),
                              ("excl_death_conflict", "death_conflict"), ("excl_death_jan1", "death_jan1")):
                keep = np.flatnonzero(d[col].values == 0)
                sens[name] = guarded(ev.cox_primary, f, keep); sens[name]["excluded"] = int(len(d) - len(keep)) if isinstance(sens[name], dict) else None
            sens["adj_fame_log_sitelinks"] = guarded(ev.cox_primary, f, None, np.log1p(d.sitelinks.values.astype(float))[:, None])
            r["sensitivity"] = sens
            r["amendment_1g"] = ev.amendment_1g(f)
            ins = ensemble(ins_scores)["rank_normal_mean"]
            r["generalisation_gap"] = {"in_sample_train_2005on": guarded(c_gain, Evaluator(insample, 0, 1), ins),
                                       "evaluation_years": guarded(c_gain, ev, f)}
        if stage == "shuffled":
            c = r["primary_rank_normal"]["harrell_c_face"]
            r["control_pass"] = bool(abs(c - 0.5) < 0.03)
        res["models"][key] = r
    for name, (s, nfit) in embs.items():
        print(f"[frozen {name}] fitted on {nfit}", flush=True)
        res["models"][f"frozen_{name}"] = {"n_fit": nfit, "primary_rank_normal": ev.full(s, secondary=False),
                                           "amendment_1g": ev.amendment_1g(s)}
    # Amendment 1g: the one confirmatory CLIP hypothesis (its own family, two-sided alpha 0.05): the frozen CLIP
    # baseline exactly as pre-registered, in people alive at the 2016-01-01 harvest, age + sex adjusted
    if "frozen_clip" in res["models"]:
        res["H_CLIP_landmark_2016"] = res["models"]["frozen_clip"]["amendment_1g"]["landmark_2016"]

    (out / f"results_{a.mode}.json").write_text(json.dumps(res, indent=1, default=float))
    print("wrote", out / f"results_{a.mode}.json")
    for k, r in res["models"].items():
        p = r["primary_rank_normal"]; c = p["cox"]; u = p["delta_uno"]
        print(f"{k:22s} C_face {p['harrell_c_face']:.3f} | HR/SD {c['hr_sd']:.2f} ({c['hr_lo']:.2f}-{c['hr_hi']:.2f}) "
              f"z {c['z']:.2f} LR p {c['lr_p']:.3g} | dUnoC {u['delta_uno_c']:+.4f} ({u['ci_lo']:+.4f}, {u['ci_hi']:+.4f})")
        lm = r.get("amendment_1g", {}).get("landmark_2016")
        if isinstance(lm, dict) and "hr_sd" in lm:
            print(f"{'':22s} 1g landmark 2016: HR/SD {lm['hr_sd']:.2f} ({lm['hr_lo']:.2f}-{lm['hr_hi']:.2f}) z {lm['z']:.2f} "
                  f"[{lm['n']} alive, {lm['deaths']} deaths after; {lm['deaths_before_harvest']} before]")
    if "H_CLIP_landmark_2016" in res:
        h = res["H_CLIP_landmark_2016"]
        print("=" * 100 + "\nH-CLIP (confirmatory, Amendment 1g; own family, two-sided alpha 0.05):\n  " +
              (str({k: h[k] for k in ("hr_sd", "hr_lo", "hr_hi", "z", "p", "lr_p", "n", "deaths", "deaths_before_harvest")})
               if "hr_sd" in h else "ERROR: " + str(h)) + "\n" + "=" * 100)


if __name__ == "__main__":
    main()
