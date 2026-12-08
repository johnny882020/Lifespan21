"""Evaluate how much a face adds to survival prediction beyond age, sex and photo year.
usage: evaluate.py <csv> <name=emb.npy> [<name=emb.npy> ...]  -> prints tables, writes results.json
"""
import sys, json
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc
from sksurv.util import Surv

RNG = np.random.default_rng(0)
YEAR = 365.25
HORIZONS = [1, 5, 10, 20]
df = pd.read_csv(sys.argv[1])
embs, cnn = {}, {}
for a in sys.argv[2:]:
    k, v = a.split("=", 1)
    if v.endswith(".csv"):   # out-of-fold risk from the GPU fine-tune (train_hf.py), keyed by qid
        cnn[k] = df[["qid"]].merge(pd.read_csv(v), on="qid", how="left").risk.values
    else:
        embs[k] = np.load(v)
for k, v in embs.items():
    assert len(v) == len(df), (k, v.shape, len(df))

y = Surv.from_arrays(df.event.astype(bool), df.duration_days.astype(float))
age = df.age.values
base = np.c_[age, age ** 2 / 100, df.gender.fillna(0.5).values, df.photo_year.values]
folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(df, df.event))


def oof_risk(make_X, alpha=1.0):
    risk = np.zeros(len(df))
    for tr, te in folds:
        Xtr, Xte = make_X(tr, te)
        sc = StandardScaler().fit(Xtr)
        m = CoxPHSurvivalAnalysis(alpha=alpha).fit(sc.transform(Xtr), y[tr])
        risk[te] = m.predict(sc.transform(Xte))
    return risk


def with_face(E, ncomp=64, extra=None):
    def make(tr, te):
        p = PCA(ncomp, random_state=0).fit(E[tr])
        a, b = p.transform(E[tr]), p.transform(E[te])
        if extra is not None:
            a, b = np.c_[extra[tr], a], np.c_[extra[te], b]
        return a, b
    return make


def plain(X):
    return lambda tr, te: (X[tr], X[te])


def metrics(risk, idx=None):
    idx = np.arange(len(df)) if idx is None else idx
    yy, rr = y[idx], risk[idx]
    c = concordance_index_censored(yy["event"], yy["time"], rr)[0]
    tmax = yy["time"][yy["event"]].max()
    hs = [h for h in HORIZONS if h * YEAR < tmax]
    auc, _ = cumulative_dynamic_auc(y, yy, rr, [h * YEAR for h in hs])
    return c, dict(zip(hs, auc))


def boot_delta(r1, r0, B=200):
    """bootstrap CI of C-index and AUC difference (r1 minus r0)"""
    dc, da = [], {h: [] for h in HORIZONS}
    n = len(df)
    for _ in range(B):
        idx = RNG.integers(0, n, n)
        try:
            c1, a1 = metrics(r1, idx); c0, a0 = metrics(r0, idx)
        except ValueError:
            continue
        dc.append(c1 - c0)
        for h in a1:
            if h in a0:
                da[h].append(a1[h] - a0[h])
    q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if v else None
    return q(dc), {h: q(v) for h, v in da.items() if v}


def confusion(risk, years=5, top=0.25):
    t, e = df.duration_days.values, df.event.values.astype(bool)
    known = (e & (t <= years * YEAR)) | (t > years * YEAR)
    died = e & (t <= years * YEAR)
    thr = np.quantile(risk[known], 1 - top)
    alert = risk >= thr
    k = known
    TP = int((alert & died & k).sum()); FP = int((alert & ~died & k).sum())
    FN = int((~alert & died & k).sum()); TN = int((~alert & ~died & k).sum())
    return dict(TP=TP, FP=FP, FN=FN, TN=TN, sens=TP / (TP + FN), spec=TN / (TN + FP),
                ppv=TP / (TP + FP), npv=TN / (TN + FN), prevalence=(TP + FN) / k.sum(), n=int(k.sum()))


res = {"n": int(len(df)), "deaths": int(df.event.sum()),
       "median_age": float(np.median(age)), "median_followup_y": float(np.median(df.duration_days) / YEAR)}
risks = {}
risks["photo year only"] = oof_risk(plain(df.photo_year.values[:, None]))
risks["age + sex"] = oof_risk(plain(base[:, :3]))
risks["age + sex + photo year (baseline)"] = oof_risk(plain(base))
for k, E in embs.items():
    risks[f"face only [{k}]"] = oof_risk(with_face(E))
    risks[f"baseline + face [{k}]"] = oof_risk(with_face(E, extra=base))

for k, r in cnn.items():
    ok = ~np.isnan(r)
    print(f"{k}: {ok.sum()} of {len(r)} rows have out-of-fold risk")
    risks[f"fine-tuned face [{k}]"] = np.where(ok, r, np.nanmedian(r))
    zr = (r - np.nanmean(r)) / np.nanstd(r)
    risks[f"baseline + fine-tuned face [{k}]"] = oof_risk(plain(np.c_[base, np.where(ok, zr, 0)]))

recent = np.where(df.photo_year.values >= 1990)[0]
rows = []
for name, r in risks.items():
    c, a = metrics(r)
    cr, ar = metrics(r, recent)
    rows.append(dict(model=name, C=c, **{f"AUC_{h}y": a.get(h) for h in HORIZONS},
                     C_post1990=cr, **{f"AUC_{h}y_post1990": ar.get(h) for h in HORIZONS}))
tab = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(res)
print(tab.round(3).to_string(index=False))

b0 = risks["age + sex + photo year (baseline)"]
res["deltas"] = {}
for k in list(embs) + list(cnn):
    key = f"baseline + face [{k}]" if k in embs else f"baseline + fine-tuned face [{k}]"
    ci_c, ci_a = boot_delta(risks[key], b0)
    res["deltas"][k] = {"C_ci": ci_c, "AUC_ci": ci_a}
    print("delta vs baseline", k, "C CI", ci_c, "AUC CI", ci_a)
res["confusion_5y_top25"] = {n: confusion(risks[n]) for n in risks if not n.startswith("photo")}
for n, cm in res["confusion_5y_top25"].items():
    print("5y top25%", n, {k: round(v, 3) if isinstance(v, float) else v for k, v in cm.items()})
res["table"] = tab.to_dict(orient="records")
json.dump(res, open(sys.argv[1].replace(".csv", "_results.json"), "w"), indent=1, default=float)
