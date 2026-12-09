"""Shared data loading, features and metrics for the ED triage pilot (PROTOCOL.md v2)."""
import hashlib, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
DATA_SHA = "94b159291b158728ef789e1ec2aef6b81f1fae19b2bd4970abdc2ab897835e0e"
VITALS = ["systolic_bp", "diastolic_bp", "heart_rate", "respiratory_rate", "temperature", "spo2", "pain_score"]
LABS = ["wbc", "hemoglobin", "platelet_count", "sodium", "potassium", "creatinine", "glucose", "troponin", "bnp", "lactate", "inr"]
FEATS = VITALS + LABS + ["age", "sex_m", "miss_vitals", "miss_labs"]
Z_ALPHA = norm.ppf(1 - 0.0001)  # 3.719, one-sided alpha = 0.0001


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(csv):
    assert sha_file(csv) == DATA_SHA, "data hash mismatch"
    d = pd.read_csv(csv, parse_dates=["arrival_timestamp"])
    lock = json.load(open(HERE / "split_lock.json"))
    yr = d.arrival_timestamp.dt.year
    d["split"] = yr.map({2020: "train", 2021: "train", 2022: "val", 2023: "test"})
    for k in ("train", "val", "test"):
        ids = "\n".join(sorted(d.encounter_id[d.split == k]))
        assert hashlib.sha256(ids.encode()).hexdigest() == lock[k]["sha256_ids"], f"split hash mismatch: {k}"
    d["sex_m"] = (d.sex == "M").astype(float)
    d["miss_vitals"] = d[VITALS].isna().all(axis=1).astype(float)
    d["miss_labs"] = d[LABS].isna().all(axis=1).astype(float)
    d["y"] = (d.esi_level <= 2).astype(int)
    d["text"] = d.chief_complaint.fillna("") + ". " + d.clinical_notes.fillna("")
    return d


# ---------- metrics ----------
def auc_fast(y, s):
    """Mann-Whitney AUC with midranks."""
    y = np.asarray(y); s = np.asarray(s)
    r = pd.Series(s).rank().to_numpy()
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def _midrank(x):
    return pd.Series(x).rank().to_numpy()


def delong(y, *scores):
    """Fast DeLong (Sun & Xu 2014). Returns aucs and covariance matrix."""
    y = np.asarray(y).astype(bool)
    pos = [np.asarray(s)[y] for s in scores]; neg = [np.asarray(s)[~y] for s in scores]
    m, n = y.sum(), (~y).sum(); k = len(scores)
    aucs = np.empty(k); v01 = np.empty((k, m)); v10 = np.empty((k, n))
    for i in range(k):
        tx, ty = _midrank(pos[i]), _midrank(neg[i])
        tz = _midrank(np.concatenate([pos[i], neg[i]]))
        aucs[i] = tz[:m].sum() / m / n - (m + 1) / 2 / n
        v01[i] = (tz[:m] - tx) / n
        v10[i] = 1 - (tz[m:] - ty) / m
    cov = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n
    return aucs, cov


def wilson_lower(k, n, z):
    p = k / n
    c = z * z / n
    return (p + c / 2 - z * np.sqrt(p * (1 - p) / n + c / (4 * n))) / (1 + c)


def wilson_ci(k, n, z=1.96):
    p = k / n; c = z * z / n
    mid = (p + c / 2) / (1 + c); hw = z * np.sqrt(p * (1 - p) / n + c / (4 * n)) / (1 + c)
    return [float(mid - hw), float(mid + hw)]


def confusion(y, yhat):
    tp = int(((y == 1) & (yhat == 1)).sum()); fp = int(((y == 0) & (yhat == 1)).sum())
    fn = int(((y == 1) & (yhat == 0)).sum()); tn = int(((y == 0) & (yhat == 0)).sum())
    return tp, fp, fn, tn


def point_metrics(y, p, thr):
    yhat = (p >= thr).astype(int)
    tp, fp, fn, tn = confusion(y, yhat)
    sens = tp / (tp + fn); spec = tn / (tn + fp)
    ppv = tp / (tp + fp) if tp + fp else np.nan; npv = tn / (tn + fn) if tn + fn else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn)
    mcc_den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / mcc_den if mcc_den else np.nan
    prev = 0.20
    ppv20 = sens * prev / (sens * prev + (1 - spec) * (1 - prev))
    return dict(auc=auc_fast(y, p), sens=sens, spec=spec, ppv=ppv, npv=npv, ppv_std20=ppv20, f1=f1,
                bal_acc=(sens + spec) / 2, mcc=mcc, brier=float(np.mean((p - y) ** 2)),
                under_triage=1 - sens, over_triage=1 - spec)


def calib(y, p):
    """Calibration slope (logistic recalibration) and calibration-in-the-large (slope fixed 1), log-odds scale."""
    import statsmodels.api as sm
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    citl = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0]
    return float(slope), float(citl)
