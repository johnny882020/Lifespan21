"""Stage 2 (PROTOCOL.md v2 + A1): score the locked 2023 test set once. Writes results.json.
usage: python run_test.py <csv> <workdir>
"""
import json, sys, itertools
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from common import load, FEATS, auc_fast, delong, wilson_lower, wilson_ci, point_metrics, calib, sha_file, Z_ALPHA, HERE
from scipy.stats import norm

csv, work = sys.argv[1], Path(sys.argv[2])
gate = json.load(open(HERE / "val_checks_passed.json"))
assert gate["passed"]
for name, h in gate["model_sha256"].items():
    assert sha_file(work / "models" / name) == h, f"model hash mismatch {name}"
d = load(csv)  # verifies data + split hashes
te = d[d.split == "test"].reset_index(drop=True)
E = np.load(work / "clip_text.npy")[(d.split == "test").values]
y = te.y.values
M = {k: joblib.load(work / "models" / f"{k}.joblib") for k in ["M1", "M1_LR", "M2", "M3", "M1_5", "C_miss", "M1_transport"]}


def cal(b, raw):
    lp = np.log(np.clip(raw, 1e-6, 1 - 1e-6) / (1 - np.clip(raw, 1e-6, 1 - 1e-6)))
    return b["cal"].predict_proba(lp[:, None])[:, 1]


X1 = te[FEATS]; X3 = np.hstack([X1.values, E])
P = {"M1": cal(M["M1"], M["M1"]["model"].predict_proba(X1)[:, 1]),
     "M1_LR": cal(M["M1_LR"], M["M1_LR"]["model"].predict_proba(X1)[:, 1]),
     "M2": cal(M["M2"], M["M2"]["model"].predict_proba(E)[:, 1]),
     "M3": cal(M["M3"], M["M3"]["model"].predict_proba(X3)[:, 1])}
R = {"n_test": int(len(y)), "n_pos": int(y.sum()), "prevalence": float(y.mean())}
rng = np.random.default_rng(1); B = 2000
pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
boots = [np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(B)]


def boot_metrics(p, thr):
    rows = [point_metrics(y[b], p[b], thr) for b in boots]
    return pd.DataFrame(rows)


# ---------- primary: M1 ----------
p1, thr1 = P["M1"], M["M1"]["thr"]
pm = point_metrics(y, p1, thr1)
(auc1,), cov = delong(y, p1); se1 = float(np.sqrt(cov[0, 0]))
z = (auc1 - 0.80) / se1 if se1 > 0 else np.inf
tp, fp, fn, tn = [int(v) for v in (((y == 1) & (p1 >= thr1)).sum(), ((y == 0) & (p1 >= thr1)).sum(),
                                    ((y == 1) & (p1 < thr1)).sum(), ((y == 0) & (p1 < thr1)).sum())]
gates = {
    "G1_auc": {"est": auc1, "se_delong": se1, "lower_99.99": auc1 - Z_ALPHA * se1, "z": z, "p_one_sided": float(norm.sf(z)),
               "met": bool(auc1 - Z_ALPHA * se1 > 0.80)},
    "G2_sens": {"est": tp / (tp + fn), "lower_99.99": float(wilson_lower(tp, tp + fn, Z_ALPHA)), "met": bool(wilson_lower(tp, tp + fn, Z_ALPHA) >= 0.85)},
    "G3_spec": {"est": tn / (tn + fp), "lower_99.99": float(wilson_lower(tn, tn + fp, Z_ALPHA)), "met": bool(wilson_lower(tn, tn + fp, Z_ALPHA) >= 0.70)},
}
gates["pilot_success"] = all(g["met"] for g in gates.values())
R["M1"] = {"threshold": thr1, "confusion_2x2": {"TP": tp, "FP": fp, "FN": fn, "TN": tn}, "gates": gates}
bm = boot_metrics(p1, thr1)
slope, citl = calib(y, p1)
desc = {k: {"est": float(pm[k]), "ci95": [float(bm[k].quantile(.025)), float(bm[k].quantile(.975))]} for k in pm}
desc["auc"]["ci95"] = [auc1 - 1.96 * se1, auc1 + 1.96 * se1]
desc["cal_slope"] = {"est": slope}; desc["cal_intercept"] = {"est": citl}
targets = {"ppv": (">=", .40), "npv": (">=", .95), "f1": (">=", .55), "bal_acc": (">=", .78), "mcc": (">=", .45), "brier": ("<=", .12)}
for k, (op, t) in targets.items():
    desc[k]["target"] = f"{op} {t}"; desc[k]["met_point"] = bool(desc[k]["est"] >= t if op == ">=" else desc[k]["est"] <= t)
desc["cal_slope"]["met_point"] = bool(0.8 <= slope <= 1.2); desc["cal_intercept"]["met_point"] = bool(abs(citl) <= 0.10)
e1 = te.esi_level.values == 1
k1 = int((p1[e1] >= thr1).sum()); desc["sens_esi1"] = {"est": k1 / e1.sum(), "n": int(e1.sum()), "ci95": wilson_ci(k1, e1.sum()), "met_point": bool(k1 / e1.sum() >= 0.90)}
R["M1"]["descriptive"] = desc

# 5-class (M1-5)
pr5 = M["M1_5"]["model"].predict_proba(X1); yhat5 = pr5.argmax(1) + 1; ytrue5 = te.esi_level.values
mac = float(np.mean([auc_fast(ytrue5 == c + 1, pr5[:, c]) for c in range(5)]))
qwk = float(cohen_kappa_score(ytrue5, yhat5, weights="quadratic"))
R["M1_5"] = {"macro_ovr_auc": mac, "macro_target_met_point": mac > 0.80, "qwk": qwk, "qwk_target_met_point": qwk >= 0.60,
             "confusion_5x5_rows_true_cols_pred": confusion_matrix(ytrue5, yhat5, labels=[1, 2, 3, 4, 5]).tolist(),
             "esi1_undertriaged_to_ge3": int(((ytrue5 == 1) & (yhat5 >= 3)).sum())}

# ---------- other models ----------
for k in ["M1_LR", "M2", "M3"]:
    pmk = point_metrics(y, P[k], M[k]["thr"])
    bmk = boot_metrics(P[k], M[k]["thr"]) if k == "M2" else None
    R[k] = {kk: float(v) for kk, v in pmk.items()}
    if bmk is not None:
        R[k]["auc_ci95_boot_percentile"] = [float(bmk.auc.quantile(.025)), float(bmk.auc.quantile(.975))]
aucs, cv = delong(y, P["M3"], P["M1"]); dse = float(np.sqrt(cv[0, 0] + cv[1, 1] - 2 * cv[0, 1]))
R["H3_M3_minus_M1"] = {"delta_auc": float(aucs[0] - aucs[1]), "ci95": [float(aucs[0] - aucs[1] - 1.96 * dse), float(aucs[0] - aucs[1] + 1.96 * dse)]}
cm = M["C_miss"]
Xm = np.hstack([te[["miss_vitals", "miss_labs"]].values, te[["clinical_notes"]].isna().values.astype(float), cm["oh"].transform(te[["site_id"]])])
R["C_miss_test_auc"] = auc_fast(y, cm["model"].predict_proba(Xm)[:, 1])

# site-block bootstrap for H1 AUC (descriptive)
sites = te.site_id.values; us = np.unique(sites); bb = []
for _ in range(B):
    pick = rng.choice(us, len(us)); idx = np.concatenate([np.where(sites == s)[0] for s in pick])
    if 0 < y[idx].sum() < len(idx):
        bb.append(auc_fast(y[idx], p1[idx]))
R["M1"]["auc_site_block_boot_ci95"] = [float(np.quantile(bb, .025)), float(np.quantile(bb, .975))]

# ---------- subgroups (M1, frozen threshold) ----------
te["age_grp"] = np.where(te.age >= 65, ">=65", "<65"); te["labs"] = np.where(te.miss_labs == 1, "missing", "present")
fams = {"sex": "sex", "age": "age_grp", "country": "country", "site": "site_id", "labs": "labs"}
sub = {}
for fam, col in fams.items():
    groups = {}
    for g, ix in te.groupby(col).groups.items():
        ix = np.asarray(ix); yy, pp = y[ix], p1[ix]
        if yy.sum() < 100 or (1 - yy).sum() < 100:
            groups[str(g)] = {"n": len(ix), "note": "n too small"}; continue
        m = point_metrics(yy, pp, thr1)
        groups[str(g)] = {"n": len(ix), "n_pos": int(yy.sum()), "auc": m["auc"], "sens": m["sens"], "spec": m["spec"], "ppv": m["ppv"],
                          "citl": calib(yy, pp)[1]}
    valid = [g for g in groups if "auc" in groups[g]]
    # simultaneous bootstrap (max-statistic) over pairwise gaps
    pairs = list(itertools.combinations(valid, 2)); gaps = {}
    for met in ("auc", "sens"):
        obs = np.array([groups[a][met] - groups[b][met] for a, b in pairs])
        bs = []
        for b in boots[:500]:
            yb, pb, cb = y[b], p1[b], te[col].astype(str).values[b]
            vals = {g: (auc_fast(yb[cb == g], pb[cb == g]) if met == "auc" else (pb[(cb == g) & (yb == 1)] >= thr1).mean()) for g in valid}
            bs.append([vals[a] - vals[b2] for a, b2 in pairs])
        bs = np.array(bs); sd = bs.std(0) + 1e-12
        q = np.quantile(np.abs((bs - obs) / sd).max(1), .95)
        gaps[met] = [{"pair": f"{a} - {b}", "gap": float(o), "simul_ci95": [float(o - q * s), float(o + q * s)]} for (a, b), o, s in zip(pairs, obs, sd)]
        vv = [groups[g][met] for g in valid]
        gaps[met + "_best_minus_worst"] = float(max(vv) - min(vv)) if vv else None
        gaps[met + "_flag_gt_0.05"] = bool(vv and max(vv) - min(vv) > 0.05)
    sub[fam] = {"groups": groups, "gaps": gaps}
R["subgroups_M1"] = sub

# ---------- transportability: LV 2023 ----------
lv = te.country.values == "Latvia"; mt = M["M1_transport"]
pt = cal(mt, mt["model"].predict_proba(X1[lv])[:, 1])
R["transport_LV2023"] = {k: float(v) for k, v in point_metrics(y[lv], pt, mt["thr"]).items()}
R["transport_LV2023"]["n"] = int(lv.sum())

# post hoc (labelled): Youden threshold on val would differ; report test sens/spec at a sens>=0.99 val rule is NOT done (no test-driven tuning)
np.save(work / "test_pred_M1.npy", p1)
json.dump(R, open(HERE / "results.json", "w"), indent=1, default=float)
print(json.dumps({"gates": gates, "M1_5": {k: R["M1_5"][k] for k in ("macro_ovr_auc", "qwk")}, "M2_auc": R["M2"]["auc"], "H3": R["H3_M3_minus_M1"],
                  "C_miss": R["C_miss_test_auc"], "transport": R["transport_LV2023"]["auc"]}, indent=1, default=float))
