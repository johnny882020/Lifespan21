"""Stage 1 (PROTOCOL.md v2, sections 5 and 8): fit on train, tune and calibrate on val 2022.
Never reads test labels. Writes models/ and val_checks_passed.json.
usage: python run_dev.py <path/to/fedmml_ed_triage_dataset.csv> <workdir>
"""
import json, sys, platform
from pathlib import Path
import numpy as np, joblib, lightgbm as lgb, sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from common import load, FEATS, auc_fast, sha_file, HERE

csv, work = sys.argv[1], Path(sys.argv[2]); (work / "models").mkdir(parents=True, exist_ok=True)
d = load(csv)
tr, va = d[d.split == "train"], d[d.split == "val"]
LGB = dict(n_estimators=2000, learning_rate=0.05, num_leaves=31, min_child_samples=50, random_state=0, verbose=-1, n_jobs=4)
out = {"versions": {"python": platform.python_version(), "lightgbm": lgb.__version__, "sklearn": sklearn.__version__}}


def fit_lgb(Xtr, ytr, Xva, yva, **kw):
    m = lgb.LGBMClassifier(**LGB, **kw)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(50, verbose=False)])
    return m


def platt(raw_va, yva):
    lp = np.log(np.clip(raw_va, 1e-6, 1 - 1e-6) / (1 - np.clip(raw_va, 1e-6, 1 - 1e-6)))
    return LogisticRegression(C=1e6).fit(lp[:, None], yva)


def apply_platt(cal, raw):
    lp = np.log(np.clip(raw, 1e-6, 1 - 1e-6) / (1 - np.clip(raw, 1e-6, 1 - 1e-6)))
    return cal.predict_proba(lp[:, None])[:, 1]


def threshold(y, p, target=0.90):
    """Highest threshold with sensitivity >= target (val)."""
    s = np.sort(p[y == 1])[::-1]
    k = int(np.ceil(target * len(s)))
    return float(s[k - 1])


def fit_lr(Xtr, ytr, Xva, yva, impute=True):
    best = None
    for C in (0.01, 0.1, 1):
        steps = ([SimpleImputer(strategy="median")] if impute else []) + [StandardScaler(), LogisticRegression(C=C, max_iter=5000)]
        m = make_pipeline(*steps).fit(Xtr, ytr)
        a = auc_fast(yva, m.predict_proba(Xva)[:, 1])
        if best is None or a > best[0]:
            best = (a, C, m)
    return best[2], best[1]


def finish(name, model, raw_va, extra=None):
    cal = platt(raw_va, va.y.values); p = apply_platt(cal, raw_va); thr = threshold(va.y.values, p)
    joblib.dump({"model": model, "cal": cal, "thr": thr, **(extra or {})}, work / "models" / f"{name}.joblib")
    out[name] = {"val_auc": auc_fast(va.y.values, p), "thr": thr, "val_sens": float((p[va.y == 1] >= thr).mean()),
                 "val_spec": float((p[va.y == 0] < thr).mean())}
    print(name, out[name], flush=True)


# M1 (H1)
m1 = fit_lgb(tr[FEATS], tr.y, va[FEATS], va.y)
finish("M1", m1, m1.predict_proba(va[FEATS])[:, 1], {"best_iter": m1.best_iteration_})
# M1-LR
mlr, C = fit_lr(tr[FEATS], tr.y, va[FEATS], va.y)
finish("M1_LR", mlr, mlr.predict_proba(va[FEATS])[:, 1], {"C": C})
# M1-5 multiclass
m15 = fit_lgb(tr[FEATS], tr.esi_level - 1, va[FEATS], va.esi_level - 1, objective="multiclass")
joblib.dump({"model": m15}, work / "models" / "M1_5.joblib")
pr = m15.predict_proba(va[FEATS])
out["M1_5"] = {"val_macro_auc": float(np.mean([auc_fast((va.esi_level - 1 == c).values, pr[:, c]) for c in range(5)]))}
print("M1_5", out["M1_5"], flush=True)

# CLIP text embeddings (unique strings only)
emb_p = work / "clip_text.npy"
if not emb_p.exists():
    import torch
    from transformers import CLIPModel, CLIPTokenizer
    torch.manual_seed(0)
    tok = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch16")
    cm = CLIPModel.from_pretrained("openai/clip-vit-base-patch16").eval()
    uniq = sorted(d.text.unique()); vecs = []
    with torch.no_grad():
        for i in range(0, len(uniq), 256):
            t = tok(uniq[i:i + 256], padding=True, truncation=True, max_length=77, return_tensors="pt")
            e = cm.get_text_features(**t)
            e = e if torch.is_tensor(e) else e.pooler_output
            vecs.append(torch.nn.functional.normalize(e, dim=-1).numpy())
    V = np.concatenate(vecs); idx = {s: i for i, s in enumerate(uniq)}
    E = V[d.text.map(idx).values].astype(np.float32); np.save(emb_p, E)
    out["clip_unique_texts"] = len(uniq)
E = np.load(emb_p)
Etr, Eva = E[(d.split == "train").values], E[(d.split == "val").values]
# M2 (H2)
m2, C2 = fit_lr(Etr, tr.y, Eva, va.y, impute=False)
finish("M2", m2, m2.predict_proba(Eva)[:, 1], {"C": C2})
# M3 (H3)
Xtr3 = np.hstack([tr[FEATS].values, Etr]); Xva3 = np.hstack([va[FEATS].values, Eva])
m3 = fit_lgb(Xtr3, tr.y, Xva3, va.y)
finish("M3", m3, m3.predict_proba(Xva3)[:, 1])

# C-shuf (Amendment A1): 20 permutations of train labels, val only; pass if mean val AUC in [0.45, 0.55]
shuf = []
for seed in range(20):
    ysh = np.random.default_rng(seed).permutation(tr.y.values)
    cs = fit_lgb(tr[FEATS], ysh, va[FEATS], va.y)
    shuf.append(auc_fast(va.y.values, cs.predict_proba(va[FEATS])[:, 1]))
a_shuf = float(np.mean(shuf))
out["C_shuf_val_aucs"] = shuf; out["C_shuf_val_auc_mean"] = a_shuf; print("C_shuf val AUCs", np.round(shuf, 3), "mean", a_shuf)
# C-miss: missingness + site
oh = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(tr[["site_id"]])
Xm = lambda df: np.hstack([df[["miss_vitals", "miss_labs"]].values, df[["clinical_notes"]].isna().values.astype(float), oh.transform(df[["site_id"]])])
cmiss = LogisticRegression(max_iter=2000).fit(Xm(tr), tr.y)
joblib.dump({"model": cmiss, "oh": oh}, work / "models" / "C_miss.joblib")
out["C_miss_val_auc"] = auc_fast(va.y.values, cmiss.predict_proba(Xm(va))[:, 1])

# Transportability: DK+TR train, DK+TR 2022 for stopping/calibration/threshold, LV untouched
trx, vax = tr[tr.country != "Latvia"], va[va.country != "Latvia"]
mt = fit_lgb(trx[FEATS], trx.y, vax[FEATS], vax.y)
raw = mt.predict_proba(vax[FEATS])[:, 1]; cal = platt(raw, vax.y.values); p = apply_platt(cal, raw)
joblib.dump({"model": mt, "cal": cal, "thr": threshold(vax.y.values, p)}, work / "models" / "M1_transport.joblib")

ok = 0.45 <= a_shuf <= 0.55
out["checks"] = {"C_shuf_mean_in_range": bool(ok), "amendment": "A1", "schema_feats": FEATS}
out["model_sha256"] = {p.name: sha_file(p) for p in sorted((work / "models").glob("*.joblib"))}
json.dump(out, open(HERE / "dev_results.json", "w"), indent=1, default=float)
if ok:
    json.dump({"passed": True, "model_sha256": out["model_sha256"]}, open(HERE / "val_checks_passed.json", "w"), indent=1)
    print("VAL CHECKS PASSED")
else:
    print("VAL CHECKS FAILED: test stays locked"); sys.exit(1)
