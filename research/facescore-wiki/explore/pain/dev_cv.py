"""Study B development analysis on SynPAIN only (PAIN_PLAN.md sections 3 and 5). Delaware is never read here.

usage: dev_cv.py <work_dir> <clip_head_W.npy> <out.json> [fs_scores.csv]

work_dir holds units.csv, crops/, clip.npy, clip.orig.npy, clip.flip.npy and text.npy (zero-shot prompt
embeddings, written by text_embed.py).
fs_scores.csv (optional) has the columns path and fs: the flip-averaged FaceScore ensemble score.
"""
import sys, json, numpy as np, pandas as pd
from PIL import Image
from scipy import ndimage
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

wd, Wp, outp = sys.argv[1:4]
fsp = sys.argv[4] if len(sys.argv) > 4 else None
u = pd.read_csv(f"{wd}/units.csv", dtype={"file_id": str})
X = np.load(f"{wd}/clip.npy"); Xo = np.load(f"{wd}/clip.orig.npy"); Xf = np.load(f"{wd}/clip.flip.npy")
assert len(X) == len(u)
res = {"n_units": int(len(u)), "n_files": int(u.file_id.nunique())}

# ---- folds: shipped partition, then the identity-reuse check (cosine >= 0.95 between neutral faces) ----
assert (u.fold >= 1).all(), "kept file missing from shipped folds"
neu = u.index[u.label == "neutral"].values
Z = X[neu] / np.linalg.norm(X[neu], axis=1, keepdims=True)
parent = list(range(len(neu)))
def find(a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]; a = parent[a]
    return a
merges = 0
for i in range(0, len(neu), 512):
    S = Z[i:i + 512] @ Z.T
    for a, b in zip(*np.nonzero(S >= 0.95)):
        a += i
        if a < b and find(a) != find(b):
            parent[find(a)] = find(b); merges += 1
grp_of_file = {u.file_id[neu[k]]: find(k) for k in range(len(neu))}
u["group"] = u.file_id.map(grp_of_file)
span = u.groupby("group").fold.nunique()
res["identity_merges"] = int(merges); res["groups_spanning_folds"] = int((span > 1).sum())
if (span > 1).any():
    u["fold"] = 0
    for k, (_, te) in enumerate(GroupKFold(5).split(u, groups=u.group)):
        u.loc[u.index[te], "fold"] = k + 1
    res["folds_used"] = "GroupKFold over merged groups (shipped folds not identity-disjoint)"
else:
    res["folds_used"] = "shipped SynPain_folds.txt"

y = (u.label == "pain").astype(int).values
rng = np.random.default_rng(0)
files = u.file_id.values; ufiles = np.unique(files)
idx_by_file = pd.Series(np.arange(len(u))).groupby(files).apply(list).to_dict()

def auc_ci(score, mask, B=2000):
    """AUC of pain against the other units in mask, with a 2,000-resample bootstrap clustered by file"""
    m = np.asarray(mask) & ((y == 1) | (u.label != "pain").values)
    a = roc_auc_score(y[m], score[m]); bs = []
    fm = np.unique(files[m])
    for _ in range(B):
        take = np.concatenate([idx_by_file[f] for f in rng.choice(fm, len(fm))])
        take = take[m[take]]
        if y[take].min() == y[take].max():
            continue
        bs.append(roc_auc_score(y[take], score[take]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"auc": round(float(a), 4), "ci": [round(float(lo), 4), round(float(hi), 4)], "n_pos": int(y[m].sum()), "n_neg": int((1 - y[m]).sum())}

def oof(features, C=1.0):
    s = np.zeros(len(u))
    for k in sorted(u.fold.unique()):
        tr, te = (u.fold != k).values, (u.fold == k).values
        p = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000)).fit(features[tr], y[tr])
        s[te] = p.decision_function(features[te])
    return s

is_neu = (u.label != "nopain_expr").values          # pain vs neutral
is_expr = (u.label != "neutral").values             # pain vs non-pain expression (side-matched)
pain_files = set(u.file_id[u.label == "pain"])
within = u.file_id.isin(pain_files).values           # within-identity pairs only

def report(name, s):
    r = {"pain_vs_neutral": auc_ci(s, is_neu), "pain_vs_neutral_within_identity": auc_ci(s, within),
         "pain_vs_expression": auc_ci(s, is_expr)}
    sub = {}
    for col in ("eth", "gender", "age"):
        for v in sorted(u[col].unique()):
            mm = is_neu & (u[col] == v).values
            sub[f"{col}={v}"] = round(float(roc_auc_score(y[mm], s[mm])), 4)
    r["subgroups_pain_vs_neutral"] = sub
    res[name] = r

s_clip = oof(X); report("clip_probe", s_clip)
# position check: probe trained on flip-averaged features, scored on original-only and mirrored-only features
s_o = np.zeros(len(u)); s_f = np.zeros(len(u))
for k in sorted(u.fold.unique()):
    tr, te = (u.fold != k).values, (u.fold == k).values
    p = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(X[tr], y[tr])
    s_o[te] = p.decision_function(Xo[te]); s_f[te] = p.decision_function(Xf[te])
res["position_check"] = {"orig_pain_vs_neutral": auc_ci(s_o, is_neu, 200)["auc"],
                         "flip_pain_vs_neutral": auc_ci(s_f, is_neu, 200)["auc"],
                         "flipavg_pain_vs_neutral": res["clip_probe"]["pain_vs_neutral"]["auc"]}

# image-statistics control: 48-bin RGB histogram, Laplacian variance, mean brightness, crop size
def stats(p):
    im = Image.open(f"{wd}/{p}").convert("RGB"); a = np.asarray(im).astype(float)
    h = np.concatenate([np.histogram(a[..., c], 16, (0, 255))[0] / a[..., c].size for c in range(3)])
    g = a.mean(2)
    return np.concatenate([h, [ndimage.laplace(g).var(), g.mean(), im.width, im.height]])
S = np.stack([stats(p) for p in u.path])
report("image_stats_control", oof(S))

# zero-shot (descriptive): cos(img, positive prompt) minus cos(img, negative prompt)
W = np.load(Wp); T = np.load(f"{wd}/text.npy")      # T rows: pos0, neg0, pos1, neg1, ...
E = X @ W.T; E /= np.linalg.norm(E, axis=1, keepdims=True)
names = ["pain", "distress", "sick"]
res["zero_shot"] = {}
for j, nm in enumerate(names):
    sc = E @ T[2 * j] - E @ T[2 * j + 1]
    res["zero_shot"][nm] = {"pain_vs_neutral": auc_ci(sc, is_neu, 500)["auc"], "pain_vs_expression": auc_ci(sc, is_expr, 500)["auc"]}

# FaceScore: alone, stacked with CLIP, and the within-identity paired test (only when scores are available)
if fsp:
    fs = u[["path"]].merge(pd.read_csv(fsp), on="path", how="left").fs.values
    assert np.isfinite(fs).all()
    report("fs_only", oof(fs[:, None]))
    report("clip_plus_fs_stacked", oof(np.column_stack([s_clip, fs])))
    from scipy.stats import wilcoxon
    pf = u[within].pivot(index="file_id", columns="label", values="path")
    fsm = dict(zip(u.path, fs))
    d = np.array([fsm[r.pain] - fsm[r.neutral] for r in pf.itertuples()])
    res["fs_within_identity_pain_minus_neutral"] = {"median": float(np.median(d)), "wilcoxon_p": float(wilcoxon(d).pvalue), "n": int(len(d))}

json.dump(res, open(outp, "w"), indent=1)
print(json.dumps(res, indent=1))
