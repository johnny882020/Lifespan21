# Data-based power for H-CMP (reviewer condition 3). Uses only training-year data (pilot fit <=2009, check 2010-11).
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
R = int(sys.argv[1]) if len(sys.argv) > 1 else 150
sys.path.insert(0, "work"); sys.argv=["x"]
from scipy.stats import norm, rankdata
from lifelines import CoxPHFitter
import evaluate_temporal as ET
df = pd.read_csv("work/wiki_survival.csv")
assert (df.loc[df.pilot_role.isin(["fit","check"]), "split"] == "train").all()
fit = (df.pilot_role == "fit").values; chk = (df.pilot_role == "check").values
assert df.loc[chk, "photo_year"].between(2010, 2011).all()
clip, _ = ET.emb_scores("work/emb_clip.npy", df, fit, chk)
def rn(x): return norm.ppf((rankdata(x) - 0.5) / len(x))
fs = []
for s in (0, 1):
    p = pd.read_csv(f"pilot_v2_out/out/pred_pilot_paper_seed{s}_c12c070bb4_ep40.csv")
    p = p[p.role == "check"]; fs.append(df.loc[chk, ["qid"]].merge(p, on="qid", how="left").risk.values)
fs = np.column_stack([rn(f) for f in fs]).mean(1)
d = df.loc[chk].reset_index(drop=True).copy(); d["sclip"] = clip; d["sfs"] = fs
tz = pd.to_datetime((d.photo_year + 1).astype(str) + "-01-01")
off = (ET.HARVEST - tz).dt.days.values.astype(float)
d = d[d.duration_days > off].copy(); off = off[d.index]
d["T"] = (d.duration_days - off) / 365.25; d["E"] = d.event
d["age"] = (d.age + off / 365.25 - 50) / 10; d["age2"] = d.age ** 2
d["male"] = (d.gender == 1).astype(float); d["sexna"] = d.gender.isna().astype(float); d["male"] = d.male.fillna(0)
for c in ("sclip", "sfs"): d[c] = rn(d[c].values); d[c] = (d[c] - d[c].mean()) / d[c].std()
base = ["age", "age2", "male", "sexna"]
print("landmark check set n", len(d), "deaths", int(d.E.sum()), "corr(clip,fs)", round(np.corrcoef(d.sclip, d.sfs)[0,1], 3))
class _M: pass
def cox(cols, data):
    b, se, ll = ET.cox_fit(data[cols].values.astype(float), data["T"].values.astype(float), data["E"].values, full=True)
    m = _M(); m.params_ = pd.Series(b, index=cols); m.log_likelihood_ = ll
    from scipy.stats import norm as _n
    m.summary = pd.DataFrame({"p": 2 * _n.sf(np.abs(b / se))}, index=cols); return m
for cols in (["sclip"], ["sfs"], ["sclip","sfs"]):
    m = cox(base + cols, d); print(cols, {c: (round(float(np.exp(m.params_[c])),3), round(float(m.summary.loc[c,"p"]),4)) for c in cols})
mb = cox(base, d); beta_base = mb.params_[base].values
# simulation: resample observed covariate rows, outcome from Cox with chosen conditional coefficients
rng = np.random.default_rng(7); X = d[base + ["sclip","sfs"]].values
def one(n, events, bc, bf, horizon=9.0):
    i = rng.integers(0, len(X), n); x = X[i]
    lp = x[:, :4] @ beta_base + np.log(bc) * x[:, 4] + np.log(bf) * x[:, 5]
    T = rng.exponential(1 / np.exp(lp)); T = T / np.quantile(T, events / n) * horizon
    E = (T <= horizon).astype(int); T = np.minimum(T, horizon)
    s = pd.DataFrame(x, columns=base + ["sclip","sfs"]); s["T"] = T; s["E"] = E
    for c in ("sclip","sfs"): s[c] = rn(s[c].values); s[c] = (s[c]-s[c].mean())/s[c].std()
    full = cox(base + ["sclip","sfs"], s); ll = full.log_likelihood_
    pa = 1 - __import__("scipy").stats.chi2.cdf(2*(ll - cox(base+["sfs"], s).log_likelihood_), 1)
    pb = 1 - __import__("scipy").stats.chi2.cdf(2*(ll - cox(base+["sclip"], s).log_likelihood_), 1)
    ps = sorted([pa, pb]); holm_ok = ps[0] < 0.025
    ra = holm_ok and (pa < 0.025 or (pa < 0.05 and pb < 0.025)); rb = holm_ok and (pb < 0.025 or (pb < 0.05 and pa < 0.025))
    return ra, rb
mc = cox(base + ["sclip","sfs"], d)
est = (float(np.exp(mc.params_["sclip"])), float(np.exp(mc.params_["sfs"])))
grid = [est, (1.15,1.05), (1.20,1.05), (1.50,1.05), (1.15,1.15)]
for ev in (255, 300):
    for bc, bf in grid:
        r = np.array([one(10250, ev, bc, bf) for _ in range(R)])
        print(f"events {ev} cond HR clip {bc:.2f} fs {bf:.2f}: power H-CMP-a {r[:,0].mean():.2f}  H-CMP-b {r[:,1].mean():.2f}", flush=True)
