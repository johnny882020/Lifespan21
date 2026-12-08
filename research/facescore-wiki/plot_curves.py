"""Plot pilot learning curves and apply the pre-registered over/under-fitting rules (PLAN.md, Amendment 1/1b).

  python plot_curves.py curves_pilot_*.csv out.png
"""
import sys, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, out = sys.argv[1], sys.argv[2]
d = pd.read_csv(src)
TARGET = int(sys.argv[3]) if len(sys.argv) > 3 else 40   # the epoch the rules are judged at
for col in ["check_log_hr_sd", "check_log_hr_sd_se", "check_hr_sd_z", "check_c", "check_c_age",
            "check_c_age_face", "check_gain", "trainsample_gain", "train_gain", "check_log_hr_sd_rank",
            "check_log_hr_sd_rank_se", "check_hr_sd_rank_z", "check_risk_max_dev_sd"]:
    if col not in d:
        d[col] = np.nan   # e.g. the Cox fit failed at every epoch
if "check_n_nonfinite" not in d:
    d["check_n_nonfinite"] = 0   # logs from before the column existed
e = d.epoch.values
# Amendment 1d: if any epoch has a check-set score more than 10 SD from the median, both rules use the
# rank-based (normal-score) hazard ratio; any dropped non-finite check score makes the rules not evaluable
RANK = bool((d.check_risk_max_dev_sd > 10).any())
NONFINITE = bool((d.check_n_nonfinite.fillna(0) > 0).any())
SFX = "_rank" if RANK else ""
INK, MUTED, GRID = "#1f2328", "#6e7781", "#e6e8eb"
C1, C2, C3 = "#2f6fbf", "#d9822b", "#3a9a5b"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False})
fig, ax = plt.subplots(2, 2, figsize=(12, 7.5), dpi=150)

# 1. face hazard ratio per SD on the check set, adjusted for age and sex (the over-fitting metric)
a = ax[0, 0]
lh, se = d[f"check_log_hr_sd{SFX}"].values, d[f"check_log_hr_sd{SFX}_se"].values
other = d["check_log_hr_sd" if RANK else "check_log_hr_sd_rank"].values
ma = pd.Series(lh).rolling(3, min_periods=3).mean().values
a.fill_between(e, np.exp(lh - 1.96 * se), np.exp(lh + 1.96 * se), color=C1, alpha=0.15, lw=0, label="95% CI")
a.plot(e, np.exp(lh), color=C1, lw=1.2, alpha=0.6, label="per epoch")
a.plot(e, np.exp(ma), color=C1, lw=2.2, label="3-epoch moving average")
a.plot(e, np.exp(other), color=MUTED, lw=1, ls=":", label=("raw-score" if RANK else "rank-based") + " version")
a.axhline(1, color=MUTED, lw=0.8, ls="--")
a.set_title("Check years 2010-11: face hazard ratio per SD\n(adjusted for age and sex; "
            + ("RANK-BASED, outlier switch on)" if RANK else "raw score)"), loc="left", color=INK)
a.set_xlabel("epoch"); a.legend(frameon=False, fontsize=8, loc="best")

# 2. C-index on the check set
a = ax[0, 1]
a.plot(e, d.check_c, color=C1, lw=2, label="face only")
a.plot(e, d.check_c_age_face, color=C3, lw=2, label="age + sex + face")
a.axhline(d.check_c_age.iloc[0], color=C2, lw=2, ls="--", label=f"age only ({d.check_c_age.iloc[0]:.3f})")
a.set_title("Check years 2010-11: C-index", loc="left", color=INK)
a.set_xlabel("epoch"); a.legend(frameon=False, fontsize=8, loc="best")

# 3. log-likelihood gain per event over a null model (same scale for all three)
a = ax[1, 0]
a.plot(e, d.train_gain, color=MUTED, lw=1.5, label="training batches (augmented, in-sample)")
a.plot(e, d.trainsample_gain, color=C2, lw=2, label="training sample (in-sample)")
a.plot(e, d.check_gain, color=C1, lw=2, label="check years (held out)")
a.axhline(0, color=MUTED, lw=0.8, ls="--")
a.set_title("Log-likelihood gain per death over a no-information model\n(gap between in-sample and held-out = over-fitting)", loc="left", color=INK)
a.set_xlabel("epoch"); a.legend(frameon=False, fontsize=8, loc="best")

# 4. pre-registered rules
a = ax[1, 1]; a.axis("off")
last = len(d) - 1
lines = []
final = int(e[last]) == TARGET
if not final:
    lines += [f"INTERIM: {int(e[last])} of {TARGET} epochs. Rules are judged at epoch {TARGET} only.", ""]
if NONFINITE:
    lines += ["Non-finite check scores were dropped at some epoch: both rules NOT EVALUABLE.", ""]
ok_over = final and not NONFINITE and np.isfinite(ma[last]) and np.isfinite(se[last]) and se[last] > 0 and np.isfinite(ma).any()
if ok_over:
    peak = np.nanmax(ma); peak_ep = int(e[np.nanargmax(ma)])
    drop = (peak - ma[last]) / se[last]
    lines += [f"Over-fitting rule: moving average at epoch {TARGET} is {drop:.1f} SE below its peak",
              f"(peak at epoch {peak_ep}). Threshold 2 SE → {'TRIGGERED: epoch 20 becomes co-primary' if drop >= 2 else 'not triggered'}"]
else:
    lines += ["Over-fitting rule: NOT EVALUABLE" + (" yet" if not final else " (missing or non-finite values)")]
z = d[f"check_hr_sd{SFX}_z"].iloc[last]
if final and not NONFINITE and np.isfinite(z):
    lines += ["", f"Under-fitting rule: face HR per SD z = {z:.1f} at epoch {TARGET}",
              f"Threshold z ≥ 2 → {'signal present' if z >= 2 else 'UNDER-FITTING / no signal'}"]
else:
    lines += ["", "Under-fitting rule: NOT EVALUABLE" + (" yet" if not final else " (non-finite z or dropped scores)")]
lines += ["", f"Metric: {'rank-based (a score > 10 SD from the median)' if RANK else 'raw score'}",
          f"Epochs logged: {len(d)};  seconds per epoch: median {int(d.seconds.median())}",
          f"Check HR per SD at epoch {int(e[last])}: {np.exp(lh[last]):.2f} "
          f"(95% CI {np.exp(lh[last]-1.96*se[last]):.2f}-{np.exp(lh[last]+1.96*se[last]):.2f})",
          f"Check C: face {d.check_c.iloc[last]:.3f}, age {d.check_c_age.iloc[last]:.3f}, "
          f"age+sex+face {d.check_c_age_face.iloc[last]:.3f}"]
a.text(0, 1, "\n".join(lines), va="top", ha="left", fontsize=9.5, color=INK, family="DejaVu Sans")
a.set_title("Pre-registered decision rules", loc="left", color=INK)
for x in ax.flat:
    x.grid(axis="y", color=GRID, lw=0.6)
fig.suptitle("FaceScore on Wiki: pilot learning curves (train ≤ 2009, check 2010-2011; test years untouched)",
             x=0.01, ha="left", color=INK, fontsize=12)
fig.tight_layout()
fig.savefig(out)
print(json.dumps({"epochs": len(d), "out": out}))
