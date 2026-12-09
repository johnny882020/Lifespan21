"""E1d lag-matched pre/post-harvest comparison (EXPLORE.md). usage: explore_e1d.py csv flags covars emb_dir out.json"""
import sys
src = open("/tmp/claude-0/s/530533053280/scratchpad/explore/explore_clip.py").read()
exec(src[:src.index('res = {"horizon_days"')])
fmt = lambda r: f"HR {r['hr_sd']:.2f} ({r['lo']:.2f}-{r['hi']:.2f}) z {r['z']:+.1f} [n {r['n']}, d {r['deaths']}]"
L = 1461.0                                      # 4 years after time zero; Study then caps follow-up at 10 y -> set below
d = d0[((d0.photo_year >= 1996) & (d0.photo_year <= 2005)) | (d0.photo_year == 2011)].copy()
d = d[d.duration_days > L].copy(); d["duration_days"] = d.duration_days - L; d["age"] = d.age + 4
d["post"] = (d.photo_year == 2011).astype(int)
HORIZON_SAVE = HORIZON
S = Study(d, stratify_decade=False)
S.e = ((S.d.event.values == 1) & (S.d.duration_days.values <= 2191.5)).astype(int); S.t = np.minimum(S.d.duration_days.values, 2191.5)
grp = S.d.post.values; res = {}
for n in ["emb_clip", "emb_dino"]:
    s = S.oof(load_emb(n, S.d), False)
    r = {"pre": S.hr(s, None, np.flatnonzero(grp == 0)), "post": S.hr(s, None, np.flatnonzero(grp == 1))}
    B = std_cols(np.column_stack([S.base, grp])); z = zscore(s)
    b, se = coxfit(np.column_stack([B, z, z * grp]), S.t, S.e, full=True)
    r["interaction_post"] = {"ratio_of_HR": float(np.exp(b[-1])), "lo": float(np.exp(b[-1] - 1.96 * se[-1])),
                             "hi": float(np.exp(b[-1] + 1.96 * se[-1])), "z": float(b[-1] / se[-1])}
    res[n] = r
    print(f"{n:9s} pre (1996-2005, band before harvest) {fmt(r['pre'])}\n          post (2011, band after harvest)    {fmt(r['post'])}"
          f"\n          interaction post/pre ratio of HR {r['interaction_post']['ratio_of_HR']:.2f} ({r['interaction_post']['lo']:.2f}-{r['interaction_post']['hi']:.2f})", flush=True)
json.dump(res, open(sys.argv[5], "w"), indent=1)
