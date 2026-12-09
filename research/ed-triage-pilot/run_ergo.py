"""H4 (PROTOCOL.md Appendix A): Ergo-1.0 zero-shot ESI from structured data only, 120 test encounters per ESI level.
usage: python run_ergo.py <csv>   (AWS profile jk, eu-north-1; stops at USD 3)
"""
import json, re, sys, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, boto3
from botocore.config import Config
from sklearn.metrics import cohen_kappa_score
from common import load, VITALS, LABS, HERE

d = load(sys.argv[1]); te = d[d.split == "test"]
samp = pd.concat([g.sample(120, random_state=20261209) for _, g in te.groupby("esi_level")]).reset_index(drop=True)
PROMPT = ("You are an emergency triage nurse. Using only these measurements, assign an Emergency Severity Index "
          "level from 1 (most urgent) to 5. Reply with one digit only.\n")
UNITS = {"systolic_bp": "mmHg", "diastolic_bp": "mmHg", "heart_rate": "/min", "respiratory_rate": "/min", "temperature": "C",
         "spo2": "%", "pain_score": "/10"}


def render(r):
    lines = [f"age: {r.age}", f"sex: {r.sex}"]
    for c in VITALS + LABS:
        v = r[c]; lines.append(f"{c}: {'not measured' if pd.isna(v) else f'{v} {UNITS.get(c, '')}'.strip()}")
    return PROMPT + "\n".join(lines)


cli = boto3.Session(profile_name="jk", region_name="eu-north-1").client(
    "bedrock-runtime", config=Config(retries={"max_attempts": 6, "mode": "adaptive"}, read_timeout=300, max_pool_connections=8))
spend = {"usd": 0.0}; lock = threading.Lock(); CAP = 3.0


def ask(text):
    r = cli.converse(modelId="global.amazon.ergo-1.0", messages=[{"role": "user", "content": [{"text": text}]}],
                     inferenceConfig={"maxTokens": 8192}, additionalModelRequestFields={"reasoning": {"effort": "low"}})
    u = r["usage"]
    cost = (u["inputTokens"] + u.get("cacheWriteInputTokens", 0) * 1.25 + u.get("cacheReadInputTokens", 0) * 0.03) / 1e6 + u["outputTokens"] * 3 / 1e6
    with lock:
        spend["usd"] += cost
    out = "".join(b.get("text", "") for b in r["output"]["message"]["content"])
    m = re.search(r"[1-5]", out)
    return (int(m.group()) if m else None), out[:40]


def job(i):
    with lock:
        if spend["usd"] >= CAP:
            return i, None, "skipped_cap", None
    text = render(samp.iloc[i])
    for attempt in range(2):
        try:
            v, raw = ask(text)
            if v is not None:
                return i, v, "ok", raw
        except Exception as e:
            raw = f"error: {type(e).__name__}"
    return i, None, "invalid", raw


import time
from botocore.exceptions import ClientError
if len(sys.argv) > 2 and sys.argv[2] == "--rerun-throttled":  # Amendment A2
    prev = pd.read_csv(HERE / "ergo_predictions_run1.csv").set_index("encounter_id")
    samp["pred"] = samp.encounter_id.map(prev.pred); samp["status"] = samp.encounter_id.map(prev.status)
    todo = np.where(samp.status != "ok")[0]
    for n, i in enumerate(todo):
        v, st = None, "invalid"
        for attempt in range(8):
            try:
                v, _ = ask(render(samp.iloc[i]))
                if v is not None:
                    st = "ok"; break
                if attempt >= 1:
                    break  # one retry for a genuinely invalid reply (Appendix A)
            except ClientError as e:
                if e.response["Error"]["Code"] != "ThrottlingException":
                    raise
                time.sleep(min(120, 5 * 2 ** attempt))
        samp.loc[i, "pred"] = v; samp.loc[i, "status"] = st if spend["usd"] < CAP else "skipped_cap"
        print(n + 1, len(todo), st, round(spend["usd"], 3), flush=True); time.sleep(1)
    samp["status"] = samp.status.fillna("invalid")
else:
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(job, range(len(samp))))
    samp["pred"] = [r[1] for r in res]; samp["status"] = [r[2] for r in res]
done = samp[samp.status != "skipped_cap"].copy(); done["pred"] = pd.to_numeric(done.pred, errors="coerce")
done["pred_used"] = done.pred.fillna(3).astype(int)  # invalid -> ESI 3 (Appendix A)
# design weights back to the test ESI distribution
tp = te.esi_level.value_counts(normalize=True); sp = done.esi_level.value_counts(normalize=True)
done["w"] = done.esi_level.map(tp / sp)
yb = (done.esi_level <= 2).values; pb = (done.pred_used <= 2).values; w = done.w.values


def wmetrics(ix):
    y_, p_, w_ = yb[ix], pb[ix], w[ix]
    sens = (w_ * (y_ & p_)).sum() / (w_ * y_).sum(); spec = (w_ * (~y_ & ~p_)).sum() / (w_ * ~y_).sum()
    k = cohen_kappa_score(done.esi_level.values[ix], done.pred_used.values[ix], weights="quadratic", sample_weight=w_)
    return sens, spec, k


est = wmetrics(np.arange(len(done)))
rng = np.random.default_rng(1); strata = [np.where(done.esi_level.values == l)[0] for l in range(1, 6)]
bs = np.array([wmetrics(np.concatenate([rng.choice(s, len(s)) for s in strata if len(s)])) for _ in range(2000)])
ci = np.quantile(bs, [.025, .975], axis=0).T
out = {"n_scored": int(len(done)), "n_invalid": int((done.status == "invalid").sum()), "n_skipped_cap": int((samp.status == "skipped_cap").sum()),
       "spend_usd_est": round(spend["usd"], 3),
       "weighted": {"sens_esi12": [est[0], *ci[0]], "spec_esi12": [est[1], *ci[1]], "qwk": [est[2], *ci[2]]},
       "unweighted_confusion_5x5_rows_true_cols_pred": pd.crosstab(done.esi_level, done.pred_used).reindex(index=range(1, 6), columns=range(1, 6), fill_value=0).values.tolist()}
json.dump(out, open(HERE / "results_ergo.json", "w"), indent=1, default=float)
done[["encounter_id", "esi_level", "pred", "status"]].to_csv(HERE / "ergo_predictions.csv", index=False)
print(json.dumps(out, indent=1, default=float))
