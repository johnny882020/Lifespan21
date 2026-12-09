"""Side file of pre-declared sensitivity flags (PLAN.md Amendment 1, 1c), keyed by qid. Frozen with the evaluation.

usage: build_flags.py wiki_survival.csv wd_cache.json <images_root> sensitivity_flags.csv
columns: qid, greyscale, age_lt10, age_gt95, death_conflict, death_jan1, sitelinks
  greyscale      : the photo's colour channels are (near) identical: a scan or black-and-white photo
  death_conflict : Wikidata lists more than one distinct death date for the matched item
  death_jan1     : recorded death on 1 January (often a year-only date stored as a full date)
  sitelinks      : number of Wikipedia/Wikimedia sitelinks of the item (fame), fetched now from Wikidata
"""
import sys, json, time, urllib.request, urllib.parse
import numpy as np, pandas as pd
from PIL import Image

csv, cache, root, out = sys.argv[1:5]
df = pd.read_csv(csv)
wd = json.load(open(cache))
deaths = {}
for rows in wd.values():
    for r in rows:
        if r.get("death"):
            deaths.setdefault(r["item"], set()).add(r["death"][:10])

f = pd.DataFrame({"qid": df.qid})
f["age_lt10"] = (df.age < 10).astype(int)
f["age_gt95"] = (df.age > 95).astype(int)
f["death_conflict"] = df.qid.map(lambda q: int(len(deaths.get(q, ())) > 1))
f["death_jan1"] = [int(e == 1 and any(d.endswith("-01-01") for d in deaths.get(q, ())))
                   for q, e in zip(df.qid, df.event)]

import os
GREY_CACHE = out + ".grey.json"
grey = json.load(open(GREY_CACHE)) if os.path.exists(GREY_CACHE) else None
for i, p in enumerate(df.path if grey is None else []):
    if i == 0:
        grey = []
    im = Image.open(f"{root}/{p}")
    if im.mode in ("L", "LA", "1", "P") and im.mode != "P":
        grey.append(1); continue
    a = np.asarray(im.convert("RGB").resize((64, 64))).astype(np.int16)
    grey.append(int(np.abs(a[..., 0] - a[..., 1]).mean() < 3 and np.abs(a[..., 1] - a[..., 2]).mean() < 3))
    if i % 5000 == 0:
        print("greyscale", i, flush=True)
json.dump(grey, open(GREY_CACHE, "w"))
f["greyscale"] = grey

LINK_CACHE = out + ".sitelinks.json"
links = json.load(open(LINK_CACHE)) if os.path.exists(LINK_CACHE) else {}
qids = sorted(set(df.qid))
B = 400   # SPARQL endpoint (the API's wbgetentities is rate-limited to near zero for scripts)
for j in range(0, len(qids), B):
    chunk = [q for q in qids[j:j + B] if q not in links]
    if not chunk:
        continue
    query = "SELECT ?item ?n WHERE { VALUES ?item { " + " ".join("wd:" + q for q in chunk) + " } ?item wikibase:sitelinks ?n }"
    data = urllib.parse.urlencode({"query": query}).encode()
    for attempt in range(8):
        try:
            req = urllib.request.Request("https://query.wikidata.org/sparql", data=data, headers={
                "User-Agent": "facescore-replication/0.1 (research script)", "Accept": "application/sparql-results+json"})
            rows = json.load(urllib.request.urlopen(req, timeout=120))["results"]["bindings"]
            break
        except Exception as ex:
            print("retry", j, type(ex).__name__, getattr(ex, "code", ""), flush=True); time.sleep(20 * (attempt + 1))
    else:
        raise SystemExit(f"sitelinks fetch failed at {j}")
    for r in rows:
        links[r["item"]["value"].rsplit("/", 1)[1]] = int(r["n"]["value"])
    for q in chunk:            # items without any sitelink are not returned: 0
        links.setdefault(q, 0)
    json.dump(links, open(LINK_CACHE, "w"))
    print("sitelinks", j + len(chunk), flush=True)
    time.sleep(1.0)
f["sitelinks"] = df.qid.map(links)
f.to_csv(out, index=False)
print(f.drop(columns="qid").describe().T[["mean", "max"]].round(3).to_string())
print("fetched", time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))
