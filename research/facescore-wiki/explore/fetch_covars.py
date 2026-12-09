"""Fetch occupation (P106) and country of citizenship (P27) for every qid, via the Wikidata SPARQL endpoint.
Metadata only (no dates, no outcomes). usage: fetch_covars.py wiki_survival.csv out.json"""
import sys, json, time, urllib.parse, urllib.request
import pandas as pd
src, out = sys.argv[1], sys.argv[2]
qids = sorted(pd.read_csv(src).qid.unique())
try: res = json.load(open(out))
except FileNotFoundError: res = {}
todo = [q for q in qids if q not in res]; B = 300
for i in range(0, len(todo), B):
    chunk = todo[i:i + B]
    q = ("SELECT ?item ?p ?v ?vl WHERE { VALUES ?item { " + " ".join("wd:" + x for x in chunk) + " } "
         "VALUES ?p { wdt:P106 wdt:P27 } ?item ?p ?v . "
         "OPTIONAL { ?v rdfs:label ?vl FILTER(lang(?vl)='en') } }")
    for attempt in range(6):
        try:
            req = urllib.request.Request("https://query.wikidata.org/sparql", data=urllib.parse.urlencode({"query": q}).encode(),
                headers={"User-Agent": "facescore-replication/0.1 (research script)", "Accept": "application/sparql-results+json"})
            rows = json.load(urllib.request.urlopen(req, timeout=120))["results"]["bindings"]; break
        except Exception as ex:
            print("retry", attempt, ex, flush=True); time.sleep(10 * (attempt + 1))
    else:
        raise SystemExit("SPARQL failed")
    for x in chunk: res[x] = {"occ": [], "country": []}
    for r in rows:
        item = r["item"]["value"].rsplit("/", 1)[1]; key = "occ" if r["p"]["value"].endswith("P106") else "country"
        res[item][key].append([r["v"]["value"].rsplit("/", 1)[1], r.get("vl", {}).get("value", "")])
    json.dump(res, open(out, "w")); print(f"{min(i + B, len(todo))}/{len(todo)}", flush=True); time.sleep(1)
print("done", len(res))
