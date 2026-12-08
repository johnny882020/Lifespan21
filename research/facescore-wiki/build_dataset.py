"""Build the IMDB-WIKI (wiki subset) survival dataset, following the paper's filters.

Step 1: filter wiki.mat as in Heckenbach et al. 2026 (single face, face_score>1, name present).
Step 2: match each person to Wikidata by English label/sitelink title + exact birth date,
        and fetch the date of death (P570) through the Wikidata SPARQL endpoint.
Output: work/wiki_survival.csv
"""
import sys, time, json, re, unicodedata, datetime as dt
from pathlib import Path
import numpy as np, pandas as pd, scipy.io as sio, requests
from PIL import Image

ROOT = Path(sys.argv[1])            # .../data_wiki/wiki_crop
OUT = Path(sys.argv[2])             # .../work
CENSOR = dt.date(2025, 1, 1)        # the paper's censoring date for the Wiki cohort
CUTOFF_YEAR = 2011                  # train = photos taken up to this year, test = later (paper: split by photo date)
PILOT_FIT_YEAR = 2009               # pilot only: fit on photos up to this year, check on CUTOFF years after it
UA = "facescore-replication-research/0.1 (non-commercial research script)"
SPARQL = "https://query.wikidata.org/sparql"


def matlab_to_date(d):
    try:
        return (dt.date.fromordinal(int(d)) - dt.timedelta(days=366))
    except (ValueError, OverflowError):
        return None


def norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\(.*?\)", "", s)
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def load_meta():
    m = sio.loadmat(ROOT / "wiki.mat")["wiki"][0, 0]
    rows = []
    for i in range(m["dob"].shape[1]):
        name = m["name"][0, i]
        name = str(name[0]) if len(name) else ""
        rows.append(dict(
            path=str(m["full_path"][0, i][0]), name=name,
            dob=matlab_to_date(m["dob"][0, i]), photo_year=int(m["photo_taken"][0, i]),
            gender=float(m["gender"][0, i]), face_score=float(m["face_score"][0, i]),
            second=float(m["second_face_score"][0, i])))
    df = pd.DataFrame(rows)
    n0 = len(df)
    df = df[np.isnan(df.second) & (df.face_score > 1.0) & (df.name.str.len() > 0) & df.dob.notna()]
    df = df[(df.dob.map(lambda d: d.year if d else 0) > 1850)]
    print(f"metadata {n0} -> {len(df)} after face/name filters", flush=True)
    return df


def sparql(q, tries=8):
    for k in range(tries):
        try:
            r = requests.post(SPARQL, data={"query": q}, headers={"User-Agent": UA, "Accept": "application/sparql-results+json"}, timeout=120)
            if r.status_code == 200:
                return r.json()["results"]["bindings"]
        except (requests.RequestException, ValueError) as ex:
            print("  sparql network error", type(ex).__name__, "retrying", flush=True)
            time.sleep(15 * (k + 1))
            continue
        wait = int(r.headers.get("Retry-After", 10 * (k + 1)))
        print("  sparql", r.status_code, "waiting", wait, flush=True)
        time.sleep(min(wait, 90))
    raise RuntimeError("SPARQL failed")


def fetch_by_birthdates(dates, cache):
    todo = [d for d in dates if d not in cache]
    B = 40
    for j in range(0, len(todo), B):
        chunk = todo[j:j + B]
        vals = " ".join(f'"{d}T00:00:00Z"^^xsd:dateTime' for d in chunk)
        q = f"""SELECT ?item ?b ?label ?title ?death WHERE {{
  VALUES ?b {{ {vals} }}
  ?item p:P569/psv:P569 [wikibase:timeValue ?b; wikibase:timePrecision 11].
  ?item wdt:P31 wd:Q5.
  OPTIONAL {{ ?item rdfs:label ?label FILTER(lang(?label)="en") }}
  OPTIONAL {{ ?sl schema:about ?item; schema:isPartOf <https://en.wikipedia.org/>; schema:name ?title }}
  OPTIONAL {{ ?item wdt:P570 ?death }}
}}"""
        res = sparql(q)
        for d in chunk:
            cache[d] = []
        for r in res:
            d = r["b"]["value"][:10]
            cache.setdefault(d, []).append(dict(
                item=r["item"]["value"].rsplit("/", 1)[-1],
                label=r.get("label", {}).get("value", ""), title=r.get("title", {}).get("value", ""),
                death=r.get("death", {}).get("value", "")[:10]))
        if (j // B) % 10 == 0:
            print(f"  birthdates {j + len(chunk)}/{len(todo)}", flush=True)
            (OUT / "wd_cache.json").write_text(json.dumps(cache))
        time.sleep(1.0)
    (OUT / "wd_cache.json").write_text(json.dumps(cache))
    return cache


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    df = load_meta()
    cache_p = OUT / "wd_cache.json"
    cache = json.loads(cache_p.read_text()) if cache_p.exists() else {}
    dates = sorted({d.isoformat() for d in df.dob})
    print("distinct birth dates", len(dates), flush=True)
    cache = fetch_by_birthdates(dates, cache)

    items, deaths, amb = [], [], 0
    for r in df.itertuples():
        cands = cache.get(r.dob.isoformat(), [])
        n = norm(r.name)
        hit = {c["item"]: c for c in cands if n and (norm(c["label"]) == n or norm(c["title"]) == n)}
        if len(hit) == 1:
            c = next(iter(hit.values()))
            items.append(c["item"]); deaths.append(c["death"])
        else:
            amb += len(hit) > 1
            items.append(None); deaths.append(None)
    df["qid"], df["death"] = items, deaths
    print(f"matched {df.qid.notna().sum()} / {len(df)} (ambiguous {amb})", flush=True)
    df = df[df.qid.notna()].copy()

    # one photo per person: keep the earliest, as the paper keeps one photo per patient
    df = df.sort_values("photo_year").drop_duplicates("qid", keep="first")

    # photo dates are year-only. Time zero = 1 January of the year after the photo (landmark), so a
    # death in the photo year is never half kept and half dropped; such people are excluded.
    df["photo_date"] = df.photo_year.map(lambda y: dt.date(y + 1, 1, 1))
    df["death_date"] = df.death.map(lambda s: dt.date.fromisoformat(s) if s and re.match(r"^\d{4}-\d\d-\d\d$", s) and not s.startswith("0") else None)
    # deaths after the censoring date are not counted, as in the paper
    df["event"] = (df.death_date.notna() & df.death_date.map(lambda d: d is not None and d < CENSOR)).astype(int)
    end = df.death_date.where(df.event == 1, CENSOR)
    df["duration_days"] = [(e - p).days for e, p in zip(end, df.photo_date)]
    df["age"] = [(dt.date(y, 7, 1) - b).days / 365.25 for y, b in zip(df.photo_year, df.dob)]  # age when photographed
    n1 = len(df)
    # paper: drop photos after death (here: deaths before time zero, i.e. in the photo year) and survival over 100 years. We also drop impossible ages
    # (photo before birth) and people who would be over 100 at censoring with no recorded death,
    # whose death is almost certainly missing from Wikidata.
    age_at_censor = [(CENSOR - b).days / 365.25 for b in df.dob]
    missing_death = (df.event == 0) & (np.array(age_at_censor) > 100)
    print(f"  likely missing deaths (alive, over 100 at censoring): {int(missing_death.sum())}", flush=True)
    df = df[(df.duration_days > 0) & (df.duration_days < 100 * 365.25) & (df.age >= 0) & ~missing_death]
    print(f"survival filters {n1} -> {len(df)}", flush=True)

    ok = []
    for p in df.path:
        try:
            with Image.open(ROOT / p) as im:
                ok.append(min(im.size) >= 150)
        except Exception:
            ok.append(False)
    df = df[np.array(ok)]
    print(f"final dataset {len(df)} images, deaths {df.event.sum()}", flush=True)
    df["split"] = np.where(df.photo_year <= CUTOFF_YEAR, "train", "test")
    df["pilot_role"] = np.select([df.photo_year <= PILOT_FIT_YEAR, df.photo_year <= CUTOFF_YEAR], ["fit", "check"], "")
    for k, g in df.groupby("split"):
        print(f"  {k}: {len(g)} people, {int(g.event.sum())} deaths, photos {g.photo_year.min()}-{g.photo_year.max()}", flush=True)
    cols = ["path", "qid", "name", "dob", "photo_year", "gender", "age", "event", "duration_days", "face_score", "split", "pilot_role"]
    df[cols].to_csv(OUT / "wiki_survival.csv", index=False)


if __name__ == "__main__":
    main()
