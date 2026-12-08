"""Build a self-contained Google Colab notebook that embeds train_hf.py and the survival table.
usage: build_notebook.py <train_hf.py> <wiki_survival.csv> <out.ipynb>
"""
import sys, json, gzip, base64, io
import pandas as pd

script = open(sys.argv[1], "rb").read()
df = pd.read_csv(sys.argv[2])[["path", "qid", "event", "duration_days"]]
buf = io.BytesIO()
with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as g:
    g.write(df.to_csv(index=False).encode())
csv_b64 = base64.b64encode(buf.getvalue()).decode()
script_b64 = base64.b64encode(gzip.compress(script, mtime=0)).decode()


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}


cells = [
    md("""# FaceScore – אימון EfficientNet-B3 על IMDB-WIKI (Colab חינמי)

שחזור של מתכון האימון מהמאמר (Heckenbach et al., Nature Communications 2026) על מאגר IMDB-WIKI, מול גרסה משופרת.

**לפני שמתחילים:** בתפריט Runtime ← Change runtime type ← **T4 GPU**.

**איך מריצים:** מריצים את התאים לפי הסדר. תא 5 מריץ fold אחד. כל התקדמות נשמרת ב-Google Drive אחרי כל epoch, כך שאם Colab מתנתק פשוט מריצים שוב את כל התאים והאימון ממשיך מאותה נקודה.

**סדר מומלץ:** קודם `MODE="paper"`, `FOLD=0` (כשעה וחצי), ואז `MODE="improved"`, `FOLD=0`. זו כבר השוואה ישירה על אותו fold. את שאר ה-folds אפשר להשלים אחר כך.

**בסוף:** תא 6 יוצר קובץ `oof_<mode>.csv` בתיקייה `MyDrive/facescore_wiki/out`. מעלים אותו לשיחה עם Claude להשוואה מול מודל הבסיס.
"""),
    code("# 1. GPU check\n!nvidia-smi -L"),
    code("# 2. Google Drive: progress and results are kept here\nfrom google.colab import drive\ndrive.mount('/content/drive')\nBASE = '/content/drive/MyDrive/facescore_wiki'\nimport os; os.makedirs(BASE, exist_ok=True); print(BASE)"),
    code("# 3. dependencies (torch, torchvision, pandas, scikit-learn already exist in Colab)\n!pip -q install transformers lifelines"),
    code("# 4. write the training script and the survival table (embedded in this notebook)\n"
         "import base64, gzip\n"
         f"SCRIPT_B64 = '{script_b64}'\n"
         f"CSV_B64 = '{csv_b64}'\n"
         "open('/content/train_hf.py', 'wb').write(gzip.decompress(base64.b64decode(SCRIPT_B64)))\n"
         "open('/content/wiki_survival.csv', 'wb').write(gzip.decompress(base64.b64decode(CSV_B64)))\n"
         "import pandas as pd; d = pd.read_csv('/content/wiki_survival.csv')\n"
         "print(len(d), 'people,', int(d.event.sum()), 'deaths')"),
    code("# 5. train one fold (first run of a session also downloads ~800 MB of images, ~5 min)\n"
         "MODE = 'paper'      # 'paper' or 'improved'\n"
         "FOLD = 0            # 0..4\n"
         "BS = ''             # leave empty for the default; for 'improved' on T4 use '64' if memory runs out\n"
         "bs_arg = f'--bs {BS}' if BS else ''\n"
         "!python /content/train_hf.py --csv /content/wiki_survival.csv --mode {MODE} --folds {FOLD} {bs_arg} \\\n"
         "    --data-dir /content/wiki --out-dir {BASE}/out --ckpt-dir {BASE}/ckpt --preresize 340 --workers 2"),
    code("# 6. status and merge of finished folds\n"
         "import glob, pandas as pd\n"
         "for mode in ['paper', 'improved']:\n"
         "    files = sorted(glob.glob(f'{BASE}/out/oof_{mode}_fold*.csv'))\n"
         "    if not files:\n"
         "        continue\n"
         "    m = pd.concat([pd.read_csv(f) for f in files])\n"
         "    m.to_csv(f'{BASE}/out/oof_{mode}.csv', index=False)\n"
         "    print(mode, 'finished folds:', [f.split('fold')[-1][0] for f in files], '->', f'{BASE}/out/oof_{mode}.csv', len(m), 'rows')"),
]
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                   "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open(sys.argv[3], "w"), ensure_ascii=False, indent=1)
print("notebook", sys.argv[3], "people", len(df))
