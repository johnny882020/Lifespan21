# FaceScore replication on IMDB-WIKI

Tests the FaceScore training recipe (Heckenbach et al., Nature Communications 2026,
https://github.com/scheibye-knudsen-lab/facescore) on the public IMDB-WIKI face set, with
death dates from Wikidata. The design (split by photo date, pilot, ensemble, controls,
statistics) is in [PLAN.md](PLAN.md).

| File | Purpose |
|---|---|
| `build_dataset.py` | Filters IMDB-WIKI as in the paper, matches people to Wikidata (name + exact birth date), censors at 1 Jan 2025, adds `split` (train ≤ 2011 / test 2012-2015) and `pilot_role` (fit ≤ 2009 / check 2010-2011) |
| `train_facescore.py` | The paper's model (EfficientNet-B3 + Cox loss, 40 epochs, last-epoch weights). Stages `pilot`, `final`, `shuffled`, `era`; one model per seed; checkpoints every epoch and resumes |
| `build_runners.py` | Builds the launchers: Kaggle (T4 x2, one seed list per GPU) and Colab |
| `FaceScore_wiki_colab.ipynb` | Colab launcher (self-contained; results on Google Drive) |
| `tools/kaggle_cli.py` | Kaggle CLI wrapper for sessions where a proxy adds the API token |
| `embed.py`, `evaluate.py` | Frozen-embedding baseline (CPU). `evaluate.py` still uses the earlier 5-fold design and will be rewritten for the split by photo date |

## Running on each platform

All platforms run the same `train_facescore.py` on the same data file, so results can be mixed.

**Kaggle** (main route; 30 free GPU hours a week):
```
python build_runners.py kaggle <kaggle_user> pilot 0              # pilot, one GPU
python build_runners.py kaggle <kaggle_user> final 0,1,2,3,4 5,6,7,8,9   # ensemble, both GPUs
kaggle kernels push -p kaggle/<slug>
kaggle kernels output <kaggle_user>/<slug> -p results/
```
A run that stops early can be continued: build the same stage with
`--resume-from <kaggle_user>/<old slug>`. Finished seeds are copied in and skipped.

**Colab**: open `FaceScore_wiki_colab.ipynb`, choose a T4 GPU, set `STAGE` and `SEEDS`, run all.
Rerun after a disconnect: it resumes from the checkpoint on Google Drive.

**Hugging Face Jobs** (needs a PRO account or credits; a free account gets 402):
```
hf upload <user>/facescore-wiki wiki_survival.csv wiki_split.csv --repo-type dataset --private
hf jobs uv run train_facescore.py --flavor t4-small --timeout 12h --secrets HF_TOKEN -- \
    --csv hf://datasets/<user>/facescore-wiki/wiki_split.csv --stage final --seeds 0,1 \
    --out-repo <user>/facescore-wiki-runs --preresize 340
```
With `--out-repo`, finished seeds are uploaded and skipped by later runs on any platform.
