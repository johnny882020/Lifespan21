# FaceScore replication on IMDB-WIKI

Scripts for testing the FaceScore approach (Heckenbach et al., Nature Communications 2026,
https://github.com/scheibye-knudsen-lab/facescore) on the public IMDB-WIKI face set,
with death dates from Wikidata.

| File | Purpose |
|---|---|
| `build_dataset.py` | Filters IMDB-WIKI as in the paper, matches people to Wikidata by name and exact birth date, writes the survival table |
| `embed.py` | Frozen image embeddings (DINOv2, CLIP, EfficientNet-B3) on CPU |
| `evaluate.py` | 5-fold Cox models: baseline (age, sex, photo year) vs. baseline + face; C-index, time-dependent AUC, bootstrap CIs, confusion matrices |
| `train_hf.py` | Fine-tunes `google/efficientnet-b3` with a Cox loss. Modes `paper` and `improved`; epoch checkpoints and resume |
| `build_notebook.py` | Builds a self-contained Google Colab notebook that embeds `train_hf.py` and the survival table |

## Running `train_hf.py`

Google Colab (current choice): use the notebook made by `build_notebook.py`.

Hugging Face Jobs (kept for later; needs a PRO account or prepaid credits, as a free
account gets 402 Payment Required):

```
hf jobs uv run train_hf.py --flavor a10g-small --timeout 6h --secrets HF_TOKEN -- \
    --csv hf://datasets/<user>/facescore-wiki/wiki_survival.csv \
    --out-repo <user>/facescore-wiki-runs --mode paper
```

Any machine with a GPU: `uv run train_hf.py --csv wiki_survival.csv --mode paper --folds 0 --ckpt-dir ckpt`.

All runs use the same 5 folds (StratifiedKFold, seed 0, same CSV row order), so results
from every runner are comparable with `evaluate.py`.
