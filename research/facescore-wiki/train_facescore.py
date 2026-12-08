# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch>=2.4", "torchvision>=0.19", "transformers>=4.44", "huggingface_hub>=0.25",
#   "pandas", "numpy", "lifelines", "pillow",
# ]
# ///
"""FaceScore on Wiki: train the paper's mortality model with a split by photo date (see PLAN.md).

One script for every GPU platform (Colab, Kaggle, Hugging Face Jobs, any Linux box).
The data file must have the columns path, qid, event, duration_days, photo_year, split
(train/test) and pilot_role (fit/check/blank), as written by build_dataset.py.

Stages
  pilot    : train on pilot_role=fit (photos up to 2009), score pilot_role=check (2010-2011)
             after every epoch. Learning curves for the over/under-fitting checks. Test never used.
  final    : train on split=train (photos up to 2011), last-epoch weights, predict train and test.
             One model per seed; the paper's ensemble is seeds 0-9.
  shuffled : as final, but survival times shuffled across training people (leakage control).
  era      : as final, but trained only on photos from 1990 on (old-photo control).

Recipe (mode paper, from the paper's Methods): EfficientNet-B3 (ImageNet), 299 px, Cox partial
likelihood (DeepSurv), 40 fixed epochs, Adam lr 5e-4, weight decay 1e-4, batch 32, dropout 0.3,
rotation 0-20, crop 80-100%, flip, colour jitter 0.2, ImageNet normalisation.

Examples
  python train_facescore.py --csv wiki_split.csv --stage pilot --seeds 0
  python train_facescore.py --csv wiki_split.csv --stage final --seeds 0,1,2,3,4
  hf jobs uv run train_facescore.py --flavor t4-small --timeout 12h --secrets HF_TOKEN -- \
      --csv hf://datasets/<user>/facescore-wiki/wiki_split.csv --stage final --seeds 0,1 \
      --out-repo <user>/facescore-wiki-runs

Outputs in --out-dir (and in the --out-repo HF dataset if given; finished seeds found there are
skipped, so a run can continue on another machine):
  pred_<stage>_<mode>_seed<k>.csv    qid, split/pilot_role, risk
  curves_<stage>_<mode>_seed<k>.csv  per-epoch training loss (and check-set loss / C-index for pilot)
  run_<stage>_<mode>_seed<k>.json    config, timings, data hash, versions
"""
import argparse, hashlib, json, math, os, platform, random, tarfile, time, urllib.request
from pathlib import Path

import numpy as np, pandas as pd, torch
from torch import nn
from PIL import Image, ImageOps
from torchvision import transforms as T
from lifelines.utils import concordance_index
from transformers import EfficientNetModel

WIKI_TAR = "https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/static/wiki_crop.tar"
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
CFG = {
    "paper": dict(size=299, keep_aspect=False, bs=32, epochs=40, lr=5e-4, wd=1e-4, dropout=0.3,
                  backbone_lr_mult=1.0, warmup=0, cosine=False),
    # not part of the plan's primary analysis; kept for later comparison
    "improved": dict(size=300, keep_aspect=True, bs=96, epochs=30, lr=1e-3, wd=1e-4, dropout=0.3,
                     backbone_lr_mult=0.1, warmup=2, cosine=True),
}


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, help="local path, http(s) URL or hf://datasets/<repo>/<file>")
    p.add_argument("--stage", choices=["pilot", "final", "shuffled", "era"], default="final")
    p.add_argument("--seeds", default="0", help="comma list, one model per seed")
    p.add_argument("--mode", choices=list(CFG), default="paper")
    p.add_argument("--epochs", type=int, help="override (smoke tests only)")
    p.add_argument("--bs", type=int, help="override batch size (smoke tests only)")
    p.add_argument("--limit", type=int, default=0, help="use N random rows (smoke test)")
    p.add_argument("--data-dir", default="/tmp/wiki", help="where wiki_crop/ is or will be downloaded")
    p.add_argument("--out-dir", default="/tmp/out")
    p.add_argument("--ckpt-dir", default="", help="checkpoint every epoch and resume from it")
    p.add_argument("--out-repo", default="", help="private HF dataset repo for results (needs HF_TOKEN)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--preresize", type=int, default=0, help="shrink images once to N px on the longer side")
    return p.parse_args()


# ---------------------------------------------------------------- data
def read_csv(src):
    if src.startswith("hf://datasets/"):
        from huggingface_hub import hf_hub_download
        rest = src[len("hf://datasets/"):].split("/")
        src = hf_hub_download("/".join(rest[:2]), "/".join(rest[2:]), repo_type="dataset")
    df = pd.read_csv(src, keep_default_na=False)
    need = {"path", "qid", "event", "duration_days", "photo_year", "split", "pilot_role"}
    miss = need - set(df.columns)
    if miss:
        raise SystemExit(f"data file lacks columns {sorted(miss)}: rebuild it with build_dataset.py")
    return df


def file_hash(df):
    return hashlib.sha256(df[["qid", "event", "duration_days", "split"]].to_csv(index=False).encode()).hexdigest()[:16]


def ensure_images(data_dir):
    root = Path(data_dir) / "wiki_crop"
    if (root / "00").exists():
        return root
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    tar = Path(data_dir) / "wiki_crop.tar"
    if not tar.exists():
        print("downloading", WIKI_TAR, flush=True)
        urllib.request.urlretrieve(WIKI_TAR, tar)
    with tarfile.open(tar) as t:
        t.extractall(data_dir, filter="data")
    return root


def preresize(root, paths, n):
    small = root.parent / f"wiki_small{n}"
    todo = [p for p in paths if not (small / p).exists()]
    if todo:
        print(f"pre-resizing {len(todo)} images to {n}px", flush=True)
        from concurrent.futures import ThreadPoolExecutor

        def one(p):
            (small / p).parent.mkdir(parents=True, exist_ok=True)
            with Image.open(root / p) as im:
                im = im.convert("RGB"); im.thumbnail((n, n)); im.save(small / p, quality=95)
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(one, todo))
    return small


class Pad:
    def __init__(self, size):
        self.size = size

    def __call__(self, im):
        im = ImageOps.contain(im, (self.size, self.size))
        canvas = Image.new("RGB", (self.size, self.size))
        canvas.paste(im, ((self.size - im.width) // 2, (self.size - im.height) // 2))
        return canvas


def transforms(c, train):
    first = Pad(c["size"]) if c["keep_aspect"] else T.Resize((c["size"], c["size"]))
    if not train:
        return T.Compose([first, T.ToTensor(), T.Normalize(MEAN, STD)])
    return T.Compose([first, T.RandomRotation(20), T.ColorJitter(0.2, 0.2, 0.2, 0.2),
                      T.RandomResizedCrop(c["size"], scale=(0.8, 1.0)), T.RandomHorizontalFlip(),
                      T.ToTensor(), T.Normalize(MEAN, STD)])


class DS(torch.utils.data.Dataset):
    def __init__(self, root, df, tf):
        self.root, self.tf = root, tf
        self.paths = df.path.tolist()
        self.event = torch.tensor(df.event.values, dtype=torch.float32)
        self.time = torch.tensor(df.duration_days.values, dtype=torch.float32)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.root / self.paths[i]) as im:
            x = self.tf(im.convert("RGB"))
        return x, self.event[i], self.time[i], i


# ---------------------------------------------------------------- model
class Net(nn.Module):
    def __init__(self, dropout):
        super().__init__()
        self.backbone = EfficientNetModel.from_pretrained("google/efficientnet-b3")
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.backbone.config.hidden_dim, 1))

    def forward(self, x):
        return self.head(self.backbone(pixel_values=x).pooler_output).squeeze(-1)


def cox_loss(risk, event, time_):
    """negative Cox partial log-likelihood (Breslow), averaged over the events in the batch"""
    order = torch.argsort(time_, descending=True)
    r, e = risk[order], event[order]
    return -((r - torch.logcumsumexp(r, 0)) * e).sum() / e.sum().clamp(min=1.0)


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def predict(net, root, df, c, args, dev):
    dl = torch.utils.data.DataLoader(DS(root, df, transforms(c, False)), batch_size=128, num_workers=args.workers)
    out = np.zeros(len(df)); net.eval()
    with torch.inference_mode():
        for x, _, _, i in dl:
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                out[i.numpy()] = net(x.to(dev, non_blocking=True)).float().cpu().numpy()
    return out


def cindex(df, risk):
    return float(concordance_index(df.duration_days, -risk, df.event)) if df.event.sum() else float("nan")


# ---------------------------------------------------------------- one model
def train_one(seed, tr, checks, root, c, args, dev, ckpt, curves_f):
    """checks: dict name -> dataframe scored after every epoch (pilot only)"""
    seed_all(seed)
    net = Net(c["dropout"]).to(dev)
    opt = torch.optim.Adam([{"params": net.backbone.parameters(), "lr": c["lr"] * c["backbone_lr_mult"]},
                            {"params": net.head.parameters(), "lr": c["lr"]}], weight_decay=c["wd"])
    g = torch.Generator(); g.manual_seed(seed)
    dl = torch.utils.data.DataLoader(DS(root, tr, transforms(c, True)), batch_size=c["bs"], shuffle=True,
                                     generator=g, num_workers=args.workers, pin_memory=True,
                                     drop_last=len(tr) > c["bs"], persistent_workers=args.workers > 0)
    steps, warm = c["epochs"] * len(dl), c["warmup"] * len(dl)

    def lr_at(s):
        if s < warm:
            return (s + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))) if c["cosine"] else 1.0

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    start, rows = 0, []
    if ckpt and ckpt.exists():
        st = torch.load(ckpt, map_location=dev, weights_only=False)
        net.load_state_dict(st["net"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"]); start, rows = st["epoch"], st["rows"]
        torch.set_rng_state(st["rng"]); g.set_state(st["gen"])
        print(f"seed {seed}: resumed after epoch {start}", flush=True)
    for ep in range(start, c["epochs"]):
        net.train(); t0 = time.time(); tot = 0.0
        for x, e, t, _ in dl:
            x, e, t = x.to(dev, non_blocking=True), e.to(dev), t.to(dev)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                risk = net(x).float()
            loss = cox_loss(risk, e, t)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        row = {"epoch": ep + 1, "train_loss": tot / max(1, len(dl)), "seconds": round(time.time() - t0)}
        for name, d in checks.items():
            r = predict(net, root, d, c, args, dev)
            row[f"{name}_c"] = cindex(d, r)
            with torch.no_grad():
                row[f"{name}_loss"] = float(cox_loss(torch.tensor(r), torch.tensor(d.event.values, dtype=torch.float32),
                                                     torch.tensor(d.duration_days.values, dtype=torch.float32)))
        rows.append(row)
        print(f"seed {seed} " + " ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)
        pd.DataFrame(rows).to_csv(curves_f, index=False)
        if ckpt:
            tmp = ckpt.with_suffix(".tmp")
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "epoch": ep + 1, "rows": rows,
                        "rng": torch.get_rng_state(), "gen": g.get_state()}, tmp)
            tmp.replace(ckpt)
    return net, rows


# ---------------------------------------------------------------- stages
def stage_sets(df, stage, seed):
    """returns (training rows, rows to predict at the end, per-epoch check sets)"""
    if stage == "pilot":
        tr, check = df[df.pilot_role == "fit"], df[df.pilot_role == "check"]
        sub = tr.sample(min(len(tr), 2000), random_state=seed)  # training-set fit, same rows every epoch
        return tr, pd.concat([tr, check]), {"check": check, "train_sample": sub}
    tr = df[df.split == "train"]
    if stage == "era":
        tr = tr[tr.photo_year >= 1990]
    if stage == "shuffled":
        rng = np.random.default_rng(1000 + seed)
        perm = rng.permutation(len(tr))
        tr = tr.copy()
        tr[["event", "duration_days"]] = tr[["event", "duration_days"]].values[perm]
    return tr, df, {}


def sync_from_hub(repo, out_dir):
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(repo, repo_type="dataset", local_dir=str(out_dir), allow_patterns=["pred_*", "curves_*", "run_*"])
    except Exception as ex:  # repo may not exist yet
        print("no earlier results on the Hub:", type(ex).__name__, flush=True)


def push_to_hub(repo, out_dir, msg):
    from huggingface_hub import HfApi
    api = HfApi(); api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(folder_path=str(out_dir), repo_id=repo, repo_type="dataset", commit_message=msg,
                      allow_patterns=["pred_*", "curves_*", "run_*"])


def main():
    args = get_args()
    c = dict(CFG[args.mode])
    if args.epochs:
        c["epochs"] = args.epochs
    if args.bs:
        c["bs"] = args.bs
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
    gpu = torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"
    df = read_csv(args.csv)
    if args.limit:
        df = df.sample(args.limit, random_state=0).sort_index()
    h = file_hash(df)
    print(f"device {gpu} | stage {args.stage} | mode {args.mode} | {len(df)} rows, hash {h} | {c}", flush=True)
    root = ensure_images(args.data_dir)
    if args.preresize:
        root = preresize(root, df.path.tolist(), args.preresize)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    if args.out_repo:
        sync_from_hub(args.out_repo, out_dir)
    for seed in [int(s) for s in args.seeds.split(",")]:
        tag = f"{args.stage}_{args.mode}_seed{seed}"
        pred_f = out_dir / f"pred_{tag}.csv"
        if pred_f.exists():
            print(f"{tag} already finished", flush=True)
            continue
        ckpt = None
        if args.ckpt_dir:
            Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)
            ckpt = Path(args.ckpt_dir) / f"ckpt_{tag}.pt"
        tr, pred_rows, checks = stage_sets(df, args.stage, seed)
        print(f"{tag}: training on {len(tr)} people, {int(tr.event.sum())} deaths", flush=True)
        t0 = time.time()
        net, rows = train_one(seed, tr, checks, root, c, args, dev, ckpt, out_dir / f"curves_{tag}.csv")
        risk = predict(net, root, pred_rows, c, args, dev)  # last-epoch weights, as in the paper
        role = pred_rows.pilot_role if args.stage == "pilot" else pred_rows.split
        pd.DataFrame({"qid": pred_rows.qid.values, "role": role.values, "risk": risk}).to_csv(pred_f, index=False)
        summ = {"stage": args.stage, "mode": args.mode, "seed": seed, "config": c, "data_hash": h,
                "n_train": len(tr), "train_deaths": int(tr.event.sum()), "gpu": gpu,
                "hours": round((time.time() - t0) / 3600, 3), "torch": torch.__version__,
                "python": platform.python_version(), "last_epoch": rows[-1] if rows else None}
        # test-set metrics are left to the evaluation step: the test years are scored once, at the end
        for name in ("train", "fit", "check"):
            m = (role == name).values
            if m.any():
                summ[f"c_{name}"] = cindex(pred_rows[m], risk[m])
        (out_dir / f"run_{tag}.json").write_text(json.dumps(summ, indent=1))
        print("finished", json.dumps(summ), flush=True)
        if ckpt and ckpt.exists():
            ckpt.unlink()
        if args.out_repo:
            push_to_hub(args.out_repo, out_dir, f"{tag}")


if __name__ == "__main__":
    main()
