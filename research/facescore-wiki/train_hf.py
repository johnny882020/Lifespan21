# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch>=2.4", "torchvision>=0.19", "transformers>=4.44", "huggingface_hub>=0.25",
#   "pandas", "numpy", "scikit-learn", "lifelines", "pillow",
# ]
# ///
"""Fine-tune google/efficientnet-b3 for survival (Cox / DeepSurv) on IMDB-WIKI faces.

Replicates the training recipe of Heckenbach et al., Nat Commun 2026 (FaceScore) and adds
two optional fixes. Produces out-of-fold risk scores for the same 5 folds as the local
frozen-embedding evaluation, so the numbers are directly comparable.

Run on Hugging Face Jobs, for example:
  hf jobs uv run train_hf.py --flavor a10g-small --timeout 6h --secrets HF_TOKEN -- \
      --csv hf://datasets/<user>/facescore-wiki/wiki_survival.csv \
      --out-repo <user>/facescore-wiki-runs --mode paper
  hf jobs uv run train_hf.py ... -- --mode improved

Modes
  paper     : EfficientNet-B3, 299 px, stretch to square, batch 32, 40 epochs, Adam lr 5e-4,
              dropout 0.3, augmentation as in the paper, last-epoch weights.
  improved  : same backbone, but keeps aspect ratio (pad), batch 96 for larger Cox risk sets,
              cosine LR with warm-up, lower LR for the backbone, 30 epochs.
"""
import argparse, io, json, math, os, tarfile, time, urllib.request
from pathlib import Path

import numpy as np, pandas as pd, torch
from torch import nn
from PIL import Image, ImageOps
from torchvision import transforms as T
from sklearn.model_selection import StratifiedKFold
from lifelines.utils import concordance_index
from transformers import EfficientNetModel

WIKI_TAR = "https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/static/wiki_crop.tar"
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, help="local path, http(s) URL or hf://datasets/<repo>/<file>")
    p.add_argument("--mode", choices=["paper", "improved"], default="paper")
    p.add_argument("--folds", default="0,1,2,3,4")
    p.add_argument("--epochs", type=int)
    p.add_argument("--bs", type=int, help="override batch size")
    p.add_argument("--limit", type=int, default=0, help="use only N rows (smoke test)")
    p.add_argument("--data-dir", default="/tmp/wiki")
    p.add_argument("--out-dir", default="/tmp/out")
    p.add_argument("--out-repo", default="", help="HF dataset repo to upload results to (private)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--ckpt-dir", default="", help="save a checkpoint every epoch and resume from it (e.g. Google Drive)")
    p.add_argument("--preresize", type=int, default=0, help="shrink images once so the longer side is N px (speeds up weak CPUs)")
    return p.parse_args()


CFG = {
    "paper": dict(size=299, keep_aspect=False, bs=32, epochs=40, lr=5e-4, backbone_lr_mult=1.0, warmup=0, cosine=False),
    "improved": dict(size=300, keep_aspect=True, bs=96, epochs=30, lr=1e-3, backbone_lr_mult=0.1, warmup=2, cosine=True),
}


def read_csv(src):
    if src.startswith("hf://datasets/"):
        from huggingface_hub import hf_hub_download
        rest = src[len("hf://datasets/"):].split("/")
        return pd.read_csv(hf_hub_download("/".join(rest[:2]), "/".join(rest[2:]), repo_type="dataset"))
    return pd.read_csv(src)


def preresize(root, paths, n):
    """write a shrunk copy of every image once; returns the new root"""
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


class Pad:
    """resize the longer side and pad to a square, keeping the face's proportions"""
    def __init__(self, size):
        self.size = size

    def __call__(self, im):
        im = ImageOps.contain(im, (self.size, self.size))
        canvas = Image.new("RGB", (self.size, self.size), (0, 0, 0))
        canvas.paste(im, ((self.size - im.width) // 2, (self.size - im.height) // 2))
        return canvas


def transforms(c, train):
    first = Pad(c["size"]) if c["keep_aspect"] else T.Resize((c["size"], c["size"]))
    if not train:
        return T.Compose([first, T.ToTensor(), T.Normalize(MEAN, STD)])
    return T.Compose([first, T.RandomRotation(20),
                      T.ColorJitter(0.2, 0.2, 0.2, 0.2),
                      T.RandomResizedCrop(c["size"], scale=(0.8, 1.0)),
                      T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(MEAN, STD)])


class DS(torch.utils.data.Dataset):
    def __init__(self, root, df, tf):
        self.root, self.df, self.tf = root, df.reset_index(drop=True), tf

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        with Image.open(self.root / r.path) as im:
            x = self.tf(im.convert("RGB"))
        return x, torch.tensor(float(r.event)), torch.tensor(float(r.duration_days)), i


class Net(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        self.backbone = EfficientNetModel.from_pretrained("google/efficientnet-b3")
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.backbone.config.hidden_dim, 1))

    def forward(self, x):
        return self.head(self.backbone(pixel_values=x).pooler_output).squeeze(-1)


def cox_loss(risk, event, time_):
    """negative Cox partial log-likelihood (Breslow), averaged over events in the batch"""
    order = torch.argsort(time_, descending=True)
    r, e = risk[order], event[order]
    ll = r - torch.logcumsumexp(r, 0)
    return -(ll * e).sum() / e.sum().clamp(min=1.0)


def run_fold(k, tr_df, te_df, root, c, args, dev, ckpt=None):
    torch.manual_seed(k)
    net = Net().to(dev)
    groups = [{"params": net.backbone.parameters(), "lr": c["lr"] * c["backbone_lr_mult"]},
              {"params": net.head.parameters(), "lr": c["lr"]}]
    opt = torch.optim.Adam(groups, weight_decay=1e-4)
    dl = torch.utils.data.DataLoader(DS(root, tr_df, transforms(c, True)), batch_size=c["bs"], shuffle=True,
                                     num_workers=args.workers, pin_memory=True, drop_last=len(tr_df) > c["bs"], persistent_workers=True)
    steps = c["epochs"] * len(dl)
    warm = c["warmup"] * len(dl)

    def lr_at(s):
        if s < warm:
            return (s + 1) / warm
        if c["cosine"]:
            return 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
        return 1.0

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    step, start = 0, 0
    if ckpt is not None and ckpt.exists():
        st = torch.load(ckpt, map_location=dev, weights_only=False)
        net.load_state_dict(st["net"]); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"])
        start = st["epoch"]; step = start * len(dl)
        torch.set_rng_state(st["rng"])
        print(f"fold {k}: resumed from checkpoint after epoch {start}", flush=True)
    for ep in range(start, c["epochs"]):
        net.train(); t0 = time.time(); tot = 0.0
        for x, e, t, _ in dl:
            x, e, t = x.to(dev, non_blocking=True), e.to(dev), t.to(dev)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                risk = net(x).float()
            loss = cox_loss(risk, e, t)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item(); step += 1
        print(f"fold {k} epoch {ep + 1}/{c['epochs']} loss {tot / max(1, len(dl)):.4f} {time.time() - t0:.0f}s", flush=True)
        if ckpt is not None:
            tmp = ckpt.with_suffix(".tmp")
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "epoch": ep + 1, "rng": torch.get_rng_state()}, tmp)
            tmp.replace(ckpt)
    # last-epoch weights, as in the paper (no selection on held-out data)
    net.eval()
    tdl = torch.utils.data.DataLoader(DS(root, te_df, transforms(c, False)), batch_size=128, num_workers=args.workers)
    out = np.zeros(len(te_df))
    with torch.inference_mode():
        for x, _, _, i in tdl:
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                out[i.numpy()] = net(x.to(dev)).float().cpu().numpy()
    ci = concordance_index(te_df.duration_days, -out, te_df.event)
    print(f"fold {k} held-out C-index {ci:.4f}", flush=True)
    return out, ci


def main():
    args = get_args()
    c = dict(CFG[args.mode])
    if args.epochs:
        c["epochs"] = args.epochs
    if args.bs:
        c["bs"] = args.bs
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "", "config", c, flush=True)
    df = read_csv(args.csv)
    # identical folds to the local evaluation (same CSV row order, same seed)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(df, df.event))
    if args.limit:
        df = df.iloc[:args.limit].copy()
        folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(df, df.event))
    root = ensure_images(args.data_dir)
    if args.preresize:
        root = preresize(root, df.path.tolist(), args.preresize)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    risk = np.full(len(df), np.nan); summary = {"mode": args.mode, "config": c, "fold_c": {}}
    for k in [int(f) for f in args.folds.split(",")]:
        tr, te = folds[k]
        done_f = out_dir / f"oof_{args.mode}_fold{k}.csv"
        if done_f.exists():
            print(f"fold {k} already finished: {done_f}", flush=True)
            continue
        ckpt = None
        if args.ckpt_dir:
            Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)
            ckpt = Path(args.ckpt_dir) / f"ckpt_{args.mode}_fold{k}.pt"
        r, ci = run_fold(k, df.iloc[tr], df.iloc[te], root, c, args, dev, ckpt)
        risk[te] = r; summary["fold_c"][k] = ci
        pd.DataFrame({"qid": df.qid.iloc[te].values, "risk": r}).to_csv(done_f, index=False)
        if ckpt is not None and ckpt.exists():
            ckpt.unlink()
        pd.DataFrame({"qid": df.qid, "risk": risk}).to_csv(out_dir / f"oof_{args.mode}.csv", index=False)
        (out_dir / f"summary_{args.mode}.json").write_text(json.dumps(summary, indent=1))
        if args.out_repo:
            from huggingface_hub import HfApi
            api = HfApi(); api.create_repo(args.out_repo, repo_type="dataset", private=True, exist_ok=True)
            api.upload_folder(folder_path=str(out_dir), repo_id=args.out_repo, repo_type="dataset",
                              commit_message=f"{args.mode} fold {k}")
    print("done", summary, flush=True)


if __name__ == "__main__":
    main()
