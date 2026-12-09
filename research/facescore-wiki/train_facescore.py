# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch>=2.4", "torchvision>=0.19", "timm>=1.0.9", "huggingface_hub>=0.25",
#   "pandas", "numpy", "pillow",
# ]
# ///
"""FaceScore on Wiki: train the paper's mortality model with a split by photo date (see PLAN.md).

One script for every GPU platform (Colab, Kaggle, Hugging Face Jobs, any Linux box).
The data file needs the columns path, qid, event, duration_days, photo_year, age, gender, split
(train/test) and pilot_role (fit/check/blank), as written by build_dataset.py.

Stages
  pilot    : train on pilot_role=fit (photos up to 2009); after every epoch score pilot_role=check
             (2010-2011) and a fixed training sample. Learning curves only; the test years are not used.
  final    : train on split=train (photos up to 2011), predict everyone. One model per seed (paper: 0-9).
  shuffled : as final, with survival times shuffled across training people (checks the evaluation
             pipeline: its test C-index must be about 0.5).
  era      : as final, trained only on photos from 1990 on (old-photo control).

Recipe (the paper's Methods and the authors' code): timm EfficientNet-B3 (ImageNet), dropout 0.3 before
the output, 299 px square resize, Cox partial likelihood summed over events (DeepSurv, as the authors'
code), 40 fixed epochs, Adam lr 5e-4, weight decay 1e-4, batch 32, rotation 0-20, crop 80-100%, flip,
colour jitter 0.2, ImageNet normalisation. Predictions are also saved at epochs 16 and 20 (the authors'
code trains 50 epochs on a 40% sample each, i.e. 20 passes); epoch 40 is the primary result.

Runs are seeded but not bit-for-bit reproducible (cuDNN autotuning, resumed data-loader workers).

Outputs in --out-dir, tagged with a run hash of data + config (a different data file or setting never
reuses an old checkpoint or result):
  pred_<tag>_ep<N>.csv   qid, role, risk          curves_<tag>.csv   per-epoch log
  run_<tag>.json         config, hashes, timings, versions
"""
import argparse, hashlib, json, math, platform, random, tarfile, time, urllib.request, warnings
from pathlib import Path

import numpy as np, pandas as pd, torch, timm
from torch import nn
from PIL import Image, ImageOps
from torchvision import transforms as T

warnings.filterwarnings("ignore")
WIKI_TAR = "https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/static/wiki_crop.tar"
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
BACKBONE = "efficientnet_b3.ra2_in1k"   # timm's default efficientnet_b3 weights (the authors used timm 1.0.9)
SAVE_EPOCHS = (16, 20, 40)
CFG = {
    "paper": dict(size=299, keep_aspect=False, bs=32, epochs=40, lr=5e-4, wd=1e-4, dropout=0.3,
                  backbone_lr_mult=1.0, warmup=0, cosine=False),
    # not part of the pre-registered analysis; kept for later comparison
    "improved": dict(size=300, keep_aspect=True, bs=96, epochs=30, lr=1e-3, wd=1e-4, dropout=0.3,
                     backbone_lr_mult=0.1, warmup=2, cosine=True),
}
COLS = ["path", "qid", "event", "duration_days", "photo_year", "age", "gender", "split", "pilot_role"]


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
    p.add_argument("--work-dir", default="", help="writable folder for shrunk images (default: next to the images)")
    p.add_argument("--weights", default="", help="local timm weights file (for machines without internet)")
    return p.parse_args()


def sha(x):
    return hashlib.sha256(x.encode() if isinstance(x, str) else x).hexdigest()[:10]


# ---------------------------------------------------------------- data
def read_csv(src):
    if src.startswith("hf://datasets/"):
        from huggingface_hub import hf_hub_download
        rest = src[len("hf://datasets/"):].split("/")
        src = hf_hub_download("/".join(rest[:2]), "/".join(rest[2:]), repo_type="dataset")
    df = pd.read_csv(src, keep_default_na=False, na_values={"gender": [""], "age": [""]})
    miss = set(COLS) - set(df.columns)
    if miss:
        raise SystemExit(f"data file lacks columns {sorted(miss)}: rebuild it with build_dataset.py")
    return df[COLS]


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


def check_images(root, paths):
    missing = [p for p in paths if not (root / p).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} images missing under {root}, e.g. {missing[:3]}")


def preresize(root, paths, n, work_dir=""):
    small = (Path(work_dir) if work_dir else root.parent) / f"wiki_small{n}"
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


# ---------------------------------------------------------------- model and loss
def make_net(dropout, weights=""):
    """as the authors' get_model: timm backbone, drop_rate before a new 1-output linear head"""
    extra = {"pretrained_cfg_overlay": {"file": weights}} if weights else {}
    return timm.create_model(BACKBONE, pretrained=True, drop_rate=dropout, num_classes=1, **extra)


def cox_loss(risk, event, time_):
    """negative Cox partial log-likelihood, summed over events (the authors' CoxPHLoss).
    Tied times are ordered arbitrarily (ties are rare here)."""
    order = torch.argsort(time_, descending=True)
    r, e = risk[order], event[order]
    return -((r - torch.logcumsumexp(r, 0)) * e).sum()


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def predict(net, root, df, c, args, dev):
    dl = torch.utils.data.DataLoader(DS(root, df, transforms(c, False)), batch_size=128, num_workers=args.workers)
    out = np.zeros(len(df)); net.eval()
    with torch.inference_mode():
        for x, _, _, i in dl:  # scoring in full fp32: fp16 outputs overflowed to inf in pilot v1
            out[i.numpy()] = net(x.to(dev, non_blocking=True)).float().squeeze(-1).cpu().numpy()
    return out


def forward_risk(net, x, dev):
    """training forward: backbone in fp16 autocast, head (pool, dropout, linear) in fp32 so the risk cannot overflow"""
    with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
        f = net.forward_features(x)
    return net.forward_head(f.float()).float().squeeze(-1)


def harrell_c(time_, event, risk):
    """Harrell's C (higher risk = earlier death); tied risks count 1/2, tied times are not comparable"""
    t, e, r = (np.asarray(a, dtype=float) for a in (time_, event, risk))
    num = den = 0.0
    for i in np.flatnonzero(e == 1):
        later = t > t[i]
        den += later.sum()
        num += (r[i] > r[later]).sum() + 0.5 * (r[i] == r[later]).sum()
    return float(num / den) if den else float("nan")


def cindex(df, risk):
    return harrell_c(df.duration_days.values, df.event.values, risk)


def cox_fit(X, time_, event, iters=50, ridge=1e-4):
    """small Newton-Raphson Cox fit with step halving (tied times in arbitrary order; ties are rare).
    Returns coefficients, standard errors, linear predictor."""
    X = X - X.mean(0); order = np.argsort(-time_, kind="stable"); Xs, e = X[order], event[order].astype(float)

    def parts(b):
        eta = Xs @ b; c = eta.max(); w = np.exp(eta - c); W = np.cumsum(w)
        ll = (e * (eta - c - np.log(W))).sum() - 0.5 * ridge * b @ b
        m = np.cumsum(w[:, None] * Xs, 0) / W[:, None]
        grad = (e[:, None] * (Xs - m)).sum(0) - ridge * b
        S = np.cumsum(w[:, None, None] * Xs[:, :, None] * Xs[:, None, :], 0) / W[:, None, None]
        H = (e[:, None, None] * (S - m[:, :, None] * m[:, None, :])).sum(0) + ridge * np.eye(len(b))
        return ll, grad, H

    b = np.zeros(X.shape[1]); ll, grad, H = parts(b)
    for _ in range(iters):
        step = np.linalg.solve(H, grad); t = 1.0
        while True:
            ll_new, g_new, H_new = parts(b + t * step)
            if ll_new >= ll - 1e-10 or t < 1e-6:
                break
            t /= 2
        b = b + t * step; done = abs(ll_new - ll) < 1e-9; ll, grad, H = ll_new, g_new, H_new
        if done:
            break
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return b, se, X @ b


def normal_scores(x):
    """Blom-type normal scores of the ranks (ties get their average rank)"""
    r = pd.Series(x).rank(method="average").values
    p = (r - 0.375) / (len(x) + 0.25)
    return (np.sqrt(2) * torch.special.erfinv(torch.tensor(2 * p - 1, dtype=torch.float64))).numpy()


def monitor(d, risk):
    """size-independent pilot metrics on a scored set:
    gain = mean partial log-likelihood gain per event over a null model (risk 0), in random batches of 32;
    c = face C-index; c_age = age-only C; c_age_face = C of a Cox model age(+sex) + face fitted on this set
    (descriptive only); hr_sd = hazard ratio per SD of face score adjusted for age and sex."""
    risk = np.asarray(risk, dtype=float); ok = np.isfinite(risk)
    out = {"n_nonfinite": int((~ok).sum())}
    if not ok.all():  # metrics on finite scores only; the count is logged and flagged by the watcher
        d, risk = d[ok], risk[ok]
    sd = float(risk.std()); med = float(np.median(risk))
    out.update({"risk_sd": sd, "risk_max_abs": float(np.abs(risk).max()),
                "risk_p01": float(np.percentile(risk, 1)), "risk_p99": float(np.percentile(risk, 99)),
                # pre-declared switch: the rules use the rank-based HR when this exceeds 10
                "risk_max_dev_sd": float(np.abs(risk - med).max() / (sd + 1e-12)),
                "c": cindex(d, risk), "c_age": cindex(d, d.age.values)})
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(d)); gains, ev = 0.0, 0.0
    r_all = torch.tensor(risk, dtype=torch.float32)
    e_all = torch.tensor(d.event.values, dtype=torch.float32)
    t_all = torch.tensor(d.duration_days.values, dtype=torch.float32)
    for j in range(0, len(idx) - 31, 32):
        b = idx[j:j + 32]
        gains += float(cox_loss(torch.zeros(32), e_all[b], t_all[b]) - cox_loss(r_all[b], e_all[b], t_all[b]))
        ev += float(e_all[b].sum())
    out["gain"] = gains / max(ev, 1.0)
    try:
        age = d.age.values.astype(float)
        X = np.column_stack([age / 10, (age - 50) ** 2 / 1000, d.gender.fillna(0.5).values.astype(float),
                             (risk - risk.mean()) / (risk.std() + 1e-9)])
        b, se, lp = cox_fit(X, d.duration_days.values.astype(float), d.event.values)
        out["c_age_face"] = cindex(d, lp)
        out["hr_sd"] = float(np.exp(b[-1]))
        out["hr_sd_z"] = float(b[-1] / se[-1])
        out["log_hr_sd"] = float(b[-1]); out["log_hr_sd_se"] = float(se[-1])
        # rank-based twin: face score replaced by its normal scores, immune to a few extreme outputs
        X[:, -1] = normal_scores(risk)
        b, se, _ = cox_fit(X, d.duration_days.values.astype(float), d.event.values)
        out["log_hr_sd_rank"] = float(b[-1]); out["log_hr_sd_rank_se"] = float(se[-1])
        out["hr_sd_rank_z"] = float(b[-1] / se[-1])
    except Exception as ex:
        out["cox_error"] = type(ex).__name__
    return out


# ---------------------------------------------------------------- one model
def train_one(seed, tr, pred_rows, role, checks, root, c, args, dev, ckpt, tag, out_dir, run_hash):
    seed_all(seed)
    net = make_net(c["dropout"], args.weights).to(dev)
    head = list(net.get_classifier().parameters())
    head_ids = {id(p) for p in head}
    body = [p for p in net.parameters() if id(p) not in head_ids]
    opt = torch.optim.Adam([{"params": body, "lr": c["lr"] * c["backbone_lr_mult"]},
                            {"params": head, "lr": c["lr"]}], weight_decay=c["wd"])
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
# >>> hash-neutral: resume fix only (RNG states must be CPU ByteTensors; map_location moved them to the GPU)
        st["rng"], st["gen"] = st["rng"].cpu(), st["gen"].cpu()
        if st.get("cuda_rng") is not None:
            st["cuda_rng"] = [t.cpu() for t in st["cuda_rng"]]
# <<< hash-neutral
        if st.get("run_hash") != run_hash:
            raise SystemExit(f"checkpoint {ckpt} belongs to another run ({st.get('run_hash')} != {run_hash}); delete it")
        net.load_state_dict(st["net"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"]); start, rows = st["epoch"], st["rows"]
        torch.set_rng_state(st["rng"]); g.set_state(st["gen"])
        np.random.set_state(st["np_rng"]); random.setstate(st["py_rng"])
        if st.get("cuda_rng") is not None and dev.type == "cuda":
            torch.cuda.set_rng_state_all(st["cuda_rng"])
        print(f"{tag}: resumed after epoch {start}", flush=True)
    save_at = {e for e in SAVE_EPOCHS if e < c["epochs"]} | {c["epochs"]}
    for ep in range(start, c["epochs"]):
        net.train(); t0 = time.time(); tot, n_ev, null, bad_steps, skipped = 0.0, 0.0, 0.0, 0, 0
        for x, e, t, _ in dl:
            x, e, t = x.to(dev, non_blocking=True), e.to(dev), t.to(dev)
            risk = forward_risk(net, x, dev)
            loss = cox_loss(risk, e, t)
            ok = bool(torch.isfinite(loss).item()); bad_steps += int(not ok)
            if ok:  # GradScaler skips the update of a non-finite step; keep it out of the totals too
                null += float(cox_loss(torch.zeros_like(risk), e, t))
            opt.zero_grad(set_to_none=True)
            s0 = scaler.get_scale() if scaler.is_enabled() else 1.0
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            if scaler.is_enabled() and scaler.get_scale() < s0:
                skipped += 1  # the scaler lowers its scale exactly when it skipped the step (inf/NaN grads)
            if ok:
                tot += loss.item(); n_ev += float(e.sum())
        row = {"epoch": ep + 1, "train_loss_per_event": tot / max(n_ev, 1.0),
               "train_gain": (null - tot) / max(n_ev, 1.0),  # gain over null, augmented batches in train mode
               "nonfinite_loss_steps": bad_steps, "skipped_steps": skipped, "grad_scale": float(scaler.get_scale()) if scaler.is_enabled() else 1.0,
               "seconds": round(time.time() - t0)}
        for name, d in checks.items():
            for k, v in monitor(d, predict(net, root, d, c, args, dev)).items():
                row[f"{name}_{k}"] = v
        rows.append(row)
        print(f"{tag} " + " ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)
        pd.DataFrame(rows).to_csv(out_dir / f"curves_{tag}.csv", index=False)
        if ep + 1 in save_at:
            risk_all = predict(net, root, pred_rows, c, args, dev)
            pd.DataFrame({"qid": pred_rows.qid.values, "role": role.values, "risk": risk_all}).to_csv(
                out_dir / f"pred_{tag}_ep{ep + 1}.csv", index=False)
        if ckpt:
            tmp = ckpt.with_suffix(".tmp")
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "epoch": ep + 1, "rows": rows, "run_hash": run_hash,
                        "rng": torch.get_rng_state(), "gen": g.get_state(), "np_rng": np.random.get_state(),
                        "py_rng": random.getstate(),
                        "cuda_rng": torch.cuda.get_rng_state_all() if dev.type == "cuda" else None}, tmp)
            tmp.replace(ckpt)
    return rows


# ---------------------------------------------------------------- stages
def stage_sets(df, stage, seed):
    """returns (training rows, rows predicted at the save epochs, their roles, per-epoch check sets)"""
    if stage == "pilot":
        tr, check = df[df.pilot_role == "fit"], df[df.pilot_role == "check"]
        sub = tr.sample(min(len(tr), 2000), random_state=seed)  # fixed training sample, scored every epoch
        rows = pd.concat([tr, check])
        return tr, rows, rows.pilot_role, {"check": check, "trainsample": sub}
    tr = df[df.split == "train"]
    if stage == "era":
        tr = tr[tr.photo_year >= 1990]
    if stage == "shuffled":
        perm = np.random.default_rng(1000 + seed).permutation(len(tr))
        tr = tr.copy()
        tr[["event", "duration_days"]] = tr[["event", "duration_days"]].values[perm]
    return tr, df, df.split, {}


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
    data_hash = sha(df.to_csv(index=False))
    code_hash = sha(Path(__file__).read_bytes())
# >>> hash-neutral: the code hash ignores these marked blocks, which cannot change training
    import re
    code_hash = sha(re.sub(rb"# >>> hash-neutral.*?# <<< hash-neutral\n", b"", Path(__file__).read_bytes(), flags=re.S))
# <<< hash-neutral
    w_hash = sha(Path(args.weights).read_bytes()) if args.weights else "hub"
    run_hash = sha(json.dumps({"data": data_hash, "cfg": c, "backbone": BACKBONE, "limit": args.limit,
                               "code": code_hash, "weights": w_hash, "preresize": args.preresize}, sort_keys=True))
    prefix = "smoke_" if (args.limit or args.epochs or args.bs) else ""
    print(f"device {gpu} | stage {args.stage} | mode {args.mode} | {len(df)} rows | data {data_hash} run {run_hash} | {c}", flush=True)
    root = ensure_images(args.data_dir)
    check_images(root, df.path.tolist())
    if args.preresize:
        root = preresize(root, df.path.tolist(), args.preresize, args.work_dir)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    if args.out_repo:
        sync_from_hub(args.out_repo, out_dir)
    for seed in [int(s) for s in args.seeds.split(",")]:
        tag = f"{prefix}{args.stage}_{args.mode}_seed{seed}_{run_hash}"
        if (out_dir / f"run_{tag}.json").exists():
            print(f"{tag} already finished", flush=True)
            continue
        ckpt = None
        if args.ckpt_dir:
            Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)
            ckpt = Path(args.ckpt_dir) / f"ckpt_{tag}.pt"
        tr, pred_rows, role, checks = stage_sets(df, args.stage, seed)
        print(f"{tag}: training on {len(tr)} people, {int(tr.event.sum())} deaths", flush=True)
        t0 = time.time()
        rows = train_one(seed, tr, pred_rows, role, checks, root, c, args, dev, ckpt, tag, out_dir, run_hash)
        summ = {"tag": tag, "stage": args.stage, "mode": args.mode, "seed": seed, "config": c, "backbone": BACKBONE,
                "data_hash": data_hash, "run_hash": run_hash, "n_train": len(tr), "train_deaths": int(tr.event.sum()),
                "gpu": gpu, "hours": round((time.time() - t0) / 3600, 3), "torch": torch.__version__,
                "timm": timm.__version__, "python": platform.python_version(), "last_epoch": rows[-1] if rows else None}
        # test-year metrics are left to the evaluation step: the test years are scored once, at the end
        (out_dir / f"run_{tag}.json").write_text(json.dumps(summ, indent=1))
        print("finished", json.dumps(summ), flush=True)
        if ckpt and ckpt.exists():
# >>> hash-neutral: post-training only, excluded from the code hash so earlier checkpoints and results stay valid
            # keep the final weights (fp16 state_dict, as weights_<tag>.pt) for scoring new image sets
            st = torch.load(ckpt, map_location="cpu", weights_only=False)
            torch.save({k: v.half() if v.is_floating_point() else v for k, v in st["net"].items()},
                       out_dir / f"weights_{tag}.pt")
# <<< hash-neutral
            ckpt.unlink()
        if args.out_repo:
            push_to_hub(args.out_repo, out_dir, tag)


if __name__ == "__main__":
    main()
