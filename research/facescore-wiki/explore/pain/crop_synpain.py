"""Study B (PAIN_PLAN.md section 4): split SynPAIN side-by-side files into two face crops.

usage: crop_synpain.py <synpain_root> <out_dir>

For each file, MTCNN is run separately on the left and right halves. The file is kept only if each half
has exactly one face box with probability >= 0.90. Each crop is taken from its own half only, calibrated
to wiki_crop (box width = 0.436 of the crop width, box height = 0.589 of the crop height, box centre at
(0.496, 0.462) of the crop), and black-padded beyond the half.

Writes <out_dir>/crops/*.jpg, <out_dir>/units.csv and <out_dir>/exclusions.csv.
"""
import sys, re, ast, glob, os
import numpy as np, pandas as pd
from PIL import Image
from facenet_pytorch import MTCNN

FW, FH, CX, CY, PTHR = 0.436, 0.589, 0.496, 0.462, 0.90
ETH = {"0": "Black", "1": "SouthAsian", "2": "MiddleEastern", "3": "Caucasian", "4": "EastAsian"}

root, out = sys.argv[1], sys.argv[2]
os.makedirs(f"{out}/crops", exist_ok=True)
files = sorted(glob.glob(f"{root}/**/*.jpg", recursive=True))
# the Videos folder repeats 40 images of the main folders byte for byte (checked by MD5): keep one copy per file name
_main = {os.path.basename(f) for f in files if "Videos" not in f}
files = [f for f in files if "Videos" not in f or os.path.basename(f) not in _main]

# folds: lines "foldk" followed by a python list of file IDs
txt = open(glob.glob(f"{root}/**/SynPain_folds.txt", recursive=True)[0]).read()
fold = {}
for k, lst in re.findall(r"fold(\d)\s*(\[[^\]]*\])", txt):
    for i in ast.literal_eval(lst):
        if i in fold:
            raise SystemExit(f"refused: file id {i} is in two folds")
        fold[i] = int(k)

m = MTCNN(keep_all=True, device="cpu")


def detect(half):
    s = 640 / half.width
    small = half.resize((640, round(half.height * s)))
    b, p = m.detect(small)
    if b is None:
        return []
    return [bb / s for bb, pp in zip(b, p) if pp >= PTHR]


def crop(half, box):
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    cw, ch = bw / FW, bh / FH
    left, top = (x0 + x1) / 2 - CX * cw, (y0 + y1) / 2 - CY * ch
    L, T, R, B = int(round(left)), int(round(top)), int(round(left + cw)), int(round(top + ch))
    canvas = Image.new("RGB", (R - L, B - T), (0, 0, 0))                 # black padding (wiki_crop convention)
    src = half.crop((max(L, 0), max(T, 0), min(R, half.width), min(B, half.height)))
    canvas.paste(src, (max(L, 0) - L, max(T, 0) - T))
    pads = dict(pad_l=L < 0, pad_t=T < 0, pad_r=R > half.width, pad_b=B > half.height)
    return canvas, pads


rows, excl = [], []
for n, f in enumerate(files):
    name = os.path.basename(f)
    fid, expr, gender, age = name[:-4].split("_")
    im = Image.open(f).convert("RGB")
    W, H = im.size
    halves = {"left": im.crop((0, 0, W // 2, H)), "right": im.crop((W // 2, 0, W, H))}
    boxes = {s: detect(h) for s, h in halves.items()}
    meta = dict(file_id=fid, expr=expr, gender=gender.lower(), age=age, eth=ETH[fid[4]],
                fold=fold.get(fid, -1), in_video_folder="Videos" in f)
    if any(len(b) != 1 for b in boxes.values()):
        excl.append({**meta, "n_left": len(boxes["left"]), "n_right": len(boxes["right"])})
        continue
    for side in ("left", "right"):
        c, pads = crop(halves[side], boxes[side][0])
        if max(c.size) > 512:
            c = c.resize((round(c.width * 512 / max(c.size)), round(c.height * 512 / max(c.size))))
        path = f"crops/{fid}_{side}.jpg"
        c.save(f"{out}/{path}", quality=95)
        label = "neutral" if side == "left" else ("pain" if expr == "Pain" else "nopain_expr")
        rows.append({**meta, "side": side, "label": label, "path": path, **pads})
    if n % 250 == 0:
        print(n, len(files), len(rows), len(excl), flush=True)

u = pd.DataFrame(rows)
u.to_csv(f"{out}/units.csv", index=False)
pd.DataFrame(excl).to_csv(f"{out}/exclusions.csv", index=False)
ids = {os.path.basename(f).split("_")[0] for f in files}
print("files", len(files), "kept", u.file_id.nunique(), "excluded", len(excl),
      "| files missing from folds", len(ids - set(fold)), "| fold ids not on disk", len(set(fold) - ids))
