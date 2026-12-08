"""Extract frozen image embeddings for every image in wiki_survival.csv.
usage: embed.py <images_root> <csv> <timm_model_name> <out.npy>
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, timm
from PIL import Image

root, csv, name, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
torch.set_num_threads(4)
df = pd.read_csv(csv)
kw = {"img_size": int(sys.argv[5])} if len(sys.argv) > 5 else {}
model = timm.create_model(name, pretrained=True, num_classes=0, **kw).eval()
cfg = timm.data.resolve_data_config({}, model=model)
if kw:
    cfg["input_size"] = (3, kw["img_size"], kw["img_size"])
tf = timm.data.create_transform(**cfg)
print(name, cfg["input_size"], len(df), flush=True)


class DS(torch.utils.data.Dataset):
    def __len__(self):
        return len(df)

    def __getitem__(self, i):
        with Image.open(root / df.path.iloc[i]) as im:
            return tf(im.convert("RGB"))


dl = torch.utils.data.DataLoader(DS(), batch_size=64, num_workers=3)
feats, t0 = [], time.time()
with torch.inference_mode():
    for k, x in enumerate(dl):
        feats.append(model(x).float().numpy())
        if k % 20 == 0:
            done = (k + 1) * 64
            print(f"{done}/{len(df)} {done / (time.time() - t0):.1f} img/s", flush=True)
np.save(out, np.concatenate(feats).astype(np.float32))
Path(out + ".paths.txt").write_text("\n".join(df.path))  # row order of the embeddings
print("saved", out, time.time() - t0, "s", flush=True)
