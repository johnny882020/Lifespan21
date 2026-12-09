"""CLIP embeddings of face-only images: an oval mask over the centre of each IMDB-WIKI face crop, everything
outside set to the normalisation mean (grey). E1c check 5. usage: embed_masked.py root csv out.npy"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, timm
from PIL import Image
root, csv, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
torch.set_num_threads(4)
df = pd.read_csv(csv)
model = timm.create_model("vit_base_patch16_clip_224.openai", pretrained=True, num_classes=0).eval()
cfg = timm.data.resolve_data_config({}, model=model); tf = timm.data.create_transform(**cfg)
H = W = 224; yy, xx = np.mgrid[0:H, 0:W]
# the crops carry a 40% margin around the detected face box, so the face spans roughly the central 55-60%
MASK = torch.tensor((((xx - W / 2) / (0.30 * W)) ** 2 + ((yy - H / 2) / (0.38 * H)) ** 2) <= 1.0)


class DS(torch.utils.data.Dataset):
    def __len__(self): return len(df)
    def __getitem__(self, i):
        with Image.open(root / df.path.iloc[i]) as im:
            x = tf(im.convert("RGB"))
        return x * MASK          # 0 after normalisation = the mean colour
if len(sys.argv) > 4:            # save a few masked examples for a visual check
    import torchvision.utils as vu
    mean = torch.tensor(cfg["mean"])[:, None, None]; std = torch.tensor(cfg["std"])[:, None, None]
    xs = torch.stack([DS()[i] * std + mean for i in range(8)]); vu.save_image(xs, sys.argv[4], nrow=8); sys.exit()
dl = torch.utils.data.DataLoader(DS(), batch_size=64, num_workers=0)
feats, t0 = [], time.time()
with torch.inference_mode():
    for k, x in enumerate(dl):
        feats.append(model(x).float().numpy())
        if k % 20 == 0:
            print(f"{(k + 1) * 64}/{len(df)} {(k + 1) * 64 / (time.time() - t0):.1f} img/s", flush=True)
np.save(out, np.concatenate(feats).astype(np.float32)); Path(out + ".paths.txt").write_text("\n".join(df.path))
print("saved", out, time.time() - t0, "s", flush=True)
