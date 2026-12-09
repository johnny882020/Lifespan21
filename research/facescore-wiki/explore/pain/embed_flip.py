"""Study B: flip-averaged features (PAIN_PLAN section 4).

usage: embed_flip.py <crop_root> <units.csv> <timm_model> <out.npy>

Writes three arrays: <out>.npy (the mean of the original and mirrored image), <out>.orig.npy and
<out>.flip.npy (for the position check). Rows follow units.csv order. For CLIP the model is created with
num_classes=0 (768-d image features) and the resolved timm transform.
"""
import sys, numpy as np, pandas as pd, torch, timm
from PIL import Image, ImageOps

root, csv, name, out = sys.argv[1:5]
u = pd.read_csv(csv)
model = timm.create_model(name, pretrained=True, num_classes=0).eval()
cfg = timm.data.resolve_data_config({}, model=model)
tf = timm.data.create_transform(**cfg)
torch.set_num_threads(4)
A, B = [], []
with torch.inference_mode():
    for i in range(0, len(u), 32):
        ims = [Image.open(f"{root}/{p}").convert("RGB") for p in u.path.values[i:i + 32]]
        A.append(model(torch.stack([tf(x) for x in ims])).float().numpy())
        B.append(model(torch.stack([tf(ImageOps.mirror(x)) for x in ims])).float().numpy())
        if i % 1600 == 0:
            print(i, len(u), flush=True)
A, B = np.concatenate(A), np.concatenate(B)
assert len(A) == len(u)
np.save(out.replace(".npy", ".orig.npy"), A)
np.save(out.replace(".npy", ".flip.npy"), B)
np.save(out, (A + B) / 2)
print("done", A.shape)
