"""Study B zero-shot prompt embeddings (PAIN_PLAN section 5). usage: text_embed.py <out text.npy>
Rows: positive, negative for each pair, in this order: pain, distress, sick. Same CLIP checkpoint as the image tower."""
import sys, numpy as np, torch
from transformers import CLIPModel, CLIPTokenizer
P = [("a photo of a person in pain", "a photo of a person with a neutral expression"),
     ("a photo of a person in distress", "a photo of a calm person"),
     ("a photo of a sick person", "a photo of a healthy person")]
m = CLIPModel.from_pretrained("openai/clip-vit-base-patch16").eval(); t = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch16")
with torch.inference_mode():
    e = m.get_text_features(**t([x for p in P for x in p], padding=True, return_tensors="pt"))
    e = getattr(e, "pooler_output", e)
e = e.float().numpy(); e /= np.linalg.norm(e, axis=1, keepdims=True); np.save(sys.argv[1], e); print(e.shape)
