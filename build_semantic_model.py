"""Model2Vec potion-base-8M (MIT) ko halka karke semantic_model.npz banao.

Poora SentenceTransformer/torch ~800MB hai, free Vercel par nahi chalta.
Ye static embedding model hai: har shabd ka ek vector, query/doc ka
matlab = shabdon ke vector ka average. Yahan PCA se 256 -> 128 dim
aur int8 quantization se file ~3.7MB reh jati hai; runtime par sirf
numpy chahiye, koi nayi library nahi.

Chalana (model files /tmp/potion me download karke):
    python3 build_semantic_model.py /tmp/potion
"""
import json
import struct
import sys

import numpy as np

src = sys.argv[1] if len(sys.argv) > 1 else "/tmp/potion"
with open(f"{src}/model.safetensors", "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(n))
    shape = header["embeddings"]["shape"]
    f.seek(8 + n)
    emb = np.frombuffer(f.read(shape[0] * shape[1] * 4),
                        dtype=np.float32).reshape(shape).copy()
vocab = [line.rstrip("\n") for line in
         open(f"{src}/vocab.txt", encoding="utf-8")]
assert len(vocab) == shape[0], (len(vocab), shape)

# PCA 128: basis covariance se, lekin projection bina centering ke
# taaki token vector ke norm (zipf weight) bache rahein — test me
# raw-mean pooling sabse achha nikla tha.
mean = emb.mean(0)
x = emb - mean
cov = x.T @ x / len(x)
_, vecs = np.linalg.eigh(cov)
basis = vecs[:, -128:][:, ::-1]
proj = (emb @ basis).astype(np.float32)

scale = (np.abs(proj).max(1, keepdims=True) / 127.0)
quant = np.round(proj / scale).astype(np.int8)
np.savez_compressed(
    "semantic_model.npz",
    quant=quant,
    scale=scale[:, 0].astype(np.float16),
    vocab=np.array("\n".join(vocab)),
)
import os
print("semantic_model.npz", os.path.getsize("semantic_model.npz"), "bytes",
      quant.shape)
