"""Frozen TinyCLIP encoder, Isaac Sim object crops and trainable low-rank projection."""
from pathlib import Path
from hashlib import sha256
import os

import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from PIL import Image
from functools import lru_cache

CACHE = Path.home() / ".cache/rflyarm/tinyclip-a2a8c6e"
MODEL = "wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M"
REVISION = "a2a8c6eaa2549ad66eb7c31b85022bf58273a26c"
HASHES = {
    "config.json": "c586d856dbd5589b67525db9e791ee0917402405672c7773aead373efb7d7bca",
    "preprocessor_config.json": "910e70b3956ac9879ebc90b22fb3bc8a75b6a0677814500101a4c072bd7857bd",
    "tokenizer.json": "b556ac8c99757ffb677208af34bc8c6721572114111a6e0aaf5fa69ff0b8d842",
    "model.safetensors": "9339ee3d736344d0ddcaa6c03edc9f89688f08caaea5401220885233da726fcc",
}
LABELS = ["灯泡", "螺口灯座", "按钮"]
ACTIONS = ["夹持并旋出", "对准并旋入", "沿法向按压"]
PROMPTS = ["a single light bulb with a screw base", "a round threaded light bulb socket",
           "a round push button on a square wall switch"]


def checkpoint():
    folder = Path(os.environ.get("RFLYARM_TINYCLIP", CACHE))
    for name, digest in HASHES.items():
        p = folder / name
        if not p.is_file():
            from huggingface_hub import hf_hub_download
            hf_hub_download(MODEL, name, revision=REVISION, local_dir=folder)
        if sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError(f"TinyCLIP file checksum mismatch: {p}")
    return folder


class Encoder:
    def __init__(self, device="auto"):
        weights = checkpoint()
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        from transformers import CLIPModel, CLIPTokenizer, CLIPImageProcessor

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = CLIPModel.from_pretrained(weights, local_files_only=True).to(device).eval()
        self.model.requires_grad_(False)
        self.prep = CLIPImageProcessor.from_pretrained(weights, local_files_only=True)
        tokenizer = CLIPTokenizer.from_pretrained(weights, local_files_only=True)
        text = tokenizer(PROMPTS, padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            lang = self.model.text_model(**text).pooler_output
            self.text = F.normalize(self.model.text_projection(lang), dim=-1)
        self.projection = self.model.visual_projection
        self.scale = self.model.logit_scale.exp().clamp(max=100)

    @torch.no_grad()
    def encode(self, images):
        def batch(xs):
            x = self.prep(images=xs, return_tensors="pt").pixel_values.to(self.device)
            return self.model.vision_model(pixel_values=x).pooler_output
        return torch.cat([batch(images[i:i + 24]) for i in range(0, len(images), 24)])

    def logits(self, features, adapter=None):
        projected = self.projection(features)
        if adapter is not None:
            projected = projected + adapter(features)
        return self.scale * F.normalize(projected, dim=-1) @ self.text.T


@lru_cache(maxsize=1)
def atlas():
    path = Path(__file__).with_name("targets.jpg")
    with Image.open(path) as src:
        if src.size != (960, 1440):
            raise ValueError("Invalid Isaac Sim target atlas")
        return src.convert("RGB")


def view(label, index):
    """Six near-frontal and twelve held-out oblique views of each object."""
    if label not in range(3) or index not in range(18):
        raise ValueError("Invalid target or view")
    x = 160 * (index % 6)
    y = 160 * (3 * label + index // 6)
    return atlas().crop((x, y, x + 160, y + 160))


def samples(n, seed, shifted=False, folder=None):
    images, labels = [], []
    for k in range(len(LABELS)):
        if folder:
            paths = sorted(p for p in (Path(folder) / str(k)).iterdir() if p.suffix.lower() in (".jpg",".png",".jpeg"))
            if len(paths) < n:
                raise ValueError(f"Need {n} examples of class {k} in {folder}")
            images.extend(Image.open(p).convert("RGB") for p in paths[:n])
        else:
            available = 12 if shifted else 6
            if n > available:
                raise ValueError(f"Only {available} views per class in this split. Supply --data for more.")
            indices = np.random.default_rng(seed).permutation(available)[:n]
            images.extend(view(k, int(i) + (6 if shifted else 0)) for i in indices)
        labels.extend([k]*n)
    return images, labels


def fit(encoder, images, labels, cfg):
    x = encoder.encode(images)
    y = torch.tensor(labels, device=x.device)
    rank = cfg["rank"]
    if not 0 < rank <= min(encoder.projection.weight.shape):
        raise ValueError("Invalid rank")
    adapter = nn.Sequential(nn.Linear(x.size(1), rank, bias=False),
                            nn.Linear(rank, encoder.text.size(1), bias=False)).to(x.device)
    nn.init.zeros_(adapter[1].weight)
    opt = torch.optim.AdamW(adapter.parameters(), lr=cfg["lr"])
    losses = []
    for epoch in range(cfg["epochs"]):
        loss = F.cross_entropy(encoder.logits(x, adapter), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    return adapter.eval().requires_grad_(False), losses
