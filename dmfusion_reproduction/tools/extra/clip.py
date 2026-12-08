"""[notebook shim] Stand-in for the `clip` package (github.com/openai/CLIP), which cannot be installed here because
the notebook downloads no code from GitHub. It uses `open_clip` from PyPI, which serves the same OpenAI weights.
Only `clip.load` is used by the DMFusion code (models/cls_model.py)."""
import os

import open_clip
import torch

_NAMES = {"ViT-B/32": "ViT-B-32", "ViT-B/16": "ViT-B-16", "ViT-L/14": "ViT-L-14", "RN50": "RN50"}


def load(name, device="cuda", jit=False):
    tag = os.environ.get("DMF_CLIP_PRETRAINED", "openai")   # "" -> random init (offline tests only)
    model, _, preprocess = open_clip.create_model_and_transforms(_NAMES.get(name, name), pretrained=tag or None)
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    return model.to(device).eval(), preprocess
