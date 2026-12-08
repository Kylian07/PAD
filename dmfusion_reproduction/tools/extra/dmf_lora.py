"""Helpers around the released LoraCLIP degradation classifier (models/cls_model.py).

As released, LoraCLIP calls `setattr(self.clip_model.visual, name, LoRALinear(...))` with dotted names such as
"transformer.resblocks.0.mlp.c_fc". PyTorch registers these as new top-level children literally named
"transformer.resblocks.0.mlp.c_fc"; the modules actually used in the forward pass are untouched. So the released
classifier is a frozen CLIP image encoder + a trainable 2-layer head (fc1, fc2), and the LoRA modules are orphans
(trainable but never used). `make_classifier(..., lora="fixed")` instead inserts real LoRA adapters into the MLP layers
of every transformer block: pretrained weights are kept and frozen, B starts at zero, so training starts from CLIP.
"""
import torch
import torch.nn as nn


class LoRAWrap(nn.Module):
    def __init__(self, base: nn.Linear, r=4, alpha=1.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r, self.scale = r, alpha / r
        self.lora_A = nn.Parameter(torch.randn(base.in_features, r) * (1.0 / r))
        self.lora_B = nn.Parameter(torch.zeros(r, base.out_features))

    def forward(self, x):
        return self.base(x) + (x @ self.lora_A @ self.lora_B) * self.scale


def orphan_lora_modules(cls_model):
    """Names of the LoRA modules that the released code registered but never uses."""
    return [n for n in cls_model.clip_model.visual._modules if "." in n]


def make_classifier(num_classes, lora="released", r=4, alpha=1):
    from models.cls_model import LoraCLIP   # official class
    m = LoraCLIP(num_classes=num_classes, clip_model="ViT-B/32", r=r, alpha=alpha)
    if lora == "fixed":
        vis = m.clip_model.visual
        for n in orphan_lora_modules(m):
            del vis._modules[n]
        for blk in vis.transformer.resblocks:
            blk.mlp.c_fc = LoRAWrap(blk.mlp.c_fc, r, alpha)
            blk.mlp.c_proj = LoRAWrap(blk.mlp.c_proj, r, alpha)
    elif lora != "released":
        raise ValueError(lora)
    return m


def count(m):
    tr = sum(p.numel() for p in m.parameters() if p.requires_grad)
    used = sum(p.numel() for n, p in m.named_parameters()
               if p.requires_grad and not any(n.startswith(f"clip_model.visual.{o}.") for o in orphan_lora_modules(m)))
    return {"total": sum(p.numel() for p in m.parameters()), "trainable": tr, "trainable_and_used": used}
