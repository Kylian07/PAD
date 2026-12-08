"""Stage 0 (notebook addition): train the LoraCLIP degradation classifier that train_main0.py / train_main1.py /
test_all.py load as `best_cls.pth`. The repository ships no script for this step (the README only links a
pre-trained file), so this follows the paper's Sec. III-C: a frozen CLIP ViT-B/32 image encoder, LoRA adapters, and a
2-layer head trained with cross-entropy on degradation-type labels.

Input preprocessing is exactly what the fusion loaders feed the classifier (data_loader/msrs_data1.py and
msrs_data.py): Resize(224x224) + ToTensor, no CLIP mean/std normalisation, single-channel images repeated to 3
channels.

Writes <out>/best_cls_state.pth (state dict + metadata) and <out>/cls_log.csv.
"""
import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from dmf_degrade import CLASSES
from dmf_lora import count, make_classifier, orphan_lora_modules


class ClsSet(Dataset):
    def __init__(self, items, train):
        self.items, self.train = items, train
        self.tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, y = self.items[i]
        im = Image.open(path)
        if self.train and random.random() < 0.5:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        x = self.tf(im)
        if x.shape[0] == 1:
            x = x.repeat(3, 1, 1)
        return x[:3], y


def gather(data_root, hav_root, clean_frac):
    """(path, label) from the synthesis metadata; clean targets are added with label 'clean'."""
    items = []
    for root, (dv, di, gv, gi) in ((data_root, ("Vis", "Inf", "Vis_gt", "Inf_gt")),
                                   (hav_root, ("CT", "MRI", "CT_gt", "MRI_gt"))):
        meta = os.path.join(root, "labels.csv")
        if not os.path.exists(meta):
            continue
        rng = random.Random(0)
        for r in csv.DictReader(open(meta)):
            f = r["file"]
            items.append((os.path.join(root, dv, f), CLASSES.index(r["vis_label"]), r["pair"]))
            items.append((os.path.join(root, di, f), CLASSES.index(r["ir_label"]), r["pair"]))
            for d in (gv, gi):
                if rng.random() < clean_frac:
                    items.append((os.path.join(root, d, f), CLASSES.index("clean"), r["pair"]))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasets1")
    ap.add_argument("--hav", default="Havard-noise")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lora", default="released", choices=["released", "fixed"])
    ap.add_argument("--clean_frac", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max_items", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)

    items = gather(a.data, a.hav, a.clean_frac)
    pairs = sorted({p for _, _, p in items})
    random.Random(1).shuffle(pairs)
    val_pairs = set(pairs[: max(1, len(pairs) // 10)])           # 10 % of the pairs held out
    tr = [(p, y) for p, y, k in items if k not in val_pairs]
    va = [(p, y) for p, y, k in items if k in val_pairs]
    if a.max_items:
        tr, va = tr[: a.max_items], va[: max(8, a.max_items // 4)]
    hist = np.bincount([y for _, y in tr], minlength=len(CLASSES))
    print(f"[cls] classes={CLASSES}\n[cls] train {len(tr)} images, val {len(va)}; per-class train counts {hist.tolist()}")

    model = make_classifier(len(CLASSES), lora=a.lora).to(dev)
    c = count(model)
    print(f"[cls] LoRA mode '{a.lora}': params total {c['total']/1e6:.2f}M, trainable {c['trainable']/1e6:.3f}M, "
          f"trainable AND used in forward {c['trainable_and_used']/1e6:.3f}M; orphan LoRA modules: "
          f"{len(orphan_lora_modules(model))}")
    # class-balanced cross-entropy (the type mix is not uniform, e.g. 'clean' and 'stripe' are rarer)
    w = torch.tensor(hist.sum() / np.maximum(hist, 1) / len(CLASSES), dtype=torch.float32, device=dev)
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, a.epochs))
    dl_tr = DataLoader(ClsSet(tr, True), batch_size=a.bs, shuffle=True, num_workers=a.workers, drop_last=False)
    dl_va = DataLoader(ClsSet(va, False), batch_size=a.bs, shuffle=False, num_workers=a.workers)
    best, log = -1.0, []
    for ep in range(a.epochs):
        model.train()
        model.clip_model.eval()       # frozen backbone: keep it in eval mode
        t0, tl, n = time.time(), 0.0, 0
        for x, y in dl_tr:
            x, y = x.to(dev), y.to(dev)
            loss = crit(model(x)[0], y)
            opt.zero_grad(); loss.backward(); opt.step()
            tl += loss.item() * len(y); n += len(y)
        sched.step()
        model.eval()
        cm = np.zeros((len(CLASSES), len(CLASSES)), int)
        with torch.no_grad():
            for x, y in dl_va:
                p = model(x.to(dev))[0].argmax(1).cpu().numpy()
                for t, q in zip(y.numpy(), p):
                    cm[t, q] += 1
        acc = float(np.trace(cm) / max(cm.sum(), 1))
        log.append({"epoch": ep, "train_loss": tl / max(n, 1), "val_acc": acc, "sec": time.time() - t0})
        print(f"[cls] epoch {ep}: loss {tl/max(n,1):.4f}  val acc {acc:.4f}  ({time.time()-t0:.0f}s)", flush=True)
        if acc > best:
            best = acc
            torch.save({"state_dict": model.state_dict(), "classes": CLASSES, "lora": a.lora, "val_acc": acc,
                        "confusion": cm.tolist()}, os.path.join(a.out, "best_cls_state.pth"))
    with open(os.path.join(a.out, "cls_log.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(log[0]))
        wr.writeheader(); wr.writerows(log)
    json.dump({"best_val_acc": best, "classes": CLASSES, "lora": a.lora, **c},
              open(os.path.join(a.out, "cls_summary.json"), "w"), indent=1)
    print(f"[cls] best val acc {best:.4f} -> {a.out}/best_cls_state.pth")


if __name__ == "__main__":
    main()
