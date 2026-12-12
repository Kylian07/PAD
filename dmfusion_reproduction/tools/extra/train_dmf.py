"""Stages 1 and 2 of DMFusion: the training loops of train_main0.py (stage 1, restoration) and train_main1.py
(stage 2, fusion), line for line, with Kaggle infrastructure around them.

Kept from the official scripts (see the notebook / report for the line-by-line mapping):
  * data: MSRS_data(datasets1, task=0) iterated twice per epoch, then MSRS_data(Havard-noise, task=1) once;
    batch size 1 per process; Adam; the official learning-rate rule (lr constant for the first half, then decayed);
  * degradation vector: feature = cls(vis_clip)[1] * cls(ir_clip)[1]  (paper Eq. 3, D_F = D_vis * D_ir);
  * stage 1: Fusion() with decode_fi and fusion_gata frozen;
        loss = 100*(2 - ssim(vi_r, vis_gt) - ssim(ir_r, inf_gt)) + 10*(L1(vi_r, vis_gt) + L1(ir_r, inf_gt)) + 0.01*mi
  * stage 2: load F_base.pth, freeze encode / decode_vi / decode_ir;
        IVIF:    loss = 50*L1(grad(fx), max(grad(vis_gt), grad(inf_gt))) + 0*ssim_term + 20*L1(fx, max(vis_gt, inf_gt))
                        + 0.001*mi
        medical: the same with 10*ssim_term and 0.01*mi
  * checkpoints: runs/F_base.pth (stage 1) and runs/F.pth (stage 2), plain state dicts, as the repository.
Added (all optional, defaults = released behaviour):
  * --crop: train on random crops (same window for the 4 images; the CLIP input stays the whole image);
  * --lr_schedule released|linear: the released rule multiplies the *running* lr each epoch, so the decay compounds
    (lr ~ exp(-n^2/E) after n decay epochs); "linear" is the intended base_lr * (E - epoch) / (E - E//2);
  * --ssim_range 255|1: pytorch_msssim.ssim defaults to data_range=255 while images are in [0, 1], which makes the
    SSIM terms nearly constant; 1 is the intended range;
  * DDP over the visible GPUs (torchrun), resume from runs/stage{N}_ckpt.pth, a clean stop before --deadline,
    and --fit_seconds: measure the speed during the first epoch and shrink the epoch count to fit the time budget
    (done before the decay half starts, so the schedule keeps its shape).
"""
import argparse
import csv
import math
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from pytorch_msssim import ssim
from torch import optim
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from data_loader.msrs_data1 import MSRS_data
from models.common import gradient
from models.vir_branch import Fusion
from dmf_lora import make_classifier, orphan_lora_modules


class RandomCrop(Dataset):
    """Same random window for degraded/clean vis/ir; CLIP inputs (whole image) untouched."""

    def __init__(self, base, size):
        self.base, self.size = base, size

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        vis, inf, vgt, igt, clip_pair, name = self.base[i]
        H, W = vis.shape[-2:]
        s = self.size
        if s and (H > s or W > s):
            th, tw = min(s, H), min(s, W)
            y, x = random.randint(0, H - th), random.randint(0, W - tw)
            vis, inf, vgt, igt = (t[..., y:y + th, x:x + tw] for t in (vis, inf, vgt, igt))
        return vis, inf, vgt, igt, clip_pair, name


def is_main():
    return not dist.is_initialized() or dist.get_rank() == 0


def log(*a):
    if is_main():
        print(*a, flush=True)


def bcast_int(v, dev):
    t = torch.tensor([int(v)], device=dev)
    if dist.is_initialized():
        dist.broadcast(t, 0)
    return int(t.item())


def load_cls(path, dev):
    meta = torch.load(path, map_location="cpu", weights_only=False)
    m = make_classifier(len(meta["classes"]), lora=meta["lora"])
    if meta.get("head_only"):     # authors' released classifier: trained head only (CLIP = same OpenAI weights)
        res = m.load_state_dict(meta["state_dict"], strict=False)
        assert not res.unexpected_keys and not [k for k in res.missing_keys if k.startswith(("fc1", "fc2"))]
        m.to(dev).eval()
        for p in m.parameters():
            p.requires_grad = False
        return m
    # strict=False: the released LoraCLIP registers its (unused) LoRA modules under dotted names such as
    # "transformer.resblocks.0.attn.out_proj", so their keys collide with the real module of that path, which then
    # reports them as unexpected. Nothing may be missing, and every unexpected key must belong to such an orphan.
    res = m.load_state_dict(meta["state_dict"], strict=False)
    orphans = tuple(f"clip_model.visual.{o}." for o in orphan_lora_modules(m))
    assert not res.missing_keys, res.missing_keys[:5]
    assert all(k.startswith(orphans) for k in res.unexpected_keys), res.unexpected_keys[:5]
    m.to(dev).eval()
    for p in m.parameters():
        p.requires_grad = False
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[1, 2], required=True)
    ap.add_argument("--data", default="datasets1")
    ap.add_argument("--hav", default="Havard-noise")
    ap.add_argument("--cls", default="runs/best_cls_state.pth")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--epochs", type=int, default=None)        # official: 1000 (stage 1) / 500 (stage 2)
    ap.add_argument("--lr", type=float, default=None)          # official: 2e-4 / 1e-4
    ap.add_argument("--crop", type=int, default=0)
    ap.add_argument("--lr_schedule", default="released", choices=["released", "linear"])
    ap.add_argument("--ssim_range", type=float, default=255.0)
    ap.add_argument("--passes_task0", type=int, default=2)    # official: `for _ in range(2)` over datasets1
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--deadline", type=float, default=float("inf"))   # unix time; stop cleanly before it
    ap.add_argument("--fit_seconds", type=float, default=0)    # >0: fit the epoch count into this many seconds
    ap.add_argument("--max_iters", type=int, default=0)        # smoke tests: iterations per pass
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    E_default, lr_default = (1000, 2e-4) if a.stage == 1 else (500, 1e-4)
    epochs = a.epochs or E_default
    base_lr = a.lr or lr_default

    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if ddp:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    rank = dist.get_rank() if ddp else 0
    world = dist.get_world_size() if ddp else 1
    if torch.cuda.is_available():
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
        dev = torch.device("cuda", torch.cuda.current_device())
    else:
        dev = torch.device("cpu")
    random.seed(a.seed + rank); np.random.seed(a.seed + rank); torch.manual_seed(a.seed + rank)
    os.makedirs(a.out, exist_ok=True)

    ds0 = MSRS_data(a.data, task=0)
    ds1 = MSRS_data(a.hav, task=1) if os.path.isdir(os.path.join(a.hav, "CT")) else None
    if a.crop:
        ds0 = RandomCrop(ds0, a.crop)
        ds1 = RandomCrop(ds1, a.crop) if ds1 is not None else None

    def loader(ds):
        smp = DistributedSampler(ds, shuffle=True, seed=a.seed) if ddp else None
        return DataLoader(ds, batch_size=1, shuffle=smp is None, sampler=smp, num_workers=a.workers,
                          pin_memory=torch.cuda.is_available(), persistent_workers=a.workers > 0), smp
    dl0, smp0 = loader(ds0)
    dl1, smp1 = loader(ds1) if ds1 is not None else (None, None)

    model = Fusion()
    if a.stage == 1:
        for p in model.decode_fi.parameters():
            p.requires_grad = False
        for p in model.fusion_gata.parameters():
            p.requires_grad = False
    else:
        sd = torch.load(os.path.join(a.out, "F_base.pth"), map_location="cpu")
        model.load_state_dict(sd)
        for mod in (model.encode, model.decode_vi, model.decode_ir):
            for p in mod.parameters():
                p.requires_grad = False
    model.to(dev)
    cls_model = load_cls(a.cls, dev)
    # the official scripts pass all parameters to Adam; frozen ones simply never receive gradients
    optimizer = optim.Adam(model.parameters(), lr=base_lr)
    ntrain = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"[stage {a.stage}] world={world} device={dev} | Fusion params {sum(p.numel() for p in model.parameters())/1e6:.3f}M, "
        f"trainable {ntrain/1e6:.3f}M | task0 pairs {len(ds0)}, medical pairs {len(ds1) if ds1 else 0} | "
        f"crop {a.crop or 'none (full images)'} | lr {base_lr} schedule {a.lr_schedule} | ssim data_range {a.ssim_range}")

    ckpt_path = os.path.join(a.out, f"stage{a.stage}_ckpt.pth")
    start_epoch, lr, fitted = 0, base_lr, False
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"])
        start_epoch, lr, epochs, fitted = ck["epoch"] + 1, ck["lr"], ck["epochs"], ck.get("fitted", True)
        log(f"[stage {a.stage}] resumed after epoch {ck['epoch']} (of {epochs}), running lr {lr:.3e}")
    if start_epoch >= epochs:
        log(f"[stage {a.stage}] already complete ({epochs} epochs)"); return
    net = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[dev.index] if dev.type == "cuda" else None, find_unused_parameters=True) if ddp else model

    def degradation_vector(vc, ic):
        if ic.shape[1] == 1:
            ic = torch.cat([ic] * 3, dim=1)
        if vc.shape[1] == 1:
            vc = torch.cat([vc] * 3, dim=1)
        with torch.no_grad():
            return cls_model(vc)[1] * cls_model(ic)[1]

    def step(batch, task):
        vis, inf, vgt, igt, (vc, ic), _ = batch
        vis, inf, vgt, igt, vc, ic = (t.to(dev, non_blocking=True) for t in (vis, inf, vgt, igt, vc, ic))
        feature = degradation_vector(vc, ic)
        optimizer.zero_grad()
        vi_r, ir_r, fx, loss_mi = net(vis, inf, feature)
        if a.stage == 1:
            pix = F.l1_loss(vi_r, vgt) + F.l1_loss(ir_r, igt)
            ss = 2 - ssim(vi_r, vgt, data_range=a.ssim_range) - ssim(ir_r, igt, data_range=a.ssim_range)
            loss = 100 * ss + 10 * pix + 0.01 * loss_mi
            parts = (loss.item(), 100 * ss.item(), 10 * pix.item(), loss_mi.item())
        else:
            g = F.l1_loss(gradient(fx), torch.max(gradient(vgt), gradient(igt)))
            ss = 2 - ssim(fx, vgt, data_range=a.ssim_range) - ssim(fx, igt, data_range=a.ssim_range)
            pix = F.l1_loss(fx, torch.max(vgt, igt))
            if task == 0:
                loss = (50 * g + 0 * ss + 20 * pix) + 0.001 * loss_mi
            else:
                loss = (50 * g + 10 * ss + 20 * pix) + 0.01 * loss_mi
            parts = (loss.item(), ss.item(), 20 * pix.item(), loss_mi.item(), 50 * g.item())
        loss.backward()
        optimizer.step()
        return parts

    iters_per_epoch = a.passes_task0 * len(dl0) + (len(dl1) if dl1 else 0)
    if a.max_iters:
        iters_per_epoch = a.passes_task0 * min(a.max_iters, len(dl0)) + (min(a.max_iters, len(dl1)) if dl1 else 0)
    csv_path = os.path.join(a.out, f"stage{a.stage}_log.csv")
    t_run0, ep_times = time.time(), []
    for epoch in range(start_epoch, epochs):
        # ---- official learning-rate rule (train_main0.py / train_main1.py) ----
        if epoch >= epochs // 2:
            if a.lr_schedule == "released":
                lr = lr * (epochs - epoch) / (epochs - epochs // 2)
            else:
                lr = base_lr * (epochs - epoch) / (epochs - epochs // 2)
        for g in optimizer.param_groups:
            g["lr"] = lr
        net.train()
        t_ep, sums, n_it = time.time(), None, 0
        for smp in (smp0, smp1):
            if smp is not None:
                smp.set_epoch(epoch)
        passes = [(dl0, 0)] * a.passes_task0 + ([(dl1, 1)] if dl1 else [])
        for dl, task in passes:
            for it, batch in enumerate(dl):
                if a.max_iters and it >= a.max_iters:
                    break
                parts = step(batch, task)
                sums = np.array(parts) if sums is None else sums + np.array(parts)
                n_it += 1
                # ---- fit the epoch count to the time budget (first epoch of a fresh run only) ----
                if a.fit_seconds and not fitted and epoch == 0 and n_it == min(60, iters_per_epoch):
                    spi = (time.time() - t_ep) / n_it
                    est_epoch = spi * iters_per_epoch
                    e_fit = max(2, int(a.fit_seconds / est_epoch))
                    e_new = bcast_int(min(epochs, e_fit), dev)
                    log(f"[stage {a.stage}] speed probe: {spi:.3f} s/iter -> ~{est_epoch/60:.1f} min/epoch; "
                        f"epochs {epochs} -> {e_new} to fit {a.fit_seconds/3600:.2f} h")
                    epochs, fitted = e_new, True
                if is_main() and n_it % 500 == 0:
                    m = sums / n_it
                    log(f"[stage {a.stage}] ep {epoch} it {n_it}/{iters_per_epoch} loss {m[0]:.4f} "
                        f"({time.time()-t_ep:.0f}s)")
        fitted = True
        dt = time.time() - t_ep
        ep_times.append(dt)
        m = sums / max(n_it, 1)
        if is_main():
            sd = model.state_dict()
            torch.save(sd, os.path.join(a.out, "F_base.pth" if a.stage == 1 else "F.pth"))
            torch.save({"model": sd, "optimizer": optimizer.state_dict(), "epoch": epoch, "lr": lr,
                        "epochs": epochs, "fitted": fitted}, ckpt_path + ".tmp")
            os.replace(ckpt_path + ".tmp", ckpt_path)
            names = ["loss", "ssim_term", "pix_term", "mi"] + (["grad_term"] if a.stage == 2 else [])
            new = not os.path.exists(csv_path)
            with open(csv_path, "a", newline="") as fh:
                w = csv.writer(fh)
                if new:
                    w.writerow(["epoch", "epochs", "lr", "sec"] + names)
                w.writerow([epoch, epochs, f"{lr:.6e}", f"{dt:.1f}"] + [f"{v:.6f}" for v in m])
            log(f"[stage {a.stage}] epoch {epoch+1}/{epochs} lr {lr:.2e} " +
                " ".join(f"{k} {v:.4f}" for k, v in zip(names, m)) + f" | {dt/60:.1f} min")
        if epoch + 1 >= epochs:
            break
        # ---- stop cleanly before the session limit (all ranks together) ----
        stop = bcast_int(time.time() + 1.1 * float(np.mean(ep_times[-3:])) > a.deadline, dev)
        if stop:
            log(f"[stage {a.stage}] time budget reached after epoch {epoch+1}/{epochs}: checkpoint kept, "
                f"re-run the notebook with this output attached to resume")
            break
    if ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
