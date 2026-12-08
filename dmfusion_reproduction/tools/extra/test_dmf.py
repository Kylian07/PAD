"""Inference as in test_all.py (official loader data_loader/msrs_data.py, same YCrCb handling and outputs), for
several test folders. Differences: the classifier is rebuilt from best_cls_state.pth; inputs are reflect-padded to a
multiple of 32 and the outputs cropped back (test_all.py has no padding, so images whose sides are not multiples of
16, e.g. RoadScene, fail there; the repo's padding.py instead resizes them); latency is measured with CUDA sync; and
the experts chosen by every DC-MoE gate are counted (paper Fig. 7).

Outputs, per dataset: <out>/<name>/{fx, vi, ir}/<file>  (fused RGB, restored visible RGB, restored infrared).
"""
import argparse
import json
import os
import time
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

from data_loader.msrs_data import MSRS_data
from models.common import YCrCb2RGB, clamp
from models.vir_branch import Fusion
from train_dmf import load_cls


def tensor_to_pil(t):   # test_all.py
    t = t.detach().cpu()
    if t.ndim == 4:
        t = t[0]
    if t.ndim == 2:
        t = t.unsqueeze(0)
    if t.shape[0] == 1:
        t = t.repeat(3, 1, 1)
    return transforms.ToPILImage()(t.float().clamp(0, 1))


def pad32(x):
    h, w = x.shape[-2:]
    ph, pw = (-h) % 32, (-w) % 32
    mode = "reflect" if (ph < h and pw < w) else "replicate"
    return (F.pad(x, (0, pw, 0, ph), mode=mode) if (ph or pw) else x), (h, w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", required=True, help="name=path pairs; each path has Vis/ and Inf/")
    ap.add_argument("--weights", default="runs/F.pth")
    ap.add_argument("--cls", default="runs/best_cls_state.pth")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Fusion().to(dev)
    model.load_state_dict(torch.load(a.weights, map_location=dev))
    model.eval()
    cls_model = load_cls(a.cls, dev)

    usage = defaultdict(lambda: defaultdict(int))     # gate name -> expert id -> count
    def hook(name):
        def f(mod, inp, out):
            for k in out[3].flatten().tolist():
                usage[name][int(k)] += 1
        return f
    for n, m in model.named_modules():
        if type(m).__name__ == "FusedMoEGate":
            m.register_forward_hook(hook(n))

    timing = {}
    for spec in a.sets:
        name, path = spec.split("=", 1)
        ds = MSRS_data(path)
        dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2)
        od = {k: os.path.join(a.out, name, k) for k in ("fx", "vi", "ir")}
        for d in od.values():
            os.makedirs(d, exist_ok=True)
        times = []
        with torch.no_grad():
            for i, (vy, cr, cb, inf, vclip, iclip, fname) in enumerate(dl):
                if a.limit and i >= a.limit:
                    break
                vy, cr, cb, inf = vy.to(dev), cr.to(dev), cb.to(dev), inf.to(dev)
                vclip, iclip = vclip.to(dev), iclip.to(dev)
                if iclip.shape[1] == 1:
                    iclip = iclip.repeat(1, 3, 1, 1)
                if vclip.shape[1] == 1:
                    vclip = vclip.repeat(1, 3, 1, 1)
                iclip, vclip = iclip[:, :3], vclip[:, :3]
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.time()
                _, fv = cls_model(vclip)
                _, fi = cls_model(iclip)
                (vp, (h, w)), (ip, _) = pad32(vy), pad32(inf)
                vi_r, ir_r, fx, _ = model(vp, ip, fv * fi)
                vi_r, ir_r, fx = (t[..., :h, :w] for t in (vi_r, ir_r, fx))
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                times.append(time.time() - t0)
                n = fname[0]
                tensor_to_pil(YCrCb2RGB(clamp(fx)[0], cr[0], cb[0])).save(os.path.join(od["fx"], n))
                tensor_to_pil(YCrCb2RGB(clamp(vi_r)[0], cr[0], cb[0])).save(os.path.join(od["vi"], n))
                tensor_to_pil(clamp(ir_r)[0]).save(os.path.join(od["ir"], n))
        warm = times[2:] if len(times) > 4 else times
        timing[name] = {"images": len(times), "ms_per_image": 1000 * sum(warm) / max(len(warm), 1)}
        print(f"[test] {name}: {len(times)} images, {timing[name]['ms_per_image']:.1f} ms/image (F+R)", flush=True)
    json.dump({"timing": timing, "expert_usage": {k: dict(v) for k, v in usage.items()}},
              open(os.path.join(a.out, "test_stats.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
