# %% [markdown]
# # DMFusion on Kaggle: Degradation-Customized Mixture-of-Experts for Multi-Modal Image Fusion
# *Chen, Wang, Zhang, Xia, Qian, IEEE TCSVT vol. 36 no. 6 (2026), pp. 8506-8521. Code: github.com/CrisT777-JN/DMFusion
# (mirrored at Kylian07/DMFusion).*
#
# **Task.** Infrared-visible image fusion (IVIF) and CT-MRI medical fusion **when the inputs are degraded** (low light,
# noise, blur, over-exposure, low contrast). One network outputs a **fused image** and **restored infrared and
# visible images**.
#
# **Method, in three parts.**
# 1. **CLIP-LoRA degradation discriminator.** A frozen CLIP ViT-B/32 image encoder with LoRA and a 2-layer head is
#    trained to classify the degradation type. Its 512-d hidden feature is the *degradation vector*:
#    $D_{vis}$, $D_{ir}$ and $D_F = D_{vis}\odot D_{ir}$ (Eq. 3).
# 2. **DC-MoE.** A 4-level encoder and decoders whose blocks are sparse mixtures of experts (top-2). The experts cycle
#    through three types: *Core* (same scale), *Detail* (up → conv → down) and *Context* (down → conv → up).
#    The router sees `[GAP(features); D_F]` (Eq. 12), so the degradation picks the experts.
# 3. **FusionGate.** Gated fusion of the encoder features at each scale, followed by a fusion decoder.
#
# Training has two stages. **Stage 1** trains encoder + restoration decoders, with SSIM + L1 against clean targets.
# **Stage 2** freezes them and trains the FusionGate + fusion decoder. The degradation classifier is trained
# beforehand; we call that **stage 0**.
#
# **This notebook reproduces the official code with nothing downloaded from GitHub except datasets.**
# * The repository's Python files are **embedded verbatim** below; the few patches are listed in that section.
# * `import clip` is served by a small shim over **open_clip (PyPI)**, which uses the same OpenAI ViT-B/32 weights.
# * The repository ships no data-synthesis script and no classifier-training script. Both are written here and
#   marked as notebook additions:
#   * the degradation recipe is our documented choice, except for the medical one, which is the paper's;
#   * the classifier follows the paper's Sec. III-C.
# * Stages 1 and 2 are the loops of `train_main0.py` / `train_main1.py`, line for line, with:
#   * DDP over both T4 GPUs;
#   * resume across sessions;
#   * a clean stop before the 12 h limit.
# * Evaluation:
#   * test images are fused as in `test_all.py`;
#   * metrics are a Python port of the repo's MATLAB toolbox (SD, AG, EN, SF, Nabf, plus MI, SCD, CC, Qabf);
#   * results are compared with the paper's Tables I and III.
#
# **How to run.**
# 1. *Accelerator → GPU T4 x2* and *Internet → On*. Internet is needed for the open_clip weights and the data
#    downloads.
# 2. Nothing has to be attached: LLVIP comes from Hugging Face; MSRS, RoadScene and Harvard come from their original
#    releases. Attached copies under `/kaggle/input` are used first.
# 3. Smoke test with `RUN_MODE = "quick"` (≈ 15 min), then `RUN_MODE = "full"` and *Save Version → Save & Run All*.
#
# Every stage writes checkpoints to `/kaggle/working/runs`. If a run stops at the time limit, attach this notebook's
# output as an input and run again: it resumes.

# %% [markdown]
# ## Datasets
#
# | Paper dataset | Role here | Source | Notes |
# |---|---|---|---|
# | **LLVIP** (Jia et al., ICCVW 2021) | train 228 / test 160 | Hugging Face [`McCheng/LLVIP`](https://huggingface.co/datasets/McCheng/LLVIP), downloaded automatically; or attach a Kaggle copy such as [`monishshrivastava1/llvip-dataset`](https://www.kaggle.com/datasets/monishshrivastava1/llvip-dataset) (any copy with `infrared/` + `visible/` works) | 1280×1024; the 160 test pairs match Table VI ("LLVIP, 160 pairs") |
# | **MSRS** (Tang et al., Inf. Fusion 2022) | train 1,083 / test 188 | attached copy, else the dataset's GitHub release (`Linfeng-Tang/MSRS`, images only) | official train/test split; D = day, N = night |
# | **RoadScene** (Xu et al., AAAI 2020) | train 180 / test 41 | attached copy, else `hanna-xu/RoadScene` (images only) | 221 pairs, `crop_LR_visible` + `cropinfrared` |
# | **Harvard CT-MRI** (AANLIB) | train 160 / test 24 | attached copy, else `xianming-gu/Havard-Medical-Image-Fusion-Datasets` (images only) | its `MyDatasets/CT-MRI/test` split has exactly the paper's **24** test pairs |
# | M3FD (detection, Table II) | not used | Google Drive / Baidu only | YOLOv12 detection study not reproduced |
#
# **The 1,491 / 389 split.** The paper states only the totals (1,491 training pairs, 389 test pairs) over LLVIP,
# RoadScene and MSRS. The per-dataset numbers above are our reconstruction, and they add up exactly:
# * training 1,083 + 180 + 228 = 1,491;
# * test 188 + 41 + 160 = 389.
#
# The selection is seeded and fixed.
#
# **Degraded/clean pairs.** The paper says the IVIF benchmarks contain real degradations, but the training code
# (`msrs_data1.py`) needs a clean target for every degraded input (`Vis_gt`, `Inf_gt`). Real datasets have no such
# targets, so we synthesise the degraded inputs from the original images, which then act as the targets. Evaluation
# on the real test images (the paper's "direct fusion" setting) is unaffected.

# %%
import os
import time
T_NOTEBOOK_START = time.time()

import csv, glob, json, math, random, re, shutil, subprocess, sys, urllib.request, zipfile
import os.path as osp
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import torch
from PIL import Image

for _pkg, _mod in (("einops", "einops"), ("pytorch_msssim", "pytorch_msssim"), ("open_clip_torch", "open_clip"),
                   ("timm", "timm")):
    try:
        __import__(_mod)
    except ImportError:                       # PyPI, not GitHub
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", _pkg], check=True)
import open_clip, timm

N_GPUS = torch.cuda.device_count()
print(f"torch {torch.__version__} | open_clip {open_clip.__version__} | timm {timm.__version__} | "
      f"GPUs: {N_GPUS} {[torch.cuda.get_device_name(i) for i in range(N_GPUS)]}")

KAGGLE = osp.isdir("/kaggle/input")
INPUT_ROOT = os.environ.get("DMF_INPUT_ROOT", "/kaggle/input")
WORK = os.environ.get("DMF_WORK", "/kaggle/working" if KAGGLE else osp.abspath("dmf_work"))
TMP = os.environ.get("DMF_TMP", "/tmp/dmf")      # raw downloads + prepared data: rebuilt (identically) each session
SRC_DIR = osp.join(WORK, "dmfusion_src")         # official code + notebook additions
RUNS = osp.join(WORK, "runs")                    # checkpoints and logs (kept in the notebook output)
DATA = osp.join(TMP, "data")
for _d in (WORK, TMP, SRC_DIR, RUNS, DATA):
    os.makedirs(_d, exist_ok=True)
print("work:", WORK, "| data:", DATA)
