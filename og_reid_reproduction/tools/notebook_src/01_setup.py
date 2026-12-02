# %% [markdown]
# # OG-ReID on Kaggle: Object-Generalized Re-Identification (Chen, Wu, Ye; CVPR 2026)
#
# **What the paper does.** One ReID model is trained **jointly on a mix of object categories** (people, vehicles,
# animals, ships), then tested **zero-shot on datasets it never saw**, including new categories (leopards, elephants,
# giraffes and zebras, buildings, pets, everyday objects). No fine-tuning on the test data. The method, **MGOR**, has
# three parts:
# * **EDPS** (Episodic Distribution Perturbation Sampling): each batch pairs identities within categories and is split
#   into a *meta-train* half and a *meta-test* half with a different category mix.
# * **MOIL** (Meta-Object Invariance Learning): one set of weights must classify identities on both halves, plus a
#   conditional pairwise alignment term (sliced Wasserstein distance between the two halves' distance distributions).
# * **HSE** (Hierarchical Semantic Equilibrium): a ViT-B/16 with **two class tokens**: a global token (all identities)
#   and a category-specific token (identities within each category).
#
# **This notebook runs the official code** (github.com/whucsy/OG-ReID, mirrored at Kylian07/OG-ReID) with **nothing
# cloned from GitHub**:
# * every repository file is **embedded verbatim** in the cells below; a few infrastructure patches are listed in the
#   "Embedded code" section;
# * training is the official `train_meta.py`, launched with `torchrun` on **both T4 GPUs**, as the authors did (2 GPUs);
# * datasets come from **Kaggle** and are converted into the folder layouts the official loaders expect;
# * evaluation uses the official evaluator (mAP, mINP, CMC) on the unseen test sets.
#
# **Protocol (paper Sec. 4.2):** ViT-B/16 (ImageNet), 256×256 input, flip 0.5, padding 10, SGD lr 1e-3, weight decay
# 1e-4, EDPS batches with K = 4 images per identity, **60 epochs**.
#
# **How to run**
# 1. *Settings → Accelerator → GPU T4 x2* and *Internet → On* (ImageNet ViT weights, `yacs` from PyPI).
# 2. *Add Input:* the Kaggle datasets in the next cell.
# 3. Smoke test with `RUN_MODE = "quick"` (about 10 minutes), then `RUN_MODE = "full"` and **Save Version → Save & Run
#    All**. Training saves a checkpoint every epoch and stops cleanly before the 12 h limit; attach this notebook's
#    output as an input and run again to resume.

# %% [markdown]
# ## Datasets (Kaggle)
#
# | Role | Paper dataset (category) | Kaggle source | Notes |
# |---|---|---|---|
# | train | **VeRi-776** (vehicle) | [`abhyudaya12/veri-vehicle-re-identification-dataset`](https://www.kaggle.com/datasets/abhyudaya12/veri-vehicle-re-identification-dataset) | official loader; images without a viewpoint label are dropped, as in the paper (37,715) |
# | train | **Market-1501** (person) | [`pengcw1/market-1501`](https://www.kaggle.com/datasets/pengcw1/market-1501) | standard layout |
# | train | **ATRW** (tiger) | [`ashfaqsyed/amur-tiger-reidentification`](https://www.kaggle.com/datasets/ashfaqsyed/amur-tiger-reidentification) | official re-ID training list (107 IDs, 1,887 images), as in the paper |
# | train | **iPanda-50** (panda) | [`wildlifedatasets/wildlifereid-10k`](https://www.kaggle.com/datasets/wildlifedatasets/wildlifereid-10k) | used only if WildlifeReID-10k contains it |
# | test | **University-1652** (building) | [`hanahariri/university-1652`](https://www.kaggle.com/datasets/hanahariri/university-1652) | satellite → drone (701 query IDs, 52,056 images, matching the paper's Table 1) |
# | test | **LeopardID2022**, **ELPephants**, **GZGC** (giraffe/zebra) | [`wildlifedatasets/wildlifereid-10k`](https://www.kaggle.com/datasets/wildlifedatasets/wildlifereid-10k) | used only if present; the WildlifeReID-10k test split is used when it exists |
#
# Not on Kaggle, so not used: VesselReID (train), MSMT17, UAV-VeID, CUTE, PetFace, Wildlife71 (test).
# The data cell prints what it found and compares each dataset's size with the paper's Table 1.

# %%
import os
import time
T_NOTEBOOK_START = time.time()     # used to stop training cleanly before Kaggle's session limit

import copy, csv, glob, gzip, base64, json, math, random, re, shutil, subprocess, sys, urllib.request
import os.path as osp
from collections import defaultdict
from datetime import timedelta

import numpy as np
import pandas as pd
import torch

for _pkg, _mod in (("yacs", "yacs"), ("timm", "timm")):
    try:
        __import__(_mod)
    except ImportError:   # PyPI, not GitHub
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", _pkg], check=True)
import timm

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_GPUS_VISIBLE = torch.cuda.device_count()
print(f"torch {torch.__version__} | timm {timm.__version__} | GPUs: {N_GPUS_VISIBLE} "
      f"{[torch.cuda.get_device_name(i) for i in range(N_GPUS_VISIBLE)]}")

# %% [markdown]
# ## Run configuration (edit this cell)

# %%
RUN_MODE = os.environ.get("OG_RUN_MODE", "quick")   # "quick" = smoke test (minutes) | "full" = paper protocol

EPOCHS = 60                 # paper Sec. 4.2. (The repo config sets META_LEARNING_MAX_EPOCHS=100, but its cosine
                            # schedule is built for SOLVER.MAX_EPOCHS=60, so epochs 61-100 would run at the floor lr.)
NUM_GPUS = int(os.environ.get("OG_NUM_GPUS", max(1, N_GPUS_VISIBLE)))   # 2 on "GPU T4 x2", as the authors
IMS_PER_BATCH = 64          # official config: 64 per meta half -> 32 meta-train + 32 meta-test images per GPU per step
NUM_INSTANCE = 4            # K images per identity (official)
NUM_WORKERS = 2             # data-loader workers per GPU process (official 8; Kaggle has 4 CPUs; speed only)

# Training categories, in order. VeRi goes FIRST on purpose: the official VeRi loader ignores the identity offset
# (`pid_begin`) that every other loader applies, so anywhere but first its labels would collide with the identities
# loaded before it. First, its offset is 0 anyway. Order otherwise only sets arbitrary category numbers.
TRAIN_DATASETS = ["veri", "market1501", "tiger", "panda"]      # "panda" is skipped if not found
TEST_DATASETS = ["university1652sd", "leopard", "elephant", "gzgc"]   # each skipped if not found

# The official pairwise-alignment term computes its distances under torch.no_grad(), so it trains nothing.
# False = official behaviour (default). True = gradient-carrying version, as the paper's Eq. 8 describes (ablation).
PAIR_ALIGN_WITH_GRAD = False

MAX_SESSION_HOURS = float(os.environ.get("OG_MAX_HOURS", "11.3"))   # stop training cleanly before Kaggle's 12 h
EVAL_RESERVE_HOURS = 0.5    # time kept free for the final evaluation
RESUME = True               # resume from the newest checkpoint (this session's output or an attached earlier output)
SEED = 1234                 # official default (SOLVER.SEED)

INPUT_ROOT = os.environ.get("OG_INPUT_ROOT", "/kaggle/input")
WORK_DIR = os.environ.get("OG_WORK_DIR", "/kaggle/working")
_tmp = "/kaggle/temp" if osp.isdir("/kaggle/temp") else "/tmp"
DATA_ROOT = os.environ.get("OG_DATA_ROOT", osp.join(_tmp, "ogreid_data"))   # symlinks / converted data
SRC_DIR = os.environ.get("OG_SRC_DIR", osp.join(_tmp, "ogreid_src"))        # the embedded repository is written here
OUT_DIR = osp.join(WORK_DIR, "OGReID_outputs")
TRAIN_OUT = osp.join(OUT_DIR, "train")
CACHE_DIR = os.environ.get("OG_CACHE", osp.join(_tmp, "ogreid_cache"))
for _d in (DATA_ROOT, SRC_DIR, OUT_DIR, TRAIN_OUT, CACHE_DIR):
    os.makedirs(_d, exist_ok=True)
DATA_OVERRIDES = {}         # e.g. {"veri": "/kaggle/input/.../VeRi"} if auto-discovery picks the wrong folder

QUICK = dict(epochs=1, max_iters=8, train_ids=24, test_ids=30)   # smoke test: tiny subsets, 8 steps
if RUN_MODE != "full":
    print("!" * 100 + "\n!! RUN_MODE = \"quick\": SMOKE TEST ONLY (tiny subsets, a few steps). Numbers are NOT results.\n"
          + "!" * 100)
print(f"RUN_MODE={RUN_MODE} | GPUs={NUM_GPUS} | epochs={EPOCHS if RUN_MODE == 'full' else QUICK['epochs']} | "
      f"train={TRAIN_DATASETS} | test={TEST_DATASETS} | pair-align grad={PAIR_ALIGN_WITH_GRAD}")
