# %% [markdown]
# ## Run configuration (edit this cell)
#
# **Why the full paper schedule cannot run on Kaggle.** The paper trains stage 1 for 1,000 epochs and stage 2 for
# 500, at batch 1, on full images. It reports about 45 h for the whole run on an RTX 4090.
#
# Each epoch of the released loop visits about 3,150 samples: two passes over the 1,491 IVIF pairs plus one pass over
# the 160 medical pairs. On a T4, a full-resolution epoch takes several minutes, so 1,500 epochs would need weeks of
# Kaggle sessions. There are two protocols:
#
# * `PROTOCOL = "kaggle"` (default) fits the whole pipeline in **one 12 h session**:
#   * stages 1 and 2 train on random 256×256 crops (the degradation vector still comes from the whole image);
#   * both T4s run DDP at batch 1 per GPU;
#   * the epoch counts are fitted to the time left, after a speed probe in the first epoch. The learning-rate rule
#     keeps its shape (constant for the first half, then decayed).
# * `PROTOCOL = "paper"` uses exactly 1,000 / 500 epochs on full images. It resumes across sessions until done, and
#   evaluation runs once stage 2 has finished.
#
# **Switches for known differences between code and paper.** Defaults reproduce the released code; each switch is
# discussed in the report.
#
# | Switch | Released code (default) | Alternative |
# |---|---|---|
# | `NUM_EXPERTS` | 8 experts per DC-MoE (`vir_branch.py`). This gives 18.475 M parameters, matching the paper's "18.47 M trainable" | 16, as the paper's text says (25.86 M) |
# | `LR_SCHEDULE` | `released`: the decay multiplies the running lr, so it compounds and reaches ≈ 0 about 70 epochs into the decay half | `linear`: base_lr·(E−e)/(E−E/2) |
# | `SSIM_RANGE` | 255: `pytorch_msssim.ssim` default on [0, 1] images, which makes the SSIM loss almost constant | 1.0 |
# | `CLS_LORA` | `released`: LoRA modules are registered under dotted names and never used, so the classifier is frozen CLIP + MLP head | `fixed`: real LoRA (r = 4) in every transformer MLP |

# %%
RUN_MODE = os.environ.get("DMF_RUN_MODE", "quick")      # "quick" (smoke test) | "full"
PROTOCOL = os.environ.get("DMF_PROTOCOL", "kaggle")     # "kaggle" (one session) | "paper" (1000/500 epochs)

NUM_EXPERTS = 8              # 8 = released code (matches the paper's 18.47 M parameters); 16 = paper text
LR_SCHEDULE = "released"     # "released" | "linear"
SSIM_RANGE = 255.0           # 255.0 = released | 1.0 = intended
CLS_LORA = "released"        # "released" | "fixed"

SEED = 0
SPLIT = {"MSRS": (1083, 188), "RoadScene": (180, 41), "LLVIP": (228, 160)}   # (train, test) -> 1,491 / 389
HARVARD_SPLIT = (160, 24)
CLS_EPOCHS = 10
CROP = 256 if PROTOCOL == "kaggle" else 0
EPOCHS_1, EPOCHS_2 = 1000, 500       # paper; in the "kaggle" protocol these are upper bounds, fitted to the time left
LR_1, LR_2 = 2e-4, 1e-4

SESSION_HOURS = 11.6                 # Kaggle limit is 12 h; keep a margin for saving the output
EVAL_RESERVE_MIN = 50                # minutes kept for inference + metrics
STAGE1_SHARE = 0.62                  # share of the training time given to stage 1 (stage 2 converges faster)
NPROC = max(1, N_GPUS)

if RUN_MODE == "quick":
    SPLIT = {k: (12, 4) for k in SPLIT}
    HARVARD_SPLIT = (8, 4)
    CLS_EPOCHS, EPOCHS_1, EPOCHS_2 = 1, 2, 2
    QUICK_ITERS = 10                 # iterations per pass
else:
    QUICK_ITERS = 0

os.environ["DMF_NUM_EXPERTS"] = str(NUM_EXPERTS)
cfg = dict(RUN_MODE=RUN_MODE, PROTOCOL=PROTOCOL, NUM_EXPERTS=NUM_EXPERTS, LR_SCHEDULE=LR_SCHEDULE,
           SSIM_RANGE=SSIM_RANGE, CLS_LORA=CLS_LORA, SPLIT=SPLIT, HARVARD_SPLIT=HARVARD_SPLIT, CROP=CROP,
           EPOCHS_1=EPOCHS_1, EPOCHS_2=EPOCHS_2, NPROC=NPROC)
json.dump(cfg, open(osp.join(RUNS, "config.json"), "w"), indent=1)
print(json.dumps(cfg, indent=1))
