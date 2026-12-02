# %% [markdown]
# ## Embedded code: the official OG-ReID repository, written to `SRC_DIR`
# Every `.py` file and the training config of the repository follow, **verbatim**, one cell per file. Only these
# infrastructure patches are applied (each marked `[notebook patch]` in the code):
#
# | File | Patch | Why |
# |---|---|---|
# | `datasets/veri.py` | dataset path = `root` | was hard-coded to `/data0/ReIDData/VeRi/` |
# | `train_meta.py` | `torch.load(..., weights_only=False)` on resume | PyTorch ≥ 2.6 refuses the yacs config stored in the checkpoint |
# | `train_meta.py` | load `optimizer_train` / `scheduler_train` only if present | the checkpoint never stores them, so resuming raised `KeyError` |
# | `utils/logger.py` | log file opened in append mode | keep the log across resumed sessions |
# | `processor/processor_meta.py` | `OGREID_PAIR_GRAD=1` switch | ablation only; unset = official (`no_grad`) behaviour |
# | `processor/processor_meta.py` | `OGREID_MAX_ITERS` cap | quick smoke test only; unset in full runs |
# | `processor/processor_meta.py` | clean stop after the epoch checkpoint once `OGREID_DEADLINE` passes | Kaggle's 12 h limit |
#
# The VeRi viewpoint files (`datasets/keypoint_*.txt`, 8.5 MB) are stored compressed and reduced to the two columns
# the loader reads (image path, view id). That keeps exactly the same images (the loader drops images without a view
# label).

# %%
print("writing the official repository to", SRC_DIR)
for _d in ("config", "configs/object", "datasets", "loss", "model/vit", "model/modules", "model/swin",
           "processor", "solver", "utils"):
    os.makedirs(osp.join(SRC_DIR, _d), exist_ok=True)

# %% [embed-repo]

# %%
_KEYPOINTS = json.loads(gzip.decompress(base64.b64decode("__KEYPOINTS_B64__")).decode())
for _name, _text in _KEYPOINTS.items():
    open(osp.join(SRC_DIR, "datasets", _name), "w").write(_text)
print({k: len(v.splitlines()) for k, v in _KEYPOINTS.items()}, "VeRi keypoint/view lines written")
n_files = len(glob.glob(osp.join(SRC_DIR, "**", "*.py"), recursive=True))
print(f"{n_files} Python files in {SRC_DIR}")
