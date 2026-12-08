# %% [markdown]
# ## Embedded code
# ### 1. The official DMFusion repository, written to `SRC_DIR`
# Every `.py` file of the repository follows **verbatim**, one cell per file. Only these patches are applied (each
# is marked `[notebook patch]` in the code):
#
# | File | Patch | Why |
# |---|---|---|
# | `models/common.py` | Sobel kernels `.cuda()` → `.to(input.device)` | runs on any device; identical on GPU |
# | `models/vir_branch.py` | `MoEBlock(num_experts=8)` default read from `DMF_NUM_EXPERTS` (default 8) | `NUM_EXPERTS` switch; unset = released |
#
# `models/cls_model.py` imports `clip`, the GitHub-only OpenAI package. Section 2 provides a `clip.py` shim with the
# same `clip.load` call, built on open_clip from PyPI.
#
# `train_main0.py`, `train_main1.py` and `test_all.py` are written for reference. They are not run directly:
# * they load the classifier as a pickled object (`torch.load('./best_cls.pth')`), which nobody can regenerate
#   without the authors' environment;
# * they hard-code a single GPU and fixed folders.
#
# The loops of `train_main0.py` and `train_main1.py` are reproduced line for line in `train_dmf.py`
# (section 2). The test procedure of `test_all.py` is reproduced in `test_dmf.py`.

# %%
print("writing the official repository to", SRC_DIR)
for _d in ("models", "data_loader"):
    os.makedirs(osp.join(SRC_DIR, _d), exist_ok=True)

# %% [embed-repo]

# %% [markdown]
# ### 2. Notebook additions (not in the repository)
# | File | Role |
# |---|---|
# | `clip.py` | shim for `import clip` (open_clip, OpenAI ViT-B/32 weights) |
# | `dmf_lora.py` | builds the official `LoraCLIP`; `CLS_LORA="fixed"` inserts working LoRA adapters |
# | `dmf_degrade.py` | degradation synthesis (training pairs, synthetic test, Harvard recipe of Sec. IV-D) |
# | `train_cls.py` | stage 0: degradation classifier |
# | `train_dmf.py` | stages 1 and 2: the official training loops + DDP / resume / time limit |
# | `test_dmf.py` | inference as in `test_all.py`, padding to a multiple of 32, latency, expert-usage counts |
# | `dmf_metrics.py` | Python port of the MATLAB metrics in `Evaluation/` |

# %% [embed-extra]

# %%
sys.path.insert(0, SRC_DIR)
n_files = len(glob.glob(osp.join(SRC_DIR, "**", "*.py"), recursive=True))
print(f"{n_files} Python files in {SRC_DIR}")
