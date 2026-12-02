"""Build OG-ReID_Kaggle_Reproduction.ipynb from tools/notebook_src/*.py.

Cells are separated by `# %%` markers (`# %% [markdown]` for text). A line `# %% [embed-repo]` expands into one
`%%writefile` cell per file of the official repository (github.com/whucsy/OG-ReID, mirrored at Kylian07/OG-ReID),
copied verbatim except for the patches in PATCHES (each must match exactly once, so a changed upstream file fails
loudly). The two VeRi keypoint files (8.5 MB) are embedded gzip+base64-compressed, reduced to the two columns the
official loader reads (path and view id). `__KEYPOINTS_B64__` in the sources is replaced by that blob.

Usage:  python og_reid_reproduction/tools/build_notebook.py [path/to/og-reid checkout]
"""
import base64
import glob
import gzip
import json
import os
import os.path as osp
import re
import sys

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = osp.dirname(osp.abspath(__file__))
SRC = osp.join(HERE, "notebook_src")
REPO = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("OG_REPO", "/home/user/kylian07/og-reid")
OUT = osp.join(HERE, "..", "OG-ReID_Kaggle_Reproduction.ipynb")

# (file, old, new): infrastructure fixes only; every one is listed in the notebook and the report.
PATCHES = [
    # 1) VeRi path was hard-coded to the authors' server.
    ("datasets/veri.py",
     "        self.dataset_dir = '/data0/ReIDData/VeRi/' # osp.join(root, self.dataset_dir)\n",
     "        self.dataset_dir = root  # [notebook patch] was hard-coded '/data0/ReIDData/VeRi/'\n"),
    # 2) Resume: PyTorch >= 2.6 loads with weights_only=True, which refuses the yacs config stored in the checkpoint.
    ("train_meta.py",
     "        ckpt_state = torch.load(cfg.RESUME, map_location=device)\n",
     "        ckpt_state = torch.load(cfg.RESUME, map_location=device, weights_only=False)  # [notebook patch]\n"),
    # 3) Resume: the checkpoint never stores optimizer_train / scheduler_train, so resuming raised KeyError.
    ("train_meta.py",
     "            optimizer_train.load_state_dict(ckpt_state[\"optimizer_train\"])\n",
     "            if \"optimizer_train\" in ckpt_state:  # [notebook patch] never saved by processor_meta.py\n"
     "                optimizer_train.load_state_dict(ckpt_state[\"optimizer_train\"])\n"),
    ("train_meta.py",
     "            scheduler_train.load_state_dict(ckpt_state[\"scheduler_train\"])\n",
     "            if \"scheduler_train\" in ckpt_state:  # [notebook patch]\n"
     "                scheduler_train.load_state_dict(ckpt_state[\"scheduler_train\"])\n"),
    # 4) Log file: append on resume instead of overwriting.
    ("utils/logger.py",
     "            fh = logging.FileHandler(os.path.join(save_dir, \"train_log.txt\"), mode='w')\n",
     "            fh = logging.FileHandler(os.path.join(save_dir, \"train_log.txt\"), mode='a')  # [notebook patch]\n"),
    # 5) Optional ablation switch: the released pairwise-alignment term computes its distances under no_grad, so it
    #    carries no gradient. OGREID_PAIR_GRAD=1 computes them with gradient (the paper's Eq. 8). Default: official.
    ("processor/processor_meta.py",
     "    def _sample_dists(feats, labs):\n        with torch.no_grad():\n",
     "    def _sample_dists(feats, labs):\n"
     "        import contextlib  # [notebook patch] OGREID_PAIR_GRAD=1 -> gradient-carrying ablation; default = official\n"
     "        with (contextlib.nullcontext() if os.environ.get(\"OGREID_PAIR_GRAD\") == \"1\" else torch.no_grad()):\n"),
    # 6) Quick smoke test only: cap iterations per epoch when OGREID_MAX_ITERS is set (unset in full runs).
    ("processor/processor_meta.py",
     "        for n_iter, (meta_train_batch, meta_test_batch) in enumerate(train_loader):\n",
     "        for n_iter, (meta_train_batch, meta_test_batch) in enumerate(train_loader):\n"
     "            if os.environ.get(\"OGREID_MAX_ITERS\") and n_iter >= int(os.environ[\"OGREID_MAX_ITERS\"]):\n"
     "                break  # [notebook patch] quick smoke test only\n"),
    # 7) Kaggle session limit: after the per-epoch checkpoint is written, stop cleanly (all ranks together) once the
    #    deadline in OGREID_DEADLINE has passed. The checkpoint is kept so the next session resumes from it.
    ("processor/processor_meta.py",
     "        if epoch % checkpoint_period == 0:\n",
     "        _stop = torch.tensor([1 if time.time() > float(os.environ.get(\"OGREID_DEADLINE\", \"inf\")) else 0],\n"
     "                             device=device)  # [notebook patch] clean stop before the Kaggle session limit\n"
     "        if dist.is_available() and dist.is_initialized():\n"
     "            dist.broadcast(_stop, 0)\n"
     "        if int(_stop.item()) == 1 and epoch < epochs:\n"
     "            logger.info(f\"[time] session budget reached after epoch {epoch}: checkpoint kept, re-run to resume\")\n"
     "            return\n"
     "        if epoch % checkpoint_period == 0:\n"),
]

SKIP = {"datasets/keypoint_train.txt", "datasets/keypoint_test.txt"}


def repo_files():
    files = sorted(glob.glob(osp.join(REPO, "**", "*.py"), recursive=True) +
                   glob.glob(osp.join(REPO, "configs", "**", "*.yml"), recursive=True))
    return [osp.relpath(f, REPO) for f in files if "/.git/" not in f]


def patched(rel):
    src = open(osp.join(REPO, rel)).read()
    for f, old, new in PATCHES:
        if f == rel:
            assert src.count(old) == 1, f"patch target not found exactly once in {rel}: {old[:60]!r}"
            src = src.replace(old, new)
    return src


def keypoints_b64():
    out = {}
    for name in ("keypoint_train.txt", "keypoint_test.txt"):
        lines = open(osp.join(REPO, "datasets", name)).read().splitlines()
        out[name] = "\n".join(f"{l.split(' ')[0]} {l.split(' ')[-1]}" for l in lines if l.strip()) + "\n"
    return base64.b64encode(gzip.compress(json.dumps(out).encode(), 9)).decode()


cells = []
for f in sorted(glob.glob(osp.join(SRC, "*.py"))):
    text = open(f).read().replace("__KEYPOINTS_B64__", keypoints_b64())
    parts = re.split(r"^# %%(.*)$", text, flags=re.M)
    for marker, body in zip(parts[1::2], parts[2::2]):
        body = body.strip("\n")
        if "[embed-repo]" in marker:
            for rel in repo_files():
                if rel in SKIP:
                    continue
                cells.append(new_code_cell(f"%%writefile {{SRC_DIR}}/{rel}\n" + patched(rel).rstrip("\n") + "\n"))
            continue
        if not body.strip():
            continue
        if "[markdown]" in marker:
            cells.append(new_markdown_cell("\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.split("\n"))))
        else:
            cells.append(new_code_cell(body))

used = {f for f, _, _ in PATCHES}
assert used <= set(repo_files()), used - set(repo_files())
nb = new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
    "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}})
nbformat.validate(nb)
nbformat.write(nb, OUT)
print(f"{len(cells)} cells ({len(repo_files())} repo files embedded, {len(PATCHES)} patches) -> {osp.normpath(OUT)}")
