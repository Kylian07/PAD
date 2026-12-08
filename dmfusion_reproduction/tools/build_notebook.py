"""Build DMFusion_Kaggle_Reproduction.ipynb from tools/notebook_src/*.py and tools/extra/*.py.

Cells are separated by `# %%` markers (`# %% [markdown]` for text).
  `# %% [embed-repo]`  -> one `%%writefile` cell per .py file of the official repository (github.com/CrisT777-JN/
                          DMFusion, mirrored at Kylian07/DMFusion), verbatim except for PATCHES (each must match the
                          stated number of times, so a changed upstream file fails loudly);
  `# %% [embed-extra]` -> one `%%writefile` cell per notebook addition in tools/extra/.

Usage:  python dmfusion_reproduction/tools/build_notebook.py [path/to/dmfusion checkout]
"""
import glob
import os
import os.path as osp
import re
import sys

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = osp.dirname(osp.abspath(__file__))
SRC = osp.join(HERE, "notebook_src")
EXTRA = osp.join(HERE, "extra")
REPO = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("DMF_REPO", "/home/user/kylian07/dmfusion")
OUT = osp.join(HERE, "..", "DMFusion_Kaggle_Reproduction.ipynb")

# (file, old, new, expected count)
PATCHES = [
    ("models/common.py", "]).reshape(1, 1, 3, 3).cuda()\n",
     "]).reshape(1, 1, 3, 3).to(input.device)  # [notebook patch] was .cuda()\n", 2),
    ("models/vir_branch.py",
     "    def __init__(self, dim=16, out_channels=32, num_experts=8, top_k=2):\n",
     "    def __init__(self, dim=16, out_channels=32,\n"
     "                 num_experts=int(__import__('os').environ.get('DMF_NUM_EXPERTS', 8)),  # [notebook patch]\n"
     "                 top_k=2):\n", 1),
]


def repo_files():
    out = []
    for f in sorted(glob.glob(osp.join(REPO, "**", "*.py"), recursive=True)):
        rel = osp.relpath(f, REPO)
        if "/.git/" not in f and "__pycache__" not in rel:
            out.append(rel)
    return out


def patched(rel):
    src = open(osp.join(REPO, rel)).read()
    for f, old, new, n in PATCHES:
        if f == rel:
            assert src.count(old) == n, f"patch target found {src.count(old)}x (expected {n}) in {rel}: {old[:60]!r}"
            src = src.replace(old, new)
    return src


cells = []
for f in sorted(glob.glob(osp.join(SRC, "*.py"))):
    parts = re.split(r"^# %%(.*)$", open(f).read(), flags=re.M)
    for marker, body in zip(parts[1::2], parts[2::2]):
        body = body.strip("\n")
        if "[embed-repo]" in marker:
            for rel in repo_files():
                cells.append(new_code_cell(f"%%writefile {{SRC_DIR}}/{rel}\n" + patched(rel).rstrip("\n") + "\n"))
            continue
        if "[embed-extra]" in marker:
            for p in sorted(glob.glob(osp.join(EXTRA, "*.py"))):
                cells.append(new_code_cell(f"%%writefile {{SRC_DIR}}/{osp.basename(p)}\n"
                                           + open(p).read().rstrip("\n") + "\n"))
            continue
        if not body.strip():
            continue
        if "[markdown]" in marker:
            cells.append(new_markdown_cell("\n".join(l[2:] if l.startswith("# ") else l.lstrip("#")
                                                     for l in body.split("\n"))))
        else:
            cells.append(new_code_cell(body))

assert {f for f, *_ in PATCHES} <= set(repo_files())
nb = new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
    "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}})
nbformat.validate(nb)
nbformat.write(nb, OUT)
print(f"{len(cells)} cells ({len(repo_files())} repo files embedded, {len(PATCHES)} patches, "
      f"{len(glob.glob(osp.join(EXTRA, '*.py')))} notebook additions) -> {osp.normpath(OUT)}")
