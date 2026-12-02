# OG-ReID reproduction kit (Kaggle)

| File | What it is |
|---|---|
| [`OG-ReID_Kaggle_Reproduction.ipynb`](OG-ReID_Kaggle_Reproduction.ipynb) | **Self-contained Kaggle notebook.** Embeds the official OG-ReID repository (verbatim, with 8 listed infrastructure patches), prepares Kaggle datasets in the layouts the official loaders expect, trains with the official `train_meta.py` via `torchrun` on 2× T4, and evaluates on the unseen test sets with the official evaluator. |
| [`REPORT.md`](REPORT.md) | Setting, method (EDPS / MOIL / HSE), dataset mapping, and **code-vs-paper observations** verified by running the code. |
| `tools/notebook_src/`, `tools/build_notebook.py` | Notebook sources and the builder that embeds the repository (`python og_reid_reproduction/tools/build_notebook.py <og-reid checkout>`). |

**Quick start on Kaggle:**
1. *GPU T4 x2*, *Internet on*.
2. Attach the datasets:
   * `abhyudaya12/veri-vehicle-re-identification-dataset`
   * `pengcw1/market-1501`
   * `ashfaqsyed/amur-tiger-reidentification`
   * `hanahariri/university-1652`
   * `wildlifedatasets/wildlifereid-10k` (optional: iPanda-50, LeopardID2022, ELPephants, GZGC)
3. Run with `RUN_MODE = "quick"` (about 10 min), then set `RUN_MODE = "full"` and use *Save & Run All*.
4. If the session ends before 60 epochs, attach the notebook's output as an input and run again; training resumes
   from the last epoch checkpoint.
