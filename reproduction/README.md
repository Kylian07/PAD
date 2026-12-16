# PAD reproduction kit

| File | What it is |
|---|---|
| [`PAD_Kaggle_Reproduction.ipynb`](PAD_Kaggle_Reproduction.ipynb) | **Self-contained Kaggle notebook.** Re-implements the official PAD code (no GitHub download), auto-discovers and converts the datasets, trains the lifelong sequence (AKA order-1, optionally followed by the VeRi-776 → VRIC vehicle steps), and evaluates seen and unseen domains. Supports checkpoint/resume across 12 h sessions. |
| [`REPORT.md`](REPORT.md) | Plain-language methodology report: the idea, every component with equations and code pointers, the training/eval protocol, reported numbers, code-vs-paper observations, and how the port was verified. |
| `tools/verify_against_official.py` | Loads the official `pad` package next to the notebook and checks that weights, forward passes, evaluator, and optimiser groups match exactly (CPU, synthetic weights). |
| `tools/make_fake_data.py`, `tools/run_notebook.py` | Build a synthetic `/kaggle/input` (all dataset formats) and execute the notebook headlessly for testing. |
| `tools/notebook_src/`, `tools/build_notebook.py` | Notebook source as plain `.py` cells, and the script that rebuilds the `.ipynb`. |

Quick start on Kaggle: upload the notebook, choose *GPU T4 x2* with *Internet on*, attach the four Kaggle datasets
(`pengcw1/market-1501`, `manaschaiaonon/cuhk-sysu`, `whurobin/dukemtmcreid`, `priyanagda/cuhk03`; the default
`PROTOCOL = "kaggle-4+veh"` runs Market → CUHK-SYSU → Duke → CUHK03, i.e. the paper's order without MSMT17, see
REPORT.md §8.1, and then two vehicle domains, VeRi-776 → VRIC, to test generalized object ReID, see REPORT.md
§8.3). For the vehicle steps also attach the Kaggle datasets `abhyudaya12/veri-vehicle-re-identification-dataset` and
`starkking07/vehicle-reidentification-in-context` (VRIC). `PROTOCOL = "kaggle-4"` gives the person-only run.
Do **not** attach `achrafabid7/msmt17` (it is a model checkpoint, not images). Keep Internet on: the
notebook also downloads the publicly available unseen test sets (VIPeR, GRID, i-LIDS, SenseReID) by itself, run once with `RUN_MODE = "quick"`, then set `RUN_MODE = "full"` and use *Save & Run All*.
