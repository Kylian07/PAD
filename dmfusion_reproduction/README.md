# DMFusion: Kaggle reproduction

`DMFusion_Kaggle_Reproduction.ipynb` reproduces *DMFusion: Degradation-Customized Mixture-of-Experts With Adaptive
Discrimination for Multi-Modal Image Fusion* (Chen et al., IEEE TCSVT 36(6), 2026). It runs on Kaggle with
2× T4 and fits in one 12 h session.

* **Code.** The official repository (CrisT777-JN/DMFusion, mirrored at Kylian07/DMFusion) is embedded verbatim,
  with 2 small patches. `import clip` is served by an open_clip (PyPI) shim. No code is downloaded from GitHub.
* **Data:**
  * LLVIP from Hugging Face (`McCheng/LLVIP`) or an attached Kaggle copy;
  * MSRS, RoadScene and Harvard CT-MRI from an attached copy or from their original image releases;
  * degraded/clean training pairs synthesised in the notebook.
* **Pipeline:**
  * stage 0: degradation classifier (no script in the repo);
  * stage 1: restoration (`train_main0.py` loop);
  * stage 2: fusion (`train_main1.py` loop);
  * evaluation: Python port of the repo's MATLAB metrics, compared with Tables I and III;
  * the **authors' released weights** are evaluated on the same test images before training (direct check of the
    paper's numbers).

See [REPORT.md](REPORT.md) for the methodology, the code-vs-paper findings and how to read the results.

## Run
1. Kaggle → New Notebook → *File → Import Notebook* → this `.ipynb`.
2. *Settings*: **GPU T4 x2**, **Internet On**.
3. Nothing has to be attached. The notebook downloads:
   * LLVIP from Hugging Face (`McCheng/LLVIP`);
   * MSRS, RoadScene and Harvard from their image releases;
   * the authors' pretrained weights and "full datasets" from the Google Drive folders linked in the DMFusion
     README.

   Copies attached under `/kaggle/input` are used first.
4. Run once with `RUN_MODE = "quick"` (about 15 min). Then set `RUN_MODE = "full"` and *Save Version → Save & Run
   All*.
5. If a session stops at the limit, attach the notebook output as an input and run again: it resumes from
   `runs/`.

## Rebuild the notebook
```
python dmfusion_reproduction/tools/build_notebook.py /path/to/DMFusion   # checkout of the official repo
```
`tools/notebook_src/*.py` holds the notebook cells; `tools/extra/*.py` holds the notebook additions written to
`SRC_DIR`.
