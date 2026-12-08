# %% [markdown]
# ## Evaluation
# 1. **Inference** (`test_dmf.py`, the procedure of `test_all.py`) on:
#    * the real IVIF test images (MSRS, RoadScene, LLVIP);
#    * Harvard PF / CF;
#    * the synthetic-degradation IVIF test set.
# 2. **Fusion metrics.** SD, AG, EN, SF and Nabf, as reported in the paper, plus MI, SCD, CC and Qabf. They are
#    computed with the Python port of the repository's MATLAB toolbox on grayscale images, against the input
#    sources.
# 3. **Paper comparison.** The real-test numbers are compared with Table I ("Ours", direct fusion) and the Harvard
#    numbers with Table III. Two training-free baselines are evaluated on the same inputs: *average* and
#    *max-intensity* fusion of the Y channel.
# 4. **Restoration** (extra). PSNR/SSIM of the restored visible and infrared images against the clean originals, on
#    the synthetic test set, compared with the degraded inputs.

# %%
EVAL_PARTIAL = False      # True: evaluate the latest F.pth even if stage 2 has not finished
OUT = osp.join(TMP, "outputs")     # ~2 GB of PNGs: kept out of the notebook output (tables go to runs/)
weights = osp.join(RUNS, "F.pth")
can_eval = osp.exists(weights) and (stage_done(2) or EVAL_PARTIAL)
print("evaluate:", can_eval)
TEST_SETS = {}
for k in ivif:
    TEST_SETS[k] = osp.join(DATA, "test", k)
if "Harvard" in PAIRS:
    TEST_SETS["Harvard_PF"] = osp.join(DATA, "test", "Harvard_PF")
    TEST_SETS["Harvard_CF"] = osp.join(DATA, "test", "Harvard_CF")
for k in ivif:
    TEST_SETS[f"syn_{k}"] = osp.join(DATA, "test_syn", k)
if can_eval:
    run([sys.executable, "test_dmf.py", "--weights", weights, "--cls", CLS_CKPT, "--out", OUT, "--sets"]
        + [f"{k}={v}" for k, v in TEST_SETS.items()])

# %%
import dmf_metrics as M

PAPER_T1 = {   # Table I, "Ours", direct fusion (DF)
    "LLVIP": {"SD": 65.212, "AG": 11.375, "EN": 7.878, "SF": 34.740, "Nabf": 0.009},
    "RoadScene": {"SD": 52.747, "AG": 8.876, "EN": 7.601, "SF": 19.541, "Nabf": 0.013},
    "MSRS": {"SD": 45.392, "AG": 4.493, "EN": 7.149, "SF": 11.960, "Nabf": 0.010}}
PAPER_T3 = {   # Table III, "Ours": practical (PF) and challenging (CF) scenarios
    "Harvard_PF": {"SD": 81.989, "AG": 8.534, "EN": 5.747, "SF": 33.368, "Nabf": 0.031},
    "Harvard_CF": {"SD": 85.796, "AG": 7.683, "EN": 4.515, "SF": 32.279, "Nabf": 0.036}}
PAPER = {**PAPER_T1, **PAPER_T3}


def y_channel_u8(rgb_u8):
    a = rgb_u8.astype(np.float64)
    return np.clip(np.round(0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]), 0, 255).astype(np.uint8)


def _eval_one(job):
    name, setdir, outdir = job
    vi = np.asarray(Image.open(osp.join(setdir, "Vis", name)).convert("RGB"))
    ir = np.asarray(Image.open(osp.join(setdir, "Inf", name)).convert("L"))
    rows = []
    fx = np.asarray(Image.open(osp.join(outdir, "fx", name)).convert("RGB"))
    rows.append({"method": "DMFusion", "file": name, **M.fusion_metrics(ir, vi, fx)})
    vy = M.rgb2gray_u8(vi).astype(np.float64)
    rows.append({"method": "avg (baseline)", "file": name,
                 **M.fusion_metrics(ir, vi, np.round((vy + ir) / 2).astype(np.uint8))})
    rows.append({"method": "max (baseline)", "file": name,
                 **M.fusion_metrics(ir, vi, np.maximum(vy, ir).astype(np.uint8))})
    return rows


def _restore_one(job):
    name, setdir, outdir = job
    from pytorch_msssim import ssim as _ssim
    def t(a):
        return torch.tensor(a, dtype=torch.float32)[None, None]
    gv = y_channel_u8(np.asarray(Image.open(osp.join(setdir, "Vis_gt", name)).convert("RGB")))
    gi = np.asarray(Image.open(osp.join(setdir, "Inf_gt", name)).convert("L"))
    dv = y_channel_u8(np.asarray(Image.open(osp.join(setdir, "Vis", name)).convert("RGB")))
    di = np.asarray(Image.open(osp.join(setdir, "Inf", name)).convert("L"))
    rv = y_channel_u8(np.asarray(Image.open(osp.join(outdir, "vi", name)).convert("RGB")))
    ri = np.asarray(Image.open(osp.join(outdir, "ir", name)).convert("L"))
    r = {"file": name}
    for tag, x, g in (("vis_input", dv, gv), ("vis_restored", rv, gv), ("ir_input", di, gi), ("ir_restored", ri, gi)):
        r[f"{tag}_psnr"] = M.psnr(x, g)
        r[f"{tag}_ssim"] = float(_ssim(t(x), t(g), data_range=255.0))
    return r


if can_eval:
    t0 = time.time()
    per_image = []
    for k in TEST_SETS:
        if k.startswith("syn_"):
            continue
        jobs = [(n, TEST_SETS[k], osp.join(OUT, k)) for n in sorted(os.listdir(osp.join(OUT, k, "fx")))]
        for rows in run_pool(_eval_one, jobs):
            for r in rows:
                per_image.append({"dataset": k, **r})
    PI = pd.DataFrame(per_image)
    PI.to_csv(osp.join(RUNS, "metrics_per_image.csv"), index=False)
    cols = ["SD", "AG", "EN", "SF", "Nabf", "Nabf_def", "MI", "SCD", "CC", "Qabf"]
    MEAN = PI.groupby(["dataset", "method"])[cols].mean()
    MEAN.to_csv(osp.join(RUNS, "metrics_mean.csv"))
    print(f"metrics computed in {time.time()-t0:.0f}s")
    rows = []
    for k in [d for d in PAPER if d in MEAN.index.get_level_values(0)]:
        ours = MEAN.loc[(k, "DMFusion")]
        for m in ("SD", "AG", "EN", "SF", "Nabf"):
            rows.append({"dataset": k, "metric": m + ("↓" if m == "Nabf" else "↑"), "paper": PAPER[k][m],
                         "reproduced": round(float(ours[m]), 3),
                         "Δ %": round(100 * (float(ours[m]) - PAPER[k][m]) / PAPER[k][m], 1),
                         "avg baseline": round(float(MEAN.loc[(k, "avg (baseline)")][m]), 3),
                         "max baseline": round(float(MEAN.loc[(k, "max (baseline)")][m]), 3)})
    CMP = pd.DataFrame(rows)
    CMP.to_csv(osp.join(RUNS, "paper_comparison.csv"), index=False)
    print("\n=== Reproduced vs paper (Table I: DF on real test images; Table III: Harvard PF/CF) ===")
    print(CMP.to_string(index=False))
    print("\n=== All metrics (mean over test images) ===")
    print(MEAN.round(4).to_string())

# %%
if can_eval:
    rest = []
    for k in [s for s in TEST_SETS if s.startswith("syn_")]:
        jobs = [(n, TEST_SETS[k], osp.join(OUT, k)) for n in sorted(os.listdir(osp.join(OUT, k, "fx")))]
        lab = pd.read_csv(osp.join(TEST_SETS[k], "labels.csv")).set_index("file")
        for r in run_pool(_restore_one, jobs):
            r.update({"dataset": k[4:], "vis_label": lab.loc[r["file"], "vis_label"],
                      "ir_label": lab.loc[r["file"], "ir_label"]})
            rest.append(r)
    RS = pd.DataFrame(rest)
    RS.to_csv(osp.join(RUNS, "restoration_per_image.csv"), index=False)
    print("=== Restoration on the synthetic test set (Y channel / IR; PSNR dB, SSIM) ===")
    print(RS.groupby("dataset")[[c for c in RS.columns if c.endswith(("psnr", "ssim"))]].mean().round(3).to_string())
    print("\n--- visible, by degradation type ---")
    print(RS.groupby("vis_label")[["vis_input_psnr", "vis_restored_psnr", "vis_input_ssim", "vis_restored_ssim"]]
          .mean().round(3).to_string())
    print("\n--- infrared, by degradation type ---")
    print(RS.groupby("ir_label")[["ir_input_psnr", "ir_restored_psnr", "ir_input_ssim", "ir_restored_ssim"]]
          .mean().round(3).to_string())

# %%
if can_eval:
    shutil.copy(osp.join(OUT, "test_stats.json"), osp.join(RUNS, "test_stats.json"))
    st = json.load(open(osp.join(OUT, "test_stats.json")))
    print("latency (fusion + restoration outputs, batch 1, incl. CLIP):",
          {k: round(v["ms_per_image"], 1) for k, v in st["timing"].items()}, "ms/image")
    use = st["expert_usage"]
    tot = Counter()
    for _gate, d in use.items():
        tot.update({int(e): c for e, c in d.items()})
    print(f"expert selections over all gates and test images (experts per DC-MoE = {NUM_EXPERTS}):",
          dict(sorted(tot.items())))
    groups = {"Core (i%3=0)": 0, "Detail (i%3=1)": 1, "Context (i%3=2)": 2}
    print("by expert type:", {g: sum(c for e, c in tot.items() if e % 3 == r) for g, r in groups.items()})

    # visual check: a few test pairs per dataset
    show = [k for k in TEST_SETS if not k.startswith("syn_")]
    fig, axes = plt.subplots(len(show), 5, figsize=(17, 3.2 * len(show)))
    axes = np.atleast_2d(axes)
    for r, k in enumerate(show):
        n = sorted(os.listdir(osp.join(OUT, k, "fx")))[0]
        ims = [Image.open(osp.join(TEST_SETS[k], "Vis", n)), Image.open(osp.join(TEST_SETS[k], "Inf", n)),
               Image.open(osp.join(OUT, k, "vi", n)), Image.open(osp.join(OUT, k, "ir", n)),
               Image.open(osp.join(OUT, k, "fx", n))]
        for c, (im, t) in enumerate(zip(ims, ["visible / CT", "infrared / MRI", "restored vis", "restored ir", "fused"])):
            axes[r, c].imshow(im, cmap="gray"); axes[r, c].set_title(f"{k}: {t}", fontsize=9); axes[r, c].axis("off")
    plt.tight_layout(); plt.savefig(osp.join(RUNS, "examples.png"), dpi=90); plt.show()

# %% [markdown]
# ## Reading the results
# * **Table I** (paper, "Ours", DF): numbers on the real test images. They are comparable only up to the split: the
#   paper does not list its test files, and our 188 / 41 / 160 selection is a reconstruction.
#   * SD, AG, EN and SF reward contrast and high frequencies, so a fusion that amplifies noise also scores higher.
#     Read them together with Nabf (artifacts; lower is better) and with the two baselines.
#   * `Nabf` uses the toolbox's call order, which is what a table made with this toolbox contains. `Nabf_def` is the
#     metric with the fused image as the first argument (see `dmf_metrics.py`).
# * **Table III** (paper): Harvard PF uses the clean CT-MRI pairs and CF the degraded ones (the paper's recipe).
# * **Training budget.** With `PROTOCOL="kaggle"` the model sees far fewer updates than the paper's 1,000 + 500
#   full-image epochs. `runs/stage*_log.csv` records how many epochs ran.
# * **Restoration table** (extra): shows whether the stage-1 decoders actually remove each synthetic degradation.
# * Everything is saved in `/kaggle/working/runs`: configuration, splits, logs, checkpoints and CSV tables.

# %%
print(f"notebook finished in {(time.time() - T_NOTEBOOK_START)/3600:.2f} h")
for f in sorted(os.listdir(RUNS)):
    print(f"  runs/{f}  ({osp.getsize(osp.join(RUNS, f))/1e6:.1f} MB)")
