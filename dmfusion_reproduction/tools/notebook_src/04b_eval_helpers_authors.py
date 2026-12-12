# %% [markdown]
# ## Helpers: subprocess runner and evaluation (metrics, comparison with the paper's tables)

# %%
def run(cmd, env_extra=None):
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONWARNINGS="ignore", **(env_extra or {}))
    print("$", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, cwd=SRC_DIR, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        if "%|" in line and "it/s" in line:      # drop tqdm bars from library code
            continue
        print(line, end="", flush=True)
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"command failed with exit code {rc}")


def launcher():
    if NPROC > 1:
        return [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={NPROC}"]
    return [sys.executable]


def stage_done(stage):
    ck = osp.join(RUNS, f"stage{stage}_ckpt.pth")
    if not osp.exists(ck):
        return False
    c = torch.load(ck, map_location="cpu", weights_only=False)
    return c["epoch"] + 1 >= c["epochs"]


def hours_left():
    return SESSION_HOURS - (time.time() - T_NOTEBOOK_START) / 3600


# %%
import dmf_metrics as M

TEST_SETS = {}
for k in ivif:
    TEST_SETS[k] = osp.join(DATA, "test", k)
if "Harvard" in PAIRS:
    TEST_SETS["Harvard_PF"] = osp.join(DATA, "test", "Harvard_PF")
    TEST_SETS["Harvard_CF"] = osp.join(DATA, "test", "Harvard_CF")
for k in ivif:
    TEST_SETS[f"syn_{k}"] = osp.join(DATA, "test_syn", k)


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


def fusion_tables(out_dir, prefix, label, sets=None):
    """Metrics for every non-synthetic test set in `out_dir`; writes runs/{prefix}metrics_*.csv and
    runs/{prefix}paper_comparison.csv; prints the comparison with Tables I / III."""
    sets = sets or TEST_SETS
    t0 = time.time()
    per_image = []
    for k in sets:
        if k.startswith("syn_") or not osp.isdir(osp.join(out_dir, k, "fx")):
            continue
        jobs = [(n, sets[k], osp.join(out_dir, k)) for n in sorted(os.listdir(osp.join(out_dir, k, "fx")))]
        for rows in run_pool(_eval_one, jobs):
            for r in rows:
                per_image.append({"dataset": k, **r})
    PI = pd.DataFrame(per_image)
    PI.to_csv(osp.join(RUNS, f"{prefix}metrics_per_image.csv"), index=False)
    cols = ["SD", "AG", "EN", "SF", "Nabf", "Nabf_def", "MI", "SCD", "CC", "Qabf"]
    MEAN = PI.groupby(["dataset", "method"])[cols].mean()
    MEAN.to_csv(osp.join(RUNS, f"{prefix}metrics_mean.csv"))
    print(f"metrics computed in {time.time()-t0:.0f}s")
    rows = []
    for k in [d for d in PAPER if d in MEAN.index.get_level_values(0)]:
        ours = MEAN.loc[(k, "DMFusion")]
        for m in ("SD", "AG", "EN", "SF", "Nabf"):
            rows.append({"dataset": k, "metric": m + ("↓" if m == "Nabf" else "↑"), "paper": PAPER[k][m],
                         label: round(float(ours[m]), 3),
                         "Δ %": round(100 * (float(ours[m]) - PAPER[k][m]) / PAPER[k][m], 1),
                         "avg baseline": round(float(MEAN.loc[(k, "avg (baseline)")][m]), 3),
                         "max baseline": round(float(MEAN.loc[(k, "max (baseline)")][m]), 3)})
    CMP = pd.DataFrame(rows)
    CMP.to_csv(osp.join(RUNS, f"{prefix}paper_comparison.csv"), index=False)
    print(f"\n=== {label} vs paper (Table I: DF on real test images; Table III: Harvard PF/CF) ===")
    print(CMP.to_string(index=False))
    print("\n=== All metrics (mean over test images) ===")
    print(MEAN.round(4).to_string())
    return CMP, MEAN

# %% [markdown]
# ## The authors' released weights (Google Drive, linked in the DMFusion README)
# The README links two Google Drive folders:
# * the **pre-trained weights** (`best_cls.pth`, `F_Base.pth`, `F.pth`);
# * the **"Full Datasets: original datasets used in our experiments"**.
#
# This section:
# 1. downloads the weights with `gdown` (PyPI);
# 2. converts the pickled classifier (only its trained head is needed, see `dmf_authors.py`);
# 3. runs `test_dmf.py` with the authors' `F.pth` on the same real test images (Table I) and on Harvard PF/CF
#    (Table III). The metrics are written as `runs/authors_*.csv`. **This is the most direct check of the paper's
#    numbers**: no training differences, only the test split and the metric port can differ;
# 4. in full mode, lists the authors' dataset folder and (if `DOWNLOAD_AUTHORS_DATA`) downloads it. Every folder in it that has
#    `Vis/` + `Inf/` images is evaluated as an extra test set with the authors' weights.
#
# Nothing here stops the notebook if Google Drive refuses a download (quota, folder size): it prints why and
# continues.

# %%
USE_AUTHORS_WEIGHTS = True
DOWNLOAD_AUTHORS_DATA = True
import dmf_authors as AU

AUTH = osp.join(TMP, "authors")
AUTH_CLS = osp.join(RUNS, "authors_cls_state.pth")
OUT_A = osp.join(TMP, "outputs_authors")
AUTH_SETS = {}


def _find(root, names):
    for dp, _, fs in os.walk(root):
        for f in fs:
            if f in names:
                return osp.join(dp, f)


if USE_AUTHORS_WEIGHTS:
    t0 = time.time()
    listing = AU.list_folder(AU.WEIGHTS_URL)
    print("[authors] weights folder:", listing)
    AU.download_folder(AU.WEIGHTS_URL, osp.join(AUTH, "weights"))
    a_cls = _find(osp.join(AUTH, "weights"), {"best_cls.pth"})
    a_f = _find(osp.join(AUTH, "weights"), {"F.pth"})
    print("[authors] best_cls.pth:", a_cls, "| F.pth:", a_f)
    if a_cls and a_f:
        n_cls = AU.convert_cls(a_cls, AUTH_CLS)
        n_exp = AU.num_experts(a_f)
        print(f"[authors] classifier: {n_cls} degradation classes | fusion network: {n_exp} experts per DC-MoE")
        if DOWNLOAD_AUTHORS_DATA and RUN_MODE == "full":     # size unknown: not in the smoke test
            print("[authors] dataset folder:", AU.list_folder(AU.DATA_URL))
            AU.download_folder(AU.DATA_URL, osp.join(AUTH, "data"))
            _extract_archives(osp.join(AUTH, "data"))
            for dp, dns, _ in os.walk(osp.join(AUTH, "data")):
                if {"Vis", "Inf"} <= set(dns) and imgs(osp.join(dp, "Inf")):
                    rel = osp.relpath(dp, osp.join(AUTH, "data")).replace(os.sep, "_")
                    AUTH_SETS[f"authors_{rel}"] = dp
                    extra = " (has Vis_gt/Inf_gt: degraded/clean training pairs)" if "Vis_gt" in dns else ""
                    print(f"[authors]   test-able folder {rel}: {len(imgs(osp.join(dp, 'Inf')))} pairs{extra}")
        sets = {k: v for k, v in TEST_SETS.items() if not k.startswith("syn_")}
        sets.update(AUTH_SETS)
        run([sys.executable, "test_dmf.py", "--weights", a_f, "--cls", AUTH_CLS, "--out", OUT_A, "--sets"]
            + [f"{k}={v}" for k, v in sets.items()], env_extra={"DMF_NUM_EXPERTS": str(n_exp)})
        AUTH_CMP, AUTH_MEAN = fusion_tables(OUT_A, "authors_", "authors' weights", sets)
        shutil.copy(osp.join(OUT_A, "test_stats.json"), osp.join(RUNS, "authors_test_stats.json"))
    else:
        print("[authors] weights not available: skipped")
    print(f"[authors] section took {(time.time()-t0)/60:.1f} min")
