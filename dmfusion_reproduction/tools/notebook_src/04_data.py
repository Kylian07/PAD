# %% [markdown]
# ## Data: find or download, split, synthesise degradations
#
# Each dataset is first looked for under `/kaggle/input`, then downloaded:
# * MSRS, RoadScene and Harvard from their original releases (the GitHub repositories hold the images; a ZIP of
#   images is downloaded);
# * LLVIP from Hugging Face (`McCheng/LLVIP`). Archives are unpacked; a parquet export is converted to
#   `visible/` + `infrared/` folders.
#
# **Degradation synthesis** (`dmf_degrade.py`; parameters are drawn per file from a fixed seed).
#
# *Visible images:* one of five types.
#
# | Type | Prob. | Recipe |
# |---|---|---|
# | clean | 10 % | unchanged |
# | low light | 22.5 % | γ ∈ [1.5, 2.5], scale ∈ [0.15, 0.45], plus Poisson-Gaussian sensor noise. Only on images that are not already dark: MSRS night images are skipped |
# | over-exposure | 22.5 % | gain ∈ [1.6, 2.6], offset ∈ [0.05, 0.25], clipped |
# | Gaussian noise | 22.5 % | σ ∈ [10, 40]/255 |
# | blur | 22.5 % | Gaussian σ ∈ [1, 3], or motion blur with length 7–15 px |
#
# *Infrared images:* one of four types.
#
# | Type | Prob. | Recipe |
# |---|---|---|
# | clean | 10 % | unchanged |
# | low contrast | 30 % | y = a·x + b, a ∈ [0.3, 0.6], b ∈ [0.1, 0.35] |
# | noise | 30 % | as for visible |
# | blur | 30 % | as for visible, or ×2–4 down-up sampling (low resolution) |
#
# *Coupled degradations:* with probability 0.3, a non-noise degradation also gets mild noise (σ 3–10).
#
# *Medical (paper Sec. IV-D, exact):*
# * MRI: column-wise low-frequency bias field ("vertical banding"), amplitude 3/255;
# * CT: y = 0.40x + 0.114, then 4× down-sampling and bicubic up-sampling.
#
# The classifier is trained on these 7 classes: clean, low light, over-exposure, noise, blur, low contrast, stripe.
#
# **Layouts written (`/tmp/dmf/data`):**
# * `datasets1/{Vis,Inf,Vis_gt,Inf_gt}` + `labels.csv`: the IVIF training pairs, read by `msrs_data1.py` with task 0;
# * `Havard-noise/{CT,MRI,CT_gt,MRI_gt}`: the medical training pairs, read with task 1;
# * `test/<dataset>/{Vis,Inf}`: the **real** test images (the paper's "direct fusion" setting);
# * `test/Harvard_PF` (clean) and `test/Harvard_CF` (degraded): the paper's practical and challenging medical
#   scenarios;
# * `test_syn/<dataset>/{Vis,Inf,Vis_gt,Inf_gt}`: the IVIF test pairs with seeded synthetic degradations, used to
#   measure restoration with PSNR/SSIM. This is an extra not in the paper.

# %%
ALLOW_DOWNLOAD = True
SOURCES = {   # dataset release pages (images only); used when no attached copy is found
    "MSRS": "https://codeload.github.com/Linfeng-Tang/MSRS/zip/refs/heads/main",
    "RoadScene": "https://codeload.github.com/hanna-xu/RoadScene/zip/refs/heads/master",
    "Harvard": "https://codeload.github.com/xianming-gu/Havard-Medical-Image-Fusion-Datasets/zip/refs/heads/main",
}
IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def imgs(d):
    return sorted(f for f in os.listdir(d) if f.lower().endswith(IMG_EXT)) if osp.isdir(d) else []


def walk_dirs(root, max_depth=6):
    root = osp.abspath(root)
    for dp, dns, _ in os.walk(root, followlinks=True):
        if dp[len(root):].count(os.sep) >= max_depth:
            dns[:] = []
        yield dp, set(dns)


def find_msrs(root):
    for dp, dns in walk_dirs(root):
        if {"train", "test"} <= dns and imgs(osp.join(dp, "train", "vi")) and imgs(osp.join(dp, "test", "ir")):
            return dp


def find_roadscene(root):
    for dp, dns in walk_dirs(root):
        if "cropinfrared" in dns and ({"crop_LR_visible", "crop_HR_visible"} & dns):
            return dp


def find_harvard(root):
    for dp, dns in walk_dirs(root):
        if {"train", "test"} <= dns and osp.basename(dp) == "CT-MRI" and imgs(osp.join(dp, "test", "CT")):
            return dp
    for dp, dns in walk_dirs(root):
        if {"CT", "MRI"} <= dns and imgs(osp.join(dp, "CT")):
            return dp


def find_llvip(root):
    for dp, dns in walk_dirs(root):
        if {"infrared", "visible"} <= dns:
            return dp


def fetch(name, finder):
    for root in (INPUT_ROOT, osp.join(TMP, "raw", name)):
        if osp.isdir(root):
            hit = finder(root)
            if hit:
                print(f"[data] {name}: {hit}")
                return hit
    if not (ALLOW_DOWNLOAD and name in SOURCES):
        print(f"[data] {name}: NOT FOUND (attach it as a Kaggle input)")
        return None
    dst = osp.join(TMP, "raw", name)
    os.makedirs(dst, exist_ok=True)
    zp = osp.join(TMP, "raw", f"{name}.zip")
    t0 = time.time()
    print(f"[data] {name}: downloading the dataset release ...", flush=True)
    urllib.request.urlretrieve(SOURCES[name], zp)
    with zipfile.ZipFile(zp) as z:
        z.extractall(dst)
    os.remove(zp)
    hit = finder(dst)
    print(f"[data] {name}: {hit} ({time.time()-t0:.0f}s)")
    return hit


HF_SOURCES = {"LLVIP": "McCheng/LLVIP"}   # Hugging Face dataset repos (used if no attached copy is found)


def _extract_archives(root):
    import tarfile
    for dp, _, fs in os.walk(root):
        for f in fs:
            p = osp.join(dp, f)
            try:
                if f.lower().endswith(".zip"):
                    with zipfile.ZipFile(p) as z:
                        z.extractall(dp)
                elif f.lower().endswith((".tar", ".tar.gz", ".tgz")):
                    with tarfile.open(p) as t:
                        try:
                            t.extractall(dp, filter="data")
                        except TypeError:          # Python without extraction filters
                            t.extractall(dp)
                else:
                    continue
                os.remove(p)
                print("[data]   extracted", f)
            except Exception as e:
                print("[data]   could not extract", f, repr(e)[:120])


def _parquet_to_folders(root):
    """HF parquet export -> visible/<split>/, infrared/<split>/ (image columns detected by name)."""
    import io as _io
    pqs = sorted(glob.glob(osp.join(root, "**", "*.parquet"), recursive=True))
    if not pqs:
        return
    print(f"[data]   converting {len(pqs)} parquet file(s)")
    for p in pqs:
        split = "test" if re.search(r"test|val", osp.basename(p), re.I) else "train"
        df = pd.read_parquet(p)
        cols = {c.lower(): c for c in df.columns}
        vis = next((cols[c] for c in cols if re.search(r"vis|rgb", c)), None)
        ir = next((cols[c] for c in cols if re.search(r"ir|infra|thermal|lwir", c) and cols[c] != vis), None)
        if vis is None or ir is None:
            print("[data]   columns not recognised:", list(df.columns)); return
        for d in ("visible", "infrared"):
            os.makedirs(osp.join(root, "llvip_from_parquet", d, split), exist_ok=True)
        for i, row in df.iterrows():
            stem = None
            for c in df.columns:
                if c not in (vis, ir) and isinstance(row[c], str) and len(row[c]) < 80:
                    stem = osp.splitext(osp.basename(row[c]))[0]; break
            stem = stem or f"{osp.splitext(osp.basename(p))[0]}_{i:06d}"
            for c, d in ((vis, "visible"), (ir, "infrared")):
                v = row[c]
                b = v.get("bytes") if isinstance(v, dict) else v
                Image.open(_io.BytesIO(b)).save(osp.join(root, "llvip_from_parquet", d, split, stem + ".png"))


def fetch_hf(name, finder):
    hit = finder(INPUT_ROOT) if osp.isdir(INPUT_ROOT) else None
    dst = osp.join(TMP, "raw", name)
    if not hit and osp.isdir(dst):
        hit = finder(dst)
    if hit:
        print(f"[data] {name}: {hit}")
        return hit
    if not (ALLOW_DOWNLOAD and name in HF_SOURCES):
        print(f"[data] {name}: NOT FOUND (attach it as a Kaggle input)"); return None
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], check=True)
        from huggingface_hub import snapshot_download
    t0 = time.time()
    print(f"[data] {name}: downloading Hugging Face dataset {HF_SOURCES[name]} ...", flush=True)
    try:
        snapshot_download(repo_id=HF_SOURCES[name], repo_type="dataset", local_dir=dst)
    except Exception as e:
        print(f"[data] {name}: Hugging Face download failed: {repr(e)[:300]}"); return None
    _extract_archives(dst)
    hit = finder(dst)
    if not hit:
        _parquet_to_folders(dst)
        hit = finder(dst)
    if not hit:
        print(f"[data] {name}: downloaded, but no infrared/ + visible/ folders were found. Layout:")
        for dp, dns, fs in list(os.walk(dst))[:25]:
            print("   ", dp[len(dst):] or "/", f"{len(dns)} dirs, {len(fs)} files", fs[:3])
    print(f"[data] {name}: {hit} ({time.time()-t0:.0f}s)")
    return hit


RAW = {"MSRS": fetch("MSRS", find_msrs), "RoadScene": fetch("RoadScene", find_roadscene),
       "LLVIP": fetch_hf("LLVIP", find_llvip), "Harvard": fetch("Harvard", find_harvard)}

# %%
def pick_n(lst, n, salt):
    lst = sorted(lst)
    if n >= len(lst):
        return lst
    return sorted(random.Random(f"{SEED}-{salt}").sample(lst, n))


def make_pairs():
    """-> {dataset: {"train": [(vis_path, ir_path, out_name)], "test": [...]}}"""
    P = {}
    if RAW["MSRS"]:
        r = RAW["MSRS"]
        tr = [(osp.join(r, "train/vi", f), osp.join(r, "train/ir", f), f"MSRS_{osp.splitext(f)[0]}.png")
              for f in imgs(osp.join(r, "train/vi"))]
        te = [(osp.join(r, "test/vi", f), osp.join(r, "test/ir", f), f"MSRS_{osp.splitext(f)[0]}.png")
              for f in imgs(osp.join(r, "test/vi"))]
        P["MSRS"] = {"train": pick_n(tr, SPLIT["MSRS"][0], "msrs-tr"), "test": pick_n(te, SPLIT["MSRS"][1], "msrs-te")}
    if RAW["RoadScene"]:
        r = RAW["RoadScene"]
        vdir = osp.join(r, "crop_LR_visible") if osp.isdir(osp.join(r, "crop_LR_visible")) else osp.join(r, "crop_HR_visible")
        names = [f for f in imgs(vdir) if osp.exists(osp.join(r, "cropinfrared", f))]
        allp = [(osp.join(vdir, f), osp.join(r, "cropinfrared", f), f"Road_{osp.splitext(f)[0]}.png") for f in names]
        te = pick_n(allp, SPLIT["RoadScene"][1], "road-te")
        rest = [p for p in allp if p not in te]
        P["RoadScene"] = {"train": pick_n(rest, SPLIT["RoadScene"][0], "road-tr"), "test": te}
    if RAW["LLVIP"]:
        r = RAW["LLVIP"]
        def lst(sub):
            vd, idr = osp.join(r, "visible", sub), osp.join(r, "infrared", sub)
            return [(osp.join(vd, f), osp.join(idr, f), f"LLVIP_{osp.splitext(f)[0]}.png") for f in imgs(vd)
                    if osp.exists(osp.join(idr, f))]
        if osp.isdir(osp.join(r, "visible", "train")):
            tr_all, te_all = lst("train"), lst("test")
        else:                                           # flat copy: split by name
            a = lst("")
            te_all, tr_all = a[: len(a) // 5], a[len(a) // 5:]
        P["LLVIP"] = {"train": pick_n(tr_all, SPLIT["LLVIP"][0], "llvip-tr"),
                      "test": pick_n(te_all, SPLIT["LLVIP"][1], "llvip-te")}
    if RAW["Harvard"]:
        r = RAW["Harvard"]
        def lst(d):
            return [(osp.join(d, "CT", f), osp.join(d, "MRI", f), f"HAV_{osp.splitext(f)[0]}.png")
                    for f in imgs(osp.join(d, "CT")) if osp.exists(osp.join(d, "MRI", f))]
        if osp.isdir(osp.join(r, "test")):
            tr, te = lst(osp.join(r, "train")), lst(osp.join(r, "test"))
        else:
            a = lst(r)
            te = pick_n(a, HARVARD_SPLIT[1], "hav-te")
            tr = [p for p in a if p not in te]
        P["Harvard"] = {"train": pick_n(tr, HARVARD_SPLIT[0], "hav-tr"), "test": pick_n(te, HARVARD_SPLIT[1], "hav-te")}
    return P


PAIRS = make_pairs()
paper_counts = {"train": 1491, "test": 389}
for k, v in PAIRS.items():
    print(f"{k:10s} train {len(v['train']):5d}  test {len(v['test']):4d}")
ivif = [k for k in PAIRS if k != "Harvard"]
print(f"IVIF total: train {sum(len(PAIRS[k]['train']) for k in ivif)} (paper {paper_counts['train']}), "
      f"test {sum(len(PAIRS[k]['test']) for k in ivif)} (paper {paper_counts['test']})")
json.dump({k: {s: [p[2] for p in v[s]] for s in v} for k, v in PAIRS.items()},
          open(osp.join(RUNS, "splits.json"), "w"), indent=0)
assert ivif, "no infrared-visible dataset found"

# %%
from multiprocessing import Pool
import dmf_degrade as DG


def _load_pair(vp, ip):
    v = Image.open(vp)
    v = v.convert("RGB") if v.mode != "L" else v
    i = Image.open(ip).convert("L")
    if i.size != v.size:
        i = i.resize(v.size, Image.BILINEAR)
    return v, i


def _save(im, path):
    im.save(path, compress_level=1)


def synth_ivif(job):
    vp, ip, name, root, seed_key, write_gt = job
    v, i = _load_pair(vp, ip)
    rng = DG.file_rng(seed_key, name)
    vf, inf = DG.to_f(v), DG.to_f(i)
    if vf.ndim == 2:
        vf = np.repeat(vf[..., None], 3, 2)
    vd, vk, vpar = DG.degrade_vis(vf, rng)
    idg, ik, ipar = DG.degrade_ir(inf, rng)
    _save(DG.to_pil(vd), osp.join(root, "Vis", name))
    _save(DG.to_pil(idg), osp.join(root, "Inf", name))
    if write_gt:
        _save(v.convert("RGB"), osp.join(root, "Vis_gt", name))
        _save(i, osp.join(root, "Inf_gt", name))
    return {"file": name, "pair": name, "vis_label": vk, "ir_label": ik,
            "vis_params": json.dumps(vpar), "ir_params": json.dumps(ipar)}


def synth_med(job):
    cp, mp, name, root, seed_key, dirs = job
    ct, mri = Image.open(cp).convert("L"), Image.open(mp).convert("L")
    rng = DG.file_rng(seed_key, name)
    cd, ck, cpar = DG.ct_lowcontrast_blur(DG.to_f(ct))
    md, mk, mpar = DG.mri_banding(DG.to_f(mri), rng)
    dv, di, gv, gi = dirs
    _save(DG.to_pil(cd), osp.join(root, dv, name))
    _save(DG.to_pil(md), osp.join(root, di, name))
    if gv:
        _save(ct, osp.join(root, gv, name)); _save(mri, osp.join(root, gi, name))
    return {"file": name, "pair": name, "vis_label": ck, "ir_label": mk,
            "vis_params": json.dumps(cpar), "ir_params": json.dumps(mpar)}


def copy_real(job):
    vp, ip, name, root = job
    v, i = _load_pair(vp, ip)
    _save(v.convert("RGB"), osp.join(root, "Vis", name))
    _save(i, osp.join(root, "Inf", name))


def run_pool(fn, jobs):
    with Pool(min(8, os.cpu_count() or 2)) as p:
        return p.map(fn, jobs, chunksize=4)


stamp = osp.join(DATA, "READY.json")
want = {"splits": {k: {s: len(v[s]) for s in v} for k, v in PAIRS.items()}, "seed": SEED}
if osp.exists(stamp) and json.load(open(stamp)) == want:
    print("prepared data already present:", DATA)
else:
    t0 = time.time()
    shutil.rmtree(DATA, ignore_errors=True)
    D1 = osp.join(DATA, "datasets1")
    for d in ("Vis", "Inf", "Vis_gt", "Inf_gt"):
        os.makedirs(osp.join(D1, d), exist_ok=True)
    rows = run_pool(synth_ivif, [(vp, ip, n, D1, f"train{SEED}", True) for k in ivif for vp, ip, n in PAIRS[k]["train"]])
    pd.DataFrame(rows).to_csv(osp.join(D1, "labels.csv"), index=False)
    for k in ivif:
        R = osp.join(DATA, "test", k)
        S = osp.join(DATA, "test_syn", k)
        for d in ("Vis", "Inf"):
            os.makedirs(osp.join(R, d), exist_ok=True)
        for d in ("Vis", "Inf", "Vis_gt", "Inf_gt"):
            os.makedirs(osp.join(S, d), exist_ok=True)
        run_pool(copy_real, [(vp, ip, n, R) for vp, ip, n in PAIRS[k]["test"]])
        rows = run_pool(synth_ivif, [(vp, ip, n, S, f"test{SEED}", True) for vp, ip, n in PAIRS[k]["test"]])
        pd.DataFrame(rows).to_csv(osp.join(S, "labels.csv"), index=False)
    if "Harvard" in PAIRS:
        H = osp.join(DATA, "Havard-noise")
        for d in ("CT", "MRI", "CT_gt", "MRI_gt"):
            os.makedirs(osp.join(H, d), exist_ok=True)
        rows = run_pool(synth_med, [(cp, mp, n, H, f"train{SEED}", ("CT", "MRI", "CT_gt", "MRI_gt"))
                                    for cp, mp, n in PAIRS["Harvard"]["train"]])
        pd.DataFrame(rows).to_csv(osp.join(H, "labels.csv"), index=False)
        PF, CF = osp.join(DATA, "test", "Harvard_PF"), osp.join(DATA, "test", "Harvard_CF")
        for R in (PF, CF):
            for d in ("Vis", "Inf"):
                os.makedirs(osp.join(R, d), exist_ok=True)
        run_pool(copy_real, [(cp, mp, n, PF) for cp, mp, n in PAIRS["Harvard"]["test"]])
        run_pool(synth_med, [(cp, mp, n, CF, f"test{SEED}", ("Vis", "Inf", None, None))
                             for cp, mp, n in PAIRS["Harvard"]["test"]])
    json.dump(want, open(stamp, "w"))
    print(f"data prepared in {(time.time()-t0)/60:.1f} min")

lab = pd.read_csv(osp.join(DATA, "datasets1", "labels.csv"))
print("training degradations  visible:", dict(Counter(lab.vis_label)), "\n                        infrared:",
      dict(Counter(lab.ir_label)))
