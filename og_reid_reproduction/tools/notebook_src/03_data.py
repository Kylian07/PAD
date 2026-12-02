# %% [markdown]
# ## Data preparation
# Each attached Kaggle dataset is found automatically under `/kaggle/input` and turned (with symlinks, no copying)
# into the layout the **official loaders** read:
#
# | Name in the code | Official loader | Layout built here |
# |---|---|---|
# | `veri` | `VeRi` | `image_train/ image_query/ image_test/` (the Kaggle folder itself) |
# | `market1501` | `Market1501` | `bounding_box_train/ query/ bounding_box_test/` |
# | `tiger`, `panda` | `Animal` | `train/<pid>_c1_<file>.jpg`, `test/...` |
# | `leopard`, `elephant` | `Leopard`, `Animal` | `test/<pid>_c1_<file>.jpg` (test-only) |
# | `gzgc` | `GZGC` | `<species>/test/<identity>_c<k>.jpg` (identity = file name before `_c`) |
# | `university1652sd` | `University1652SD` | `University1652/test/query_satellite/<id>/`, `gallery_drone/<id>/` |
#
# Test-only datasets follow the official loaders: every image is both query and gallery, and a query is never matched
# with itself (each image gets its own camera id, and same-camera matches are removed by the evaluator).

# %%
PAPER_TABLE1 = {   # (#IDs, #images) from the paper's Table 1
    "panda": (35, 5209), "market1501": (751, 12936), "veri": (576, 37715), "tiger": (107, 1887),
    "vessel": (623, 14570), "msmt17": (3060, 93820), "uavveid": (2208, 19058), "leopard": (130, 2673),
    "elephant": (83, 591), "university1652sd": (701, 52056), "cute": (180, 18000), "gzgc": (529, 1409),
    "petface": (55686, 115708), "wildlife71": (1924, 108096),
}
QUICK_MODE = RUN_MODE != "full"


def _list_dirs(root, max_depth=7):
    out, stack = [], [(root, 0)]
    while stack:
        d, depth = stack.pop()
        out.append(d)
        if depth >= max_depth:
            continue
        try:
            with os.scandir(d) as it:
                for e in it:
                    if not e.name.startswith(".") and e.is_dir(follow_symlinks=True):
                        stack.append((e.path, depth + 1))
        except (PermissionError, FileNotFoundError, NotADirectoryError):
            pass
    return out


_t0 = time.time()
ALL_INPUT_DIRS = _list_dirs(INPUT_ROOT) if osp.isdir(INPUT_ROOT) else []
print(f"scanned {len(ALL_INPUT_DIRS)} directories under {INPUT_ROOT} in {time.time() - _t0:.0f}s")


def _find(pred, prefer=None):
    hits = [d for d in ALL_INPUT_DIRS if pred(d)]
    if prefer:
        hits.sort(key=lambda d: (prefer not in d.lower(), len(d)))
    else:
        hits.sort(key=len)
    return hits[0] if hits else None


def _has(d, *subs):
    return all(osp.exists(osp.join(d, s)) for s in subs)


def _fresh(path):
    if osp.islink(path) or osp.isfile(path):
        os.remove(path)
    elif osp.isdir(path):
        shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)
    return path


def _link(src, dst):
    if not osp.lexists(dst):
        os.symlink(src, dst)


def _pid_of(fname):
    m = re.search(r"([-\d]+)_c(\d+)", fname)
    return int(m.group(1)) if m else None


def _subset_market_style(src, dst, subdirs, n_ids, seed=0):
    """Quick mode: symlink the images of n_ids identities (same ids across the splits)."""
    _fresh(dst)
    first = sorted(f for f in os.listdir(osp.join(src, subdirs[0])) if f.endswith(".jpg"))
    pids = sorted({_pid_of(f) for f in first if _pid_of(f) is not None and _pid_of(f) >= 0})
    keep_train = set(random.Random(seed).sample(pids, min(n_ids, len(pids))))
    test_pids = None
    for i, sd in enumerate(subdirs):
        os.makedirs(osp.join(dst, sd), exist_ok=True)
        files = sorted(f for f in os.listdir(osp.join(src, sd)) if f.endswith(".jpg"))
        if i == 0:
            files = [f for f in files if _pid_of(f) in keep_train]
        else:   # query / gallery: the same few test identities
            if test_pids is None:
                test_pids = set(sorted({_pid_of(f) for f in files if _pid_of(f) is not None and _pid_of(f) > 0})[:n_ids])
            files = [f for f in files if _pid_of(f) in test_pids]
        for f in files:
            _link(osp.join(src, sd, f), osp.join(dst, sd, f))
    return dst


PREPARED, STATS = {}, {}


def prep_veri():
    src = DATA_OVERRIDES.get("veri") or _find(lambda d: _has(d, "image_train", "image_query", "image_test"), "veri")
    if not src:
        return None
    dst = osp.join(DATA_ROOT, "veri")
    if QUICK_MODE:
        return _subset_market_style(src, dst, ["image_train", "image_query", "image_test"], QUICK["train_ids"])
    if osp.lexists(dst):
        os.remove(dst) if osp.islink(dst) else shutil.rmtree(dst)
    os.symlink(src, dst)
    return dst


def prep_market():
    src = DATA_OVERRIDES.get("market1501") or _find(
        lambda d: _has(d, "bounding_box_train", "query", "bounding_box_test") and "duke" not in d.lower(), "market")
    if not src:
        return None
    dst = osp.join(DATA_ROOT, "market1501")
    if QUICK_MODE:
        return _subset_market_style(src, dst, ["bounding_box_train", "query", "bounding_box_test"], QUICK["train_ids"])
    if osp.lexists(dst):
        os.remove(dst) if osp.islink(dst) else shutil.rmtree(dst)
    os.symlink(src, dst)
    return dst


def _write_animal(name, rows_train, rows_test):
    """rows = [(identity_key, image_path)] -> DATA_ROOT/name/{train,test}/<pid>_c1_<n>.jpg (official Animal layout)."""
    root = osp.join(DATA_ROOT, name)
    for split, rows in (("train", rows_train), ("test", rows_test)):
        d = _fresh(osp.join(root, split))
        ids = {k: i for i, k in enumerate(sorted({k for k, _ in rows}))}
        for n, (k, p) in enumerate(rows):
            _link(p, osp.join(d, f"{ids[k]:05d}_c1_{n:06d}.jpg"))
    return root


def prep_tiger():
    csv_dir = DATA_OVERRIDES.get("tiger") or _find(lambda d: osp.isfile(osp.join(d, "reid_list_train.csv")), "tiger")
    if csv_dir:
        lst = pd.read_csv(osp.join(csv_dir, "reid_list_train.csv"), header=None, names=["identity", "file"])
        lst["file"] = lst["file"].astype(str).str.strip()
        probe = lst["file"].iloc[0]
        img_dir = _find(lambda d: osp.isfile(osp.join(d, probe)), "train")
        if img_dir:
            rows = [(str(i), osp.join(img_dir, f)) for i, f in zip(lst["identity"], lst["file"])
                    if osp.isfile(osp.join(img_dir, f))]
            if QUICK_MODE:
                keep = set(sorted({k for k, _ in rows})[:QUICK["train_ids"]])
                rows = [r for r in rows if r[0] in keep]
            print(f"   ATRW: official re-ID training list {csv_dir}/reid_list_train.csv, images in {img_dir}")
            return _write_animal("tiger", rows, [])
    wr = wr10k_rows("tiger", "train")          # fallback: ATRW rows of WildlifeReID-10k
    return _write_animal("tiger", wr, []) if wr else None


# ---- WildlifeReID-10k (one Kaggle dataset that bundles many wildlife ReID datasets) ----
_WR = {}


def _wr10k():
    if "df" in _WR:
        return _WR["df"]
    meta_dir = DATA_OVERRIDES.get("wildlifereid10k") or _find(
        lambda d: osp.isfile(osp.join(d, "metadata.csv")), "wildlife")
    _WR["df"] = None
    if not meta_dir:
        return None
    df = pd.read_csv(osp.join(meta_dir, "metadata.csv"), low_memory=False)
    cols = {c.lower(): c for c in df.columns}
    need = [c for c in ("identity", "path") if c not in cols]
    if need:
        print(f"   WildlifeReID-10k metadata at {meta_dir} lacks columns {need}; columns are {list(df.columns)}")
        return None
    dcol = next((cols[c] for c in ("dataset", "source", "dataset_name", "origin") if c in cols), None)
    scol = next((cols[c] for c in ("split", "original_split") if c in cols), None)
    spcol = cols.get("species")
    _WR.update(df=df, root=meta_dir, dcol=dcol, scol=scol, spcol=spcol, icol=cols["identity"], pcol=cols["path"])
    if dcol:
        names = sorted(df[dcol].astype(str).unique())
        print(f"   WildlifeReID-10k: {len(df):,} images from {len(names)} source datasets "
              f"(split column: {scol}, species column: {spcol})\n   sources: {', '.join(names)}")
    return df


WR_KEYS = {"panda": ["ipanda"], "leopard": ["leopardid", "leopard"], "elephant": ["elpephant"],
           "gzgc": ["giraffezebra", "gzgc", "greatzebra"], "tiger": ["atrw"]}


def wr10k_rows(name, split):
    df = _wr10k()
    if df is None or not _WR["dcol"]:
        return []
    norm = df[_WR["dcol"]].astype(str).str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
    sub = df[norm.apply(lambda s: any(k in s for k in WR_KEYS[name]))]
    if len(sub) == 0:
        return []
    if _WR["scol"] and (sub[_WR["scol"]].astype(str).str.lower() == split).any():
        sub = sub[sub[_WR["scol"]].astype(str).str.lower() == split]
        how = f"WildlifeReID-10k '{split}' split"
    elif split == "train":   # no split column: keep 70 % of the identities (seed 0) for training
        ids = sorted(sub[_WR["icol"]].astype(str).unique())
        keep = set(random.Random(0).sample(ids, int(round(0.7 * len(ids)))))
        sub = sub[sub[_WR["icol"]].astype(str).isin(keep)]
        how = "70 % of identities (seed 0; no split column)"
    else:
        how = "all images (no split column)"
    rows = []
    for _, r in sub.iterrows():
        p = osp.join(_WR["root"], str(r[_WR["pcol"]]))
        key = str(r[_WR["icol"]])
        if _WR["spcol"] is not None and name == "gzgc":
            key = f"{str(r[_WR['spcol']]).lower()}|{key}"
        rows.append((key, p))
    rows = [r for r in rows if osp.isfile(r[1])]
    if QUICK_MODE:
        keep = set(sorted({k for k, _ in rows})[:QUICK["test_ids"]])
        rows = [r for r in rows if r[0] in keep]
    print(f"   {name}: {len(rows):,} images from WildlifeReID-10k ({how})")
    return rows


def prep_wr_animal(name, as_test):
    rows = wr10k_rows(name, "test" if as_test else "train")
    if not rows:
        return None
    return _write_animal(name, [] if as_test else rows, rows if as_test else [])


def prep_gzgc():
    rows = wr10k_rows("gzgc", "test")
    if not rows:
        return None
    root = _fresh(osp.join(DATA_ROOT, "gzgc"))
    ids = {k: i for i, k in enumerate(sorted({k for k, _ in rows}))}
    count = defaultdict(int)
    for k, p in rows:
        species = re.sub(r"[^a-z]", "", k.split("|")[0]) if "|" in k else "all"
        d = osp.join(root, species or "all", "test")
        os.makedirs(d, exist_ok=True)
        count[k] += 1
        _link(p, osp.join(d, f"{ids[k]:05d}_c{count[k]}.jpg"))
    return root


def prep_university():
    src = DATA_OVERRIDES.get("university1652sd") or _find(
        lambda d: _has(d, "test/query_satellite", "test/gallery_drone"), "univers")
    if not src:
        return None
    root = _fresh(osp.join(DATA_ROOT, "university"))
    dst = osp.join(root, "University1652")
    if not QUICK_MODE:
        os.makedirs(dst); os.makedirs(osp.join(dst, "test"))
        for sd in ("query_satellite", "gallery_drone"):
            os.symlink(osp.join(src, "test", sd), osp.join(dst, "test", sd))
        return root
    q = sorted(os.listdir(osp.join(src, "test", "query_satellite")))[:QUICK["test_ids"]]
    for sd in ("query_satellite", "gallery_drone"):
        for b in q:
            if osp.isdir(osp.join(src, "test", sd, b)):
                os.makedirs(osp.join(dst, "test", sd), exist_ok=True)
                os.symlink(osp.join(src, "test", sd, b), osp.join(dst, "test", sd, b))
    return root


PREP = {"veri": prep_veri, "market1501": prep_market, "tiger": prep_tiger,
        "panda": lambda: prep_wr_animal("panda", as_test=False),
        "leopard": lambda: prep_wr_animal("leopard", as_test=True),
        "elephant": lambda: prep_wr_animal("elephant", as_test=True),
        "gzgc": prep_gzgc, "university1652sd": prep_university}

for name in TRAIN_DATASETS + TEST_DATASETS:
    try:
        root = PREP[name]()
    except Exception as e:   # noqa: BLE001
        print(f"!! {name}: preparation failed ({type(e).__name__}: {e})")
        root = None
    if root:
        PREPARED[name] = root
        print(f"[data] {name:18s} -> {root}")
    else:
        print(f"[data] {name:18s} -> not found (skipped)")

def _dataset_roots():
    """Top folder of every attached Kaggle input (/kaggle/input/<slug> or /kaggle/input/datasets/<user>/<slug>)."""
    roots = []
    for d in ALL_INPUT_DIRS:
        rel = osp.relpath(d, INPUT_ROOT).split(os.sep)
        if (rel[0] == "datasets" and len(rel) == 3) or (rel[0] not in ("datasets", ".") and len(rel) == 1):
            roots.append(d)
    return sorted(roots)


def _tree(d, depth=3, max_entries=8, indent="      "):
    try:
        entries = sorted(os.listdir(d))
    except OSError:
        return
    for e in entries[:max_entries]:
        p = osp.join(d, e)
        print(f"{indent}{e}{'/' if osp.isdir(p) else ''}")
        if osp.isdir(p) and depth > 1:
            _tree(p, depth - 1, max_entries, indent + "  ")
    if len(entries) > max_entries:
        print(f"{indent}... ({len(entries)} entries)")


def _sample_targets(root, n=3):
    """Real locations of a few files under a prepared root (they are symlinks into /kaggle/input)."""
    out = [osp.realpath(root)]
    for dp, dn, fn in os.walk(root, followlinks=False):
        for d in dn:
            if osp.islink(osp.join(dp, d)):
                out.append(osp.realpath(osp.join(dp, d)))
        out += [osp.realpath(osp.join(dp, f)) for f in fn[:n]]
        if len(out) > 3 * n:
            break
    return out


_used_roots = {osp.realpath(s) for s in list(DATA_OVERRIDES.values()) + [_WR.get("root")] if s}
for _r in PREPARED.values():
    _used_roots.update(_sample_targets(_r))
print("\nattached Kaggle inputs:")
for _r in _dataset_roots():
    _used = any(u == osp.realpath(_r) or u.startswith(osp.realpath(_r) + os.sep) for u in _used_roots)
    print(f"   {'used   ' if _used else 'NOT USED'}  {_r}")
    if not _used:
        print("      (layout not recognised; first levels shown below. Set DATA_OVERRIDES[...] to the right folder)")
        _tree(_r)

TRAIN_USED = [d for d in TRAIN_DATASETS if d in PREPARED]
TEST_USED = [d for d in TEST_DATASETS if d in PREPARED]
assert len(TRAIN_USED) >= 2, f"OG-ReID needs at least two training categories; found {TRAIN_USED}"
print(f"\ntraining categories: {TRAIN_USED}\nunseen test sets:    {TEST_USED}")
