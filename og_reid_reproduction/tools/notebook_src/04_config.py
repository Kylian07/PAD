# %% [markdown]
# ## ImageNet ViT-B/16 weights
# The official config leaves `MODEL.PRETRAIN_PATH` empty and loads it with TransReID's loader, which expects the
# standard `jx_vit_base_p16_224-80ecf9dd.pth` (ViT-B/16, ImageNet-21k pre-trained and ImageNet-1k fine-tuned; the
# TransReID / CLIP-ReID convention). Sources tried in order: an attached copy, the timm GitHub release (a weights
# file, not code), then the same weights on the Hugging Face hub.

# %%
VIT_NAME = "jx_vit_base_p16_224-80ecf9dd.pth"


def get_vit_weights():
    cached = osp.join(CACHE_DIR, VIT_NAME)
    for p in [cached] + [osp.join(d, VIT_NAME) for d in ALL_INPUT_DIRS]:
        if osp.isfile(p):
            return p
    try:
        url = f"https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/{VIT_NAME}"
        print("   downloading", url)
        urllib.request.urlretrieve(url, cached + ".part"); os.replace(cached + ".part", cached)
        return cached
    except Exception as e:   # noqa: BLE001
        print(f"   failed ({type(e).__name__}: {e}); trying the Hugging Face hub copy")
    m = timm.create_model("vit_base_patch16_224.orig_in21k_ft_in1k", pretrained=True)
    torch.save(m.state_dict(), cached)
    return cached


VIT_PATH = get_vit_weights()
print("[pretrain]", VIT_PATH)

# %% [markdown]
# ## Run config
# The official `configs/object/meta_learning_sampler_batch.yml`, with only these changes: dataset names and paths,
# ImageNet weights path, `MODEL.DIST_TRAIN=True` (the authors' `dist_train_meta.sh`), epochs (60, see above), data-loader
# workers, output folder, and `SOLVER.EVAL_PERIOD=0` (evaluation runs in the next section instead, with the same official
# evaluator).

# %%
import yaml

with open(osp.join(SRC_DIR, "configs", "object", "meta_learning_sampler_batch.yml")) as fh:
    RUN_CFG = yaml.safe_load(fh)
_ep = EPOCHS if RUN_MODE == "full" else QUICK["epochs"]
RUN_CFG["MODEL"].update({"PRETRAIN_PATH": VIT_PATH, "DIST_TRAIN": True})
RUN_CFG["DATASETS"].update({"TRAIN_COMBINE_NAMES": TRAIN_USED, "TRAIN_ROOTS": [PREPARED[d] for d in TRAIN_USED],
                            "TEST_COMBINE_NAMES": [], "TEST_ROOTS": []})
RUN_CFG["DATALOADER"].update({"NUM_WORKERS": NUM_WORKERS, "NUM_INSTANCE": NUM_INSTANCE})
RUN_CFG["SOLVER"].update({"MAX_EPOCHS": _ep, "CHECKPOINT_PERIOD": _ep, "EVAL_PERIOD": 0, "SEED": SEED,
                          "IMS_PER_BATCH": IMS_PER_BATCH, "LOG_PERIOD": 50 if RUN_MODE == "full" else 2})
RUN_CFG["CHANGE"]["METHODS"]["META_LEARNING_MAX_EPOCHS"] = _ep
RUN_CFG["OUTPUT_DIR"] = TRAIN_OUT
if os.environ.get("OG_TEST_SIZE"):   # local CPU tests only: tiny inputs
    RUN_CFG["INPUT"]["SIZE_TRAIN"] = RUN_CFG["INPUT"]["SIZE_TEST"] = [int(os.environ["OG_TEST_SIZE"])] * 2
RUN_CFG["TEST"]["WEIGHT"] = osp.join(TRAIN_OUT, f"transformer_meta_{_ep}.pth")
RUN_CFG_PATH = osp.join(OUT_DIR, "run_config.yml")
with open(RUN_CFG_PATH, "w") as fh:
    yaml.safe_dump(RUN_CFG, fh, sort_keys=False)
print(open(RUN_CFG_PATH).read())

# %% [markdown]
# ## Dataset statistics, read with the official loaders
# Built exactly as training and evaluation will see them, and compared with the paper's Table 1.

# %%
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
_cwd = os.getcwd(); os.chdir(SRC_DIR)          # the VeRi loader reads datasets/keypoint_*.txt relative to the cwd
try:
    import logging as _logging
    _logging.getLogger("datasets").setLevel(_logging.WARNING)
    from datasets.combine import CombineDataset
    _train_ds = CombineDataset(names=TRAIN_USED, roots=[PREPARED[d] for d in TRAIN_USED], combine_pid=True)
    _test_ds = CombineDataset(names=TEST_USED, roots=[PREPARED[d] for d in TEST_USED], combine_pid=True)
finally:
    os.chdir(_cwd)


def _ids_imgs(data):
    return len({int(x[1]) for x in data}), len(data)


print(f"{'split':6s} {'dataset':18s} {'#IDs':>7s} {'#images':>9s} | {'paper #IDs':>10s} {'#images':>9s}")
for name in TRAIN_USED:
    i, n = _ids_imgs(_train_ds.train_dict[name]); p = PAPER_TABLE1.get(name, ("-", "-"))
    STATS[name] = (i, n); print(f"{'train':6s} {name:18s} {i:7d} {n:9d} | {p[0]:>10} {p[1]:>9}")
for name in TEST_USED:
    q, g = _test_ds.query_dict[name], _test_ds.gallery_dict[name]
    allimgs = {x[0] for x in q} | {x[0] for x in g}
    i = len({int(x[1]) for x in q}); p = PAPER_TABLE1.get(name, ("-", "-"))
    STATS[name] = (i, len(allimgs)); print(f"{'test':6s} {name:18s} {i:7d} {len(allimgs):9d} | {p[0]:>10} {p[1]:>9}")
print(f"\ntraining: {len({int(x[1]) for x in _train_ds.train}):,} identities, {len(_train_ds.train):,} images, "
      f"{_train_ds.species_num} categories")
_pids = defaultdict(set)
for x in _train_ds.train:
    _pids[int(x[1])].add(x[5])
_mixed = sum(1 for s in _pids.values() if len(s) > 1)
print(f"identity labels shared by two categories: {_mixed}" + ("" if _mixed == 0 else "  <-- label collision!"))

# %% [markdown]
# ## GPU memory check
# Each training step runs the meta-train half and the meta-test half through ViT-B/16 at 256×256 on every GPU
# (32 + 32 images with two GPUs). A T4 has 15 GB. This runs one such step with the official model in a separate process
# and reports the peak memory. If it does not fit, the batch is halved (the log says so; report it as a deviation).

# %%
PROBE = r'''
import os, sys, torch, json
sys.path.insert(0, sys.argv[1]); os.chdir(sys.argv[1])
from config import cfg
cfg.merge_from_file(sys.argv[2]); cfg.MODEL.DIST_TRAIN = False; cfg.MODEL.PRETRAIN_CHOICE = "none"; cfg.freeze()
from model import make_model
from torch.nn.utils.stateless import functional_call
per_half = int(sys.argv[3]); S = cfg.INPUT.SIZE_TRAIN
m = make_model(cfg, num_class=1500, species_num=4, sub_class={0: 576, 1: 751, 2: 107, 3: 35}).cuda().train()
opt = torch.optim.SGD(m.parameters(), lr=1e-3, momentum=0.9)
scaler = torch.cuda.amp.GradScaler()
torch.cuda.reset_peak_memory_stats()
try:
    x = torch.randn(per_half, 3, S[0], S[1], device="cuda"); y = torch.arange(per_half, device="cuda") // 4
    s = (torch.arange(per_half, device="cuda") // 8) % 4
    with torch.autocast("cuda", dtype=torch.float16):
        out = m(forward_type="species", x=x, label=y, spe_label=s, enable_species=True)
        loss = torch.nn.functional.cross_entropy(out[0], y) + out[2].float().pow(2).mean()
        out2 = functional_call(m, {**dict(m.named_parameters()), **dict(m.named_buffers())}, args=(),
                               kwargs=dict(forward_type="species", x=x, label=y, spe_label=s, enable_species=False))
        loss = loss + torch.nn.functional.cross_entropy(out2[0], y)
    scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    print(json.dumps({"ok": True, "peak_gb": torch.cuda.max_memory_allocated() / 2**30,
                      "total_gb": torch.cuda.get_device_properties(0).total_memory / 2**30}))
except torch.cuda.OutOfMemoryError:
    print(json.dumps({"ok": False}))
'''


def probe_memory(ims_per_batch):
    per_half = ims_per_batch // max(1, NUM_GPUS)
    path = osp.join(CACHE_DIR, "probe.py"); open(path, "w").write(PROBE)
    p = subprocess.run([sys.executable, path, SRC_DIR, RUN_CFG_PATH, str(per_half)], capture_output=True, text=True)
    line = [l for l in p.stdout.splitlines() if l.startswith("{")]
    return json.loads(line[-1]) if line else {"ok": False, "error": (p.stderr or p.stdout)[-1500:]}


if DEVICE == "cuda":
    r = probe_memory(IMS_PER_BATCH)
    if r.get("ok"):
        print(f"[memory] batch {IMS_PER_BATCH} ({IMS_PER_BATCH // NUM_GPUS} + {IMS_PER_BATCH // NUM_GPUS} images per GPU): "
              f"peak {r['peak_gb']:.1f} GiB of {r['total_gb']:.1f} GiB -> OK")
    else:
        print("[memory] does not fit:", r.get("error", "out of memory"))
        IMS_PER_BATCH //= 2
        RUN_CFG["SOLVER"]["IMS_PER_BATCH"] = IMS_PER_BATCH
        with open(RUN_CFG_PATH, "w") as fh:
            yaml.safe_dump(RUN_CFG, fh, sort_keys=False)
        print(f"!! IMS_PER_BATCH reduced to {IMS_PER_BATCH} (DEVIATION from the paper's protocol; report it)")
else:
    print("[memory] no GPU: skipped")
