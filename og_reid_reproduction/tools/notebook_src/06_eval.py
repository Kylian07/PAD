# %% [markdown]
# ## Evaluation on the unseen test sets (official evaluator)
# Port of `_evaluate_meta_model` in `processor/processor_meta.py`: fp32 features, L2-normalised, official
# `R1_mAP_eval` (mAP, mINP, CMC; same-identity same-camera gallery images are removed). Each test set is evaluated
# separately, with the same query/gallery lists the official `make_dataloader` builds.
#
# **Which feature is used at test time.** The paper says only the *global* token z^G is used at inference. The
# released code instead passes the *category-specific* token through the global BN (`z_g = self.bottleneck(spe_feat)`
# in eval mode). The official feature is reported as the result; the global-token feature is reported next to it as
# a diagnostic (same weights, same pass through the network).

# %%
PAPER_TABLE2 = {   # MGOR ("Ours") in the paper's Table 2: (mAP, mINP, Rank-1) in %
    "msmt17": (18.1, 1.1, 41.3), "uavveid": (38.6, 38.6, 32.0), "leopard": (24.7, 9.2, 61.9),
    "elephant": (14.0, 2.8, 38.6), "university1652sd": (19.5, 3.5, 38.7), "cute": (32.9, 1.3, 87.9),
    "gzgc": (14.2, 7.1, 25.2), "petface": (41.4, 39.7, 38.2), "wildlife71": (86.0, 54.5, 95.8),
}
SHORT = {"university1652sd": "University-1652", "leopard": "LeopardID2022", "elephant": "ELPephants", "gzgc": "GZGC"}
RESULTS = {}

if TRAINING_DONE and TEST_USED:
    import torchvision.transforms as T
    from torch.utils.data import DataLoader
    from config import cfg as _cfg
    from model import make_model
    from datasets.bases import ImageDataset
    from datasets.make_dataloader import val_collate_fn
    from utils.metrics import R1_mAP_eval

    ecfg = _cfg.clone(); ecfg.defrost(); ecfg.merge_from_file(RUN_CFG_PATH)
    ecfg.MODEL.DIST_TRAIN = False; ecfg.MODEL.PRETRAIN_CHOICE = "none"; ecfg.freeze()
    sd = torch.load(FINAL_WEIGHTS, map_location="cpu")
    sd = sd.get("model", sd) if isinstance(sd, dict) and "model" in sd else sd
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    spe_heads = sorted({int(k.split(".")[1]) for k in sd if k.startswith("species_classifier.")})
    model = make_model(ecfg, num_class=sd["classifier.weight"].shape[0], species_num=len(spe_heads),
                       sub_class={s: sd[f"species_classifier.{s}.weight"].shape[0] for s in spe_heads})
    model.load_state_dict(sd, strict=True)
    model = model.to(DEVICE).eval()
    print(f"[eval] loaded {FINAL_WEIGHTS}: {sd['classifier.weight'].shape[0]} identities, {len(spe_heads)} categories")

    val_tf = T.Compose([T.Resize(ecfg.INPUT.SIZE_TEST), T.ToTensor(),
                        T.Normalize(mean=ecfg.INPUT.PIXEL_MEAN, std=ecfg.INPUT.PIXEL_STD)])
    for name in TEST_USED:
        q = _test_ds.query_dict[name]
        g = _test_ds.gallery_dict.get(name, []) or q
        loader = DataLoader(ImageDataset(q + g, val_tf), batch_size=ecfg.TEST.IMS_PER_BATCH, shuffle=False,
                            num_workers=4, collate_fn=val_collate_fn)
        # The official evaluator breaks on galleries smaller than max_rank (quick-mode subsets only); the query's own
        # image is removed from its gallery, hence len(g) - 1. Full-size test sets are unaffected (max_rank stays 50).
        mr = max(1, min(50, len(g) - 1))
        ev_off, ev_glob = R1_mAP_eval(len(q), max_rank=mr, feat_norm=True), R1_mAP_eval(len(q), max_rank=mr, feat_norm=True)
        t0, checked = time.time(), False
        with torch.no_grad():
            for img, pid, camid, _, _, _ in loader:
                img = img.to(DEVICE, non_blocking=True)
                spe = torch.zeros(img.size(0), dtype=torch.long, device=DEVICE)
                feats = model.image_encoder(forward_type="main", x=img, domains=spe, dual_cls=model.dual_cls)
                f_official = model.bottleneck(feats[:, 1] if model.dual_cls else feats[:, 0])
                f_global = model.bottleneck(feats[:, 0])
                if not checked:   # identical to the official forward
                    ref = model(forward_type="species", x=img, spe_label=spe)[0]
                    assert torch.allclose(ref, f_official, atol=1e-4), "feature path differs from the official forward"
                    checked = True
                ev_off.update((f_official, pid, camid)); ev_glob.update((f_global, pid, camid))
        cmc, mAP, mINP, *_ = ev_off.compute()
        cmc_g, mAP_g, mINP_g, *_ = ev_glob.compute()
        RESULTS[name] = {"mAP": 100 * mAP, "mINP": 100 * mINP, "R1": 100 * cmc[0], "R5": 100 * cmc[min(4, len(cmc) - 1)],
                         "R10": 100 * cmc[min(9, len(cmc) - 1)],
                         "global_token": {"mAP": 100 * mAP_g, "mINP": 100 * mINP_g, "R1": 100 * cmc_g[0]},
                         "num_query": len(q), "num_gallery": len(g), "ids": STATS.get(name, (None,))[0]}
        print(f"[eval] {name:18s} mAP {100 * mAP:5.1f}  mINP {100 * mINP:5.1f}  R1 {100 * cmc[0]:5.1f}  "
              f"| global token: mAP {100 * mAP_g:5.1f} R1 {100 * cmc_g[0]:5.1f}  ({time.time() - t0:.0f}s)")
        del ev_off, ev_glob
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    json.dump({"run_mode": RUN_MODE, "epochs": _ep, "train": TRAIN_USED, "test": TEST_USED, "stats": STATS,
               "ims_per_batch": IMS_PER_BATCH, "gpus": NUM_GPUS, "pair_align_grad": PAIR_ALIGN_WITH_GRAD,
               "results": RESULTS}, open(osp.join(OUT_DIR, "results.json"), "w"), indent=1)
else:
    print("[eval] skipped: training not finished yet" if not TRAINING_DONE else "[eval] skipped (no test set)")

# %% [markdown]
# ## Results vs the paper (Table 2, MGOR "Ours")

# %%
if RESULTS:
    print(f"{'test set':18s} {'mAP':>6s} {'mINP':>6s} {'R1':>6s} | {'paper mAP':>9s} {'mINP':>6s} {'R1':>6s} | "
          f"{'global-token mAP':>16s} {'R1':>6s}")
    for name, r in RESULTS.items():
        p = PAPER_TABLE2.get(name)
        ps = f"{p[0]:9.1f} {p[1]:6.1f} {p[2]:6.1f}" if p else f"{'-':>9s} {'-':>6s} {'-':>6s}"
        print(f"{SHORT.get(name, name):18s} {r['mAP']:6.1f} {r['mINP']:6.1f} {r['R1']:6.1f} | {ps} | "
              f"{r['global_token']['mAP']:16.1f} {r['global_token']['R1']:6.1f}")
    print(f"\ntrained on {TRAIN_USED} ({len(TRAIN_USED)} of the paper's 5 training categories), {_ep} epochs, "
          f"IMS_PER_BATCH={IMS_PER_BATCH}, {NUM_GPUS} GPU(s), pairwise-alignment gradient: {PAIR_ALIGN_WITH_GRAD}")
    print("Differences from the paper's setup: VesselReID (and iPanda-50 if not found) missing from training; test "
          "splits of the wildlife sets come from WildlifeReID-10k and may differ from the authors' (see sizes above).")
    if RUN_MODE != "full":
        print("\n(quick mode: tiny subsets and a few steps, so these numbers are NOT results)")

# %% [markdown]
# ## Outputs (`/kaggle/working/OGReID_outputs/`)
# * `train/transformer_meta_<epochs>.pth`: trained weights; `train/train_log.txt`: official training log.
# * `train/ckpt_<epoch>.pth`: only while training is unfinished (needed to resume).
# * `run_config.yml`, `torchrun_stdout.txt`, `results.json`.
