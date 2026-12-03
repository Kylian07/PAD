# OG-ReID (CVPR 2026): method summary, Kaggle protocol and code observations

> **Paper:** Shuoyi Chen, Yurui Wu, Mang Ye. *Object-Generalized Re-Identification: A Step Towards Universal Instance
> Perception.* CVPR 2026. Official code: github.com/whucsy/OG-ReID (mirrored at Kylian07/OG-ReID).
>
> **Notebook:** [`OG-ReID_Kaggle_Reproduction.ipynb`](OG-ReID_Kaggle_Reproduction.ipynb) runs the official code on Kaggle
> (2× T4), with Kaggle datasets only.

## 1. The setting in one paragraph
Standard ReID trains and tests on one object category (people *or* vehicles). **OG-ReID trains one model on a mix
of categories at the same time and tests it, without any fine-tuning, on datasets it has never seen**, including new
categories. It is neither lifelong learning (no sequence of domains) nor single-dataset ReID. The paper trains on 5
categories (iPanda-50, Market-1501, VeRi-776, ATRW, VesselReID: 2,092 IDs, 72,317 images) and tests on 9 unseen sets
(MSMT17, UAV-VeID, LeopardID2022, ELPephants, University-1652, CUTE, GZGC, PetFace, Wildlife71).

## 2. The method (MGOR)
| Part | What it does | Where in the code |
|---|---|---|
| **EDPS**: Episodic Distribution Perturbation Sampling | Each batch pairs two identities per category (K = 4 images each) and splits the batch into a meta-train half and a meta-test half. With probability 0.5 the halves get different categories. | `datasets/sampler_ddp.py::RandomIdentitySamplerMetaBatch_DDP` |
| **MOIL**: Meta-Object Invariance Learning | The same weights must classify identities on both halves: ID + triplet (+ category ID) loss on meta-train, ID loss on meta-test (second forward with `functional_call`, no inner update), plus a pairwise-alignment term between the halves' distance distributions (1-D sliced Wasserstein, weight 0.6). | `processor/processor_meta.py::do_train_meta`, `_pairwise_geom_swd` |
| **HSE**: Hierarchical Semantic Equilibrium | ViT-B/16 with two class tokens: a global token for the global ID classifier, and a category token with per-category LayerNorm and a classifier per category. | `model/make_model_species_meta.py`, `model/vit/vit_pytorch.py` |

Training: ViT-B/16 (ImageNet), 256×256, flip 0.5, padding 10, no random erasing, SGD lr 1e-3 (bias ×2), weight decay
1e-4, cosine schedule with 5 warm-up epochs, AMP, 60 epochs, 2 GPUs, 32 + 32 images per GPU per step.

## 3. Datasets in the notebook (Kaggle-first)
| Role | Dataset | Kaggle | Matches the paper's Table 1? |
|---|---|---|---|
| train | VeRi-776 | `abhyudaya12/veri-vehicle-re-identification-dataset` | yes: the official loader drops images without a view label → 576 IDs, 37,715 images |
| train | Market-1501 | `pengcw1/market-1501` | yes (751 / 12,936) |
| train | ATRW | `ashfaqsyed/amur-tiger-reidentification` | yes: official re-ID training list (107 / 1,887) |
| train | iPanda-50 | `wildlifedatasets/wildlifereid-10k` (if included) | split may differ (paper: 35 IDs / 5,209 images) |
| test | University-1652 | `hanahariri/university-1652` | yes: satellite → drone gives exactly 701 query IDs and 52,056 images |
| test | LeopardID2022, ELPephants, GZGC | `wildlifedatasets/wildlifereid-10k` (if included) | WildlifeReID-10k test split; sizes may differ from the authors' unreleased split |
| — | VesselReID (train), MSMT17, UAV-VeID, CUTE, PetFace, Wildlife71 (test) | not on Kaggle | not used |

So the Kaggle run trains on **3–4 of the 5** training categories and tests on **up to 4 of the 9** unseen sets. Compare
per test set with the paper's Table 2, and state the missing training category (ships) when reporting.

## 4. Observations from reading and running the code
These were checked by running the official code (CPU harness with synthetic data; see §5).

1. **The pairwise-alignment loss (paper Eq. 8) trains nothing.** `_pairwise_geom_swd` computes all distances inside
   `torch.no_grad()`, so the loss has `requires_grad=False` (verified: gradient 0). The notebook keeps the official
   behaviour, with a switch (`PAIR_ALIGN_WITH_GRAD = True`) for the gradient-carrying version as an ablation
   (verified: gradient 12.9 on a test batch).
2. **The VeRi loader ignores the identity offset.** Every loader adds `pid_begin` to its labels except `VeRi`. In the
   config's order (panda, market1501, veri, …), VeRi's 576 vehicle IDs reuse label numbers already given to pandas and
   people. That merges a vehicle and a person/panda into one class of the global classifier and one "identity" in the
   EDPS sampler (verified: with Market before VeRi, all VeRi IDs collide; with VeRi first, none). **The notebook puts
   VeRi first**, which makes its offset 0 and avoids the collision without changing the code.
3. **Inference does not use the global token.** The paper says only z^G is used at test time. The released eval path
   returns `self.bottleneck(spe_feat)`: the *category* token passed through the *global* BN. The notebook reports the
   official feature as the result and the global-token feature as a diagnostic.
4. **Epoch count.** The config sets `META_LEARNING_MAX_EPOCHS = 100` (the loop length) but `SOLVER.MAX_EPOCHS = 60`
   (the cosine schedule length), so epochs 61–100 would run at the floor learning rate. The paper says 60; the notebook
   uses 60 for both.
5. **Resume was broken.** It reads `optimizer_train` / `scheduler_train` keys that are never saved (KeyError), and
   PyTorch ≥ 2.6 refuses to load the stored yacs config. Both are patched; resume verified.
6. **`optimizer_train` is created and scheduled but never used** for a step (only `optimizer` steps).
7. **University-1652 direction.** The repo has drone→satellite and satellite→drone loaders, and the config does not
   list either. Table 1's numbers (701 IDs, 52,056 images) match satellite→drone exactly, so the notebook uses that.
8. **The official evaluator breaks on galleries smaller than 50 images** (array-shape error). Real test sets are much
   larger; the notebook lowers `max_rank` only when needed (quick-mode subsets).
9. **Hard-coded server paths** (`/data0/ReIDData/...`) in the VeRi and UAV-VeID loaders, and an empty
   `PRETRAIN_PATH` in the config. VeRi is patched; UAV-VeID is not used.

## 5. What was verified before release (CPU, synthetic Kaggle-style data)
* All repository files embedded verbatim; the 8 patches each apply exactly once.
* Data preparation finds all six Kaggle sources and builds every layout; the official loaders read them (dataset table
  printed), with 0 identity labels shared across categories.
* The official training loop (a throwaway copy with the device set to CPU and NCCL → gloo) runs EDPS + MOIL + HSE for
  2 epochs; the deadline stop keeps `ckpt_1.pth`; resume continues at epoch 2 and writes the final weights.
* The notebook's evaluation reproduces the official forward exactly (asserted) and produces the results table.
* **Not verified here:** a GPU run (memory, speed, NCCL), and the exact folder layouts of the Kaggle uploads (the
  notebook searches for them and prints what it found; `DATA_OVERRIDES` fixes a wrong pick).

## 6. Expected cost on Kaggle (estimate)
About 55–58k training images per epoch; every image goes through ViT-B/16 at 256×256 with a backward pass. Rough
estimate on 2× T4: 10–20 min per epoch, so 60 epochs need **about 1–2 Kaggle sessions**. The notebook prints a measured
estimate after the first epoch and resumes automatically from the per-epoch checkpoint.

## 7. Results of the first full Kaggle run (2× T4, 60 epochs, official settings)
Training: VeRi-776 + Market-1501 + ATRW + iPanda-50 (from WildlifeReID-10k), **1,482 identities, 58,037 images,
4 categories**, 0 shared identity labels. Batch 64 (32 + 32 per GPU) fits: peak 9.3 GiB of 14.6 GiB. 436 steps per
epoch, about 7.5 min per epoch (13.8 min for the first, while the data cache warms up). **Total 7 h 36 min**, one
session. Loss fell from 23.4 (epoch 1) to 1.1 (epoch 60); meta-test identity accuracy reached 98.6 %.

Training data compared with the paper's Table 1: VeRi 576 / 37,715, Market 751 / 12,936 and ATRW 107 / 1,887 match
**exactly**. iPanda-50 from WildlifeReID-10k: 48 IDs / 5,499 images (paper 35 / 5,209). VesselReID: missing.

| Unseen test set | Our test split (IDs / images) | Paper split | Ours mAP / mINP / R1 | Paper mAP / mINP / R1 | Global token (diagnostic) mAP / R1 |
|---|---|---|---|---|---|
| LeopardID2022 | 383 / 1,464 | 130 / 2,673 | **20.4 / 7.0 / 60.2** | 24.7 / 9.2 / 61.9 | 20.4 / 60.1 |
| GZGC | 448 / 1,608 | 529 / 1,409 | **35.8 / 16.7 / 60.3** | 14.2 / 7.1 / 25.2 | 37.4 / 61.7 |

Reading the numbers:
* **LeopardID2022: close to the paper.** R1 is within 1.7 points; mAP is 4.3 lower. Our split has about 3× more
  identities with fewer images each, a different (and, for retrieval, harder) gallery.
* **GZGC: much higher than the paper (+21.6 mAP, +35.1 R1).** This is almost certainly the test data, not the model.
  WildlifeReID-10k's GZGC images are tightly cropped to the animal and its split differs from the authors', while
  the original GZGC images are full field photos with background. So this number cannot be compared with Table 2.
* **The global token is slightly better on GZGC** (+1.6 mAP) and equal on leopards. This is mild support for the
  paper's statement that z^G should be used at inference rather than the category token the released code uses.
* **University-1652 could not be used.** The Kaggle upload `hanahariri/university-1652` contains only the authors'
  GitHub code (README, scripts), no images. The images are distributed by request to the University-1652 authors.
* **ELPephants is not in WildlifeReID-10k**, so it was skipped.
