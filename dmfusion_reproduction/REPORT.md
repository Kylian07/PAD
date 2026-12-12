# DMFusion: reproduction methodology and findings

**Paper.** T. Chen, C. Wang, Y. Zhang, K. Xia, P. Qian, *DMFusion: Degradation-Customized Mixture-of-Experts With
Adaptive Discrimination for Multi-Modal Image Fusion*, IEEE TCSVT 36(6):8506–8521, 2026.
**Code.** github.com/CrisT777-JN/DMFusion, mirrored at Kylian07/DMFusion. The notebook embeds commit `edf257c`.
**Notebook.** `DMFusion_Kaggle_Reproduction.ipynb`, built by `tools/build_notebook.py`.

## 1. What the paper claims
* **Inputs and outputs.** Degraded infrared and visible images (or CT and MRI) go in. One fused image and two
  restored source images come out.
* **Discriminator.** A CLIP ViT-B/32 image encoder with LoRA (r = 4) and a 2-layer head is trained to recognise the
  degradation type. Its hidden 512-d feature is the degradation vector: D_vis, D_ir and D_F = D_vis ⊙ D_ir (Eq. 3).
* **DC-MoE.** The encoder and decoders are built from sparse mixtures of experts (top-2 of 16) with three expert
  types: Core, Detail (up-conv-down) and Context (down-conv-up). The router input is [GAP(F); D_F] (Eq. 12).
  The paper's losses are:
  * an entropy "KL-scatter" sparsity loss (Eq. 14);
  * SSIM and L1 against the clean sources (Eqs. 15–17).
* **FusionGate** decoder, trained in stage 2 with an "SSIM-only objective" (Eq. 18).
* **Training.** Adam; stage I 1,000 epochs at 2e-4; stage II 500 epochs at 1e-4; batch 1. About 45 h on one
  RTX 4090.
* **Data.** LLVIP, RoadScene and MSRS: 1,491 training and 389 test pairs. Harvard CT-MRI: 24 test pairs with
  synthetic degradations.
* **Results.** Table I (SD, AG, EN, SF, Nabf; direct fusion), Table III (Harvard PF/CF), Table VI (efficiency),
  Tables VII–IX (ablations), Table II (M3FD detection).

## 2. How the notebook reproduces it
| Part | Source | Status |
|---|---|---|
| Network (`models/`), training loader (`msrs_data1.py`), test loader (`msrs_data.py`) | official, verbatim | 2 small patches (device-agnostic Sobel; expert-count switch, default = released) |
| `import clip` | `clip.py` shim over open_clip (PyPI), OpenAI ViT-B/32 weights | same weights; the GitHub package is not installable under the "no GitHub code" rule |
| Degradation classifier training | **not in the repo** (README links a pickled `best_cls.pth`) | `train_cls.py`: official `LoraCLIP` class, CE on 7 degradation classes |
| Degraded/clean training pairs | **not in the repo** | `dmf_degrade.py`; medical recipe exactly as in Sec. IV-D |
| Stage 1 / stage 2 loops | `train_main0.py` / `train_main1.py` | reproduced line for line in `train_dmf.py`, plus DDP, resume, time limit, optional crops |
| Test | `test_all.py` | `test_dmf.py`: same procedure, plus padding to a multiple of 32 |
| Metrics | MATLAB toolbox in `Evaluation/` | `dmf_metrics.py`, a NumPy port, checked on closed-form cases |
| Authors' released weights (Google Drive, README) | `best_cls.pth` (pickled object), `F.pth` (state dict) | `dmf_authors.py`: downloaded with `gdown`; the pickled classifier is read with a restricted unpickler (unknown `clip.model` classes become empty stubs, nothing is executed) and only its trained head is kept; evaluated on the same test sets before training |
| Authors' "full datasets" (Google Drive, README) | folder linked in the README | listed and downloaded in full mode; every folder with `Vis/` + `Inf/` is evaluated as an extra test set with the authors' weights |

## 3. Data and the 1,491 / 389 split
The paper gives only the totals. The notebook uses the reconstruction below, which adds up exactly and is
consistent with every number the paper states.

| Dataset | Train | Test | Basis |
|---|---|---|---|
| MSRS | 1,083 | 188 | official train split (1,083) / seeded subset of the official test split (361) |
| RoadScene | 180 | 41 | seeded split of the 221 pairs |
| LLVIP | 228 | 160 | seeded subsets of LLVIP train/test (Hugging Face `McCheng/LLVIP` or an attached Kaggle copy); Table VI uses "LLVIP (160 pairs)" |
| **Total** | **1,491** | **389** | |
| Harvard CT-MRI | 160 | 24 | `MyDatasets/CT-MRI` split of the public mirror, whose test part has exactly 24 pairs |

**Degradations.** The paper says the IVIF benchmarks contain *real* degradations "rather than being synthetically
added". The released training loader, however, reads a degraded input *and* a clean target for every pair
(`Vis`/`Vis_gt`, `Inf`/`Inf_gt`), and real datasets have no clean targets. So the authors' training data must
include synthesised or enhanced pairs, and they did not release how these were made. The notebook synthesises them
(recipe in the notebook's data section). Test images in the "direct fusion" setting are the real, unmodified ones,
as in the paper.

## 4. Code-vs-paper findings (verified on the released code)
Each finding was checked by running the released modules. Every finding that changes behaviour has a switch in the
notebook; the defaults keep the released behaviour.

1. **8 experts, not 16.**
   * The paper's text and Table IX say 16 experts per DC-MoE (Sec. IV-E lists E0–E15).
   * `MoEBlock` in `vir_branch.py` builds **8**.
   * The released model has **18.475 M** parameters, which is exactly the "18.47 M trainable fusion parameters" of
     Sec. IV-F and Table VII. With 16 experts the model would have 25.86 M.
   * So the reported numbers come from the 8-expert model. Switch: `NUM_EXPERTS`.
2. **The LoRA in the discriminator is never used.**
   * `LoraCLIP` calls `setattr(clip.visual, "transformer.resblocks.0.mlp.c_fc", LoRALinear(...))` with dotted names.
     PyTorch registers these as new children literally named that way, and the modules in the forward path are
     untouched.
   * The released discriminator is therefore a **frozen CLIP + a trainable 2-layer head**: 0.266 M parameters are
     trained and used. Each orphan is a full, randomly initialised `nn.Linear` with LoRA factors, so even if the
     replacement had worked it would have discarded the pretrained weights.
   * The 36 orphan modules hold **64.465 M** parameters. This is exactly the "64.47 M parameters in the frozen
     CLIP-based degradation module" of Sec. IV-F, and 18.47 + 64.47 = 82.94 M is the total in Table VI. So the
     paper's parameter count includes these unused modules, not the CLIP encoder (87.8 M for the ViT-B/32 image
     tower).
   * With this code, the LoRA rank r cannot affect the output, which bears on the LoRA-rank rows of Table IX.
   * A side effect: a `state_dict` of the released classifier cannot be reloaded strictly. The orphan keys collide
     with the real module paths, which is probably why the authors pickle the whole object.
   * Switch: `CLS_LORA="fixed"` inserts working LoRA (pretrained weights kept, B = 0) into all 12 MLP blocks.
3. **The expert-routing loss is always zero.**
   * `MMoEFeedForward` computes a batch mutual-information term between task and expert.
   * Every forward call passes a single `task_id` for the whole batch, so P(E|T) = P(E) and the KL term is 0
     (measured: ~1e-7, from the ε in the logarithm).
   * The 0.01·L_mi / 0.001·L_mi terms therefore never act. The paper's Eq. 14 (an entropy over gate activations) is
     a different loss and is not implemented.
4. **The SSIM losses are almost constant.**
   * `pytorch_msssim.ssim` defaults to `data_range=255`, but the images are in [0, 1].
   * Measured on an MSRS image: an all-zero output still scores SSIM 0.998 against its target, and σ = 0.1 noise
     scores 0.9998.
   * So the "100 × SSIM" term of stage 1, and the SSIM term of the medical stage-2 loss, carry almost no signal;
     training is effectively L1 (and gradient L1 in stage 2).
   * Switch: `SSIM_RANGE=1.0`.
5. **The learning-rate decay compounds.**
   * `lr = lr * (E - epoch) / (E - E//2)` updates the running `lr`.
   * Stage 1 (E = 1,000): the rate is 39 % of base at epoch 530, 7 % at 550, 0.25 % at 575 and 2e-5 at 600.
   * Stage 2 (E = 500): 0.4 % at epoch 300.
   * About 40 % of the stated epochs therefore train at a learning rate of practically zero. Switch:
     `LR_SCHEDULE="linear"`.
6. **The stage-2 loss differs from the paper.**
   * The paper's Eq. 18 is SSIM-only.
   * The code uses 50·L1(∇F, max(∇VI, ∇IR)) + 20·L1(F, max(VI, IR)) with SSIM weight **0** for IVIF; for medical,
     the same plus 10·SSIM.
   * The notebook keeps the code's loss.
7. **Decoders always use the auxiliary router.** The `decode_*` blocks call `MoEBlock` without `task_id`, so all
   three decoders use `gate_task_aux`, and `gate_task_main` is used only by the visible branch of the encoder.
8. **Training time.**
   * 1,500 epochs × (2 × 1,491 + 160) samples ≈ 4.7 M iterations at batch 1.
   * Done in 45 h, that is ≈ 34 ms per full-resolution iteration, including two CLIP passes, on an RTX 4090.
   * This is hard to reconcile with the model's cost: about 0.6 s per 640×480 forward pass on a CPU, and 5 decoder
     and encoder passes per sample. It suggests the actual training used fewer samples, crops or fewer epochs.
9. **Testing and evaluation details.**
   * `test_all.py` has no padding: inputs whose sides are not multiples of 16 (most RoadScene images) fail inside a
     `try/except` and are silently skipped (the repo's `padding.py` instead resizes them).
   * In the MATLAB toolbox, `analysis_Reference.m` calls `analysis_nabf(ir, vi, fused)`, while the function is
     declared `analysis_nabf(fused, A, B)`. The notebook reports both versions:
     * `Nabf` uses the toolbox order, which is what a table made with this toolbox contains;
     * `Nabf_def` is the metric as defined, with the fused image first.
   * The CLIP inputs are not mean/std normalised; the notebook trains the classifier the same way, so it is
     consistent.
10. **Minor.**
    * The README says `runs/F_Base.pth`; the code writes `F_base.pth`.
    * The task-2 loader (clean → clean medical) is created but never used.

## 5. Kaggle protocol (default) vs paper protocol
| | Paper | `PROTOCOL="kaggle"` (default) | `PROTOCOL="paper"` |
|---|---|---|---|
| Stage 0 | not described | 10 epochs, Adam 5e-4, batch 64 | same |
| Stage 1 | 1,000 epochs, full images | epochs fitted to ≈ 62 % of the remaining time; 256×256 random crops | 1,000 epochs, full images |
| Stage 2 | 500 epochs | fitted to the rest of the session | 500 epochs |
| Hardware | 1× RTX 4090 | 2× T4, DDP, batch 1 per GPU (effective batch 2) | same |
| Sessions | – | 1 (≈ 11.6 h) | many; resumes automatically |

**Speed probe.** In the Kaggle protocol, each stage times its first 60 iterations and sets its epoch count to fill
its time share. The learning-rate rule is unchanged: constant for the first half of the fitted count, then decayed.

**What this means for comparability:**
* The model sees far fewer updates than the paper's schedule, so lower SD/AG/SF and a less complete restoration are
  expected.
* The split, the synthetic training degradations and the classifier are reconstructions.
* Table I numbers are comparable in kind (same metrics, same datasets, real test images), not as an exact
  replication.
* Use the switches in §4 for ablations, e.g. `SSIM_RANGE=1.0` + `LR_SCHEDULE="linear"` as the "intended" variant.

## 6. Outputs
`/kaggle/working/runs/` contains:

| File | Content |
|---|---|
| `config.json`, `splits.json` | run configuration; exact file lists |
| `cls_log.csv`, `cls_summary.json`, `best_cls_state.pth` | classifier log, accuracy and confusion matrix, weights |
| `stage1_log.csv`, `stage2_log.csv` | per-epoch losses, learning rate and time |
| `F_base.pth`, `F.pth`, `stage*_ckpt.pth` | weights and resume checkpoints |
| `metrics_per_image.csv`, `metrics_mean.csv`, `paper_comparison.csv` | DMFusion and avg/max baselines; Table I/III comparison |
| `restoration_per_image.csv` | PSNR/SSIM of restored vs degraded inputs, per degradation type |
| `test_stats.json` | latency and expert-usage counts (compare Fig. 7) |
| `training_curves.png`, `examples.png` | plots |

## 7. Verification done before release
* CPU end-to-end run in quick mode on the real MSRS, RoadScene and Harvard data, with a stand-in LLVIP: data
  synthesis → classifier → stage 1 → stage 2 → inference on all 8 test sets → metrics → comparison tables.
  Offline, CLIP was randomly initialised, so the quick-mode numbers are meaningless; on Kaggle the OpenAI weights
  are downloaded.
* 2-process DDP (gloo) for stage 1, covering:
  * the speed probe (1,000 epochs fitted down to the budget);
  * the clean stop before the deadline;
  * resume from the checkpoint with the running learning rate preserved.
* Metric port checked on closed-form inputs (AG, SF, SD of a ramp) and on identity cases (Nabf = 0 when the fused
  image equals a source).
* The authors'-weights path, with stand-in files: a pickled `LoraCLIP` whose CLIP comes from a fake `clip.model`
  package is converted, and its head is recovered bit-exactly; then inference and comparison tables run. The
  Hugging Face parquet → folder conversion was tested on a synthetic parquet. Google Drive and Hugging Face
  themselves are not reachable from the development container, so the real downloads are first exercised on
  Kaggle.
* Not yet verified: the GPU run itself (speed, memory at full resolution in the paper protocol). Results will be
  added here after the Kaggle run.
