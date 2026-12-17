# PAD: Prompt-Anchored Vision–Text Distillation for Lifelong Person Re-ID
### A plain-language methodology report and reproduction guide

> **Paper:** Wen Wen, Hao Chen, Shiliang Zhang. *Prompt-Anchored Vision–Text Distillation for Lifelong Person
> Re-identification.* CVPR 2026, pp. 18503–18512. arXiv: [2605.05027](https://arxiv.org/abs/2605.05027).
> Code: [github.com/zu-zi/PAD](https://github.com/zu-zi/PAD) (this fork is identical to upstream commit `ca2b557`).
>
> **Companion notebook:** [`PAD_Kaggle_Reproduction.ipynb`](PAD_Kaggle_Reproduction.ipynb) is a single,
> self-contained Kaggle notebook that re-implements the official code and runs the full experiment.
>
> **How this report was made:** from a line-by-line reading of the official code, plus the paper's abstract and
> numbers as quoted in public search-engine extracts. The PDF itself could not be opened from the environment
> used to prepare this report. Where the report states *what the code does*, it has been checked against the code.
> Where it quotes *paper numbers*, check them against Table 1 of the PDF.

---

## 1. The problem in one paragraph

**Person re-identification (ReID)** means finding the same pedestrian across different, non-overlapping cameras:
given a *query* image, rank a *gallery* so that images of the same identity come first. **Lifelong ReID (LReID)**
asks a model to learn from datasets ("domains") that arrive **one after another**, e.g. Market-1501, then
CUHK-SYSU, then DukeMTMC, then MSMT17, then CUHK03, and to stay good on **all** of them. The difficulty is
**catastrophic forgetting**: fine-tuning on a new domain overwrites what was learned on old ones. PAD studies the
**exemplar-free** setting, where *no images from old domains may be stored* (privacy and storage constraints).
Only the model is carried forward.

## 2. The key idea

PAD is built on **CLIP** (an image encoder and a text encoder pretrained to agree on image–text pairs). The
authors observe an *asymmetry*:

* The **text encoder** can stay **frozen** forever. Text like *"A photo of a … person."* lives in a fixed semantic
  space that does not drift when new camera domains arrive, so it can act as a **stable anchor** across domains.
* The **image encoder** must adapt to each new domain (lighting, resolution, viewpoints), but it should adapt in
  a controlled way.

PAD therefore:
1. learns **text-side prompts (TA-Prompt)** that describe each identity through the frozen text encoder, and
   regularises them with **fixed textual distillation (TEXKD)**;
2. adapts the visual side through a growing **pool of visual prompts (VA-Prompt)**, where new slots are opened
   per domain and old slots are frozen, together with a few unfrozen top layers;
3. limits visual drift with **EMA-teacher visual distillation (VISKD)** at the feature and logit level.

```mermaid
flowchart LR
  subgraph Text side (frozen encoder)
    L[identity label y] --> TA["TA-Prompt<br/>'A photo of a [X1][X2][X3][X4] person.'<br/>(4 learnable tokens per identity)"]
    TA --> TE[CLIP text encoder ❄]
    TE --> T[text feature t_y]
  end
  subgraph Visual side (adapts)
    I[image] --> VE["CLIP ViT-B/16<br/>+ VA-Prompt pool at every layer<br/>(last 4 blocks trainable)"]
    VE --> V[image feature v]
  end
  T -- "SupCon (Stage 1)" --- V
  T -- "image→text logits = v·tᵀ (Stage 2 CE)" --- V
  FT["frozen copy: Fixed-T"] -. TEXKD .-> TA
  EMA["EMA teacher (from previous domain)"] -. VISKD .-> VE
```

## 3. Building block: the CLIP-ReID two-stage recipe

PAD's training loop comes from **CLIP-ReID** (Li et al., AAAI 2023). There are no text captions in ReID datasets,
only identity labels, so CLIP-ReID **learns a text description per identity** first and then uses those
descriptions to supervise the image encoder:

| | Stage 1: learn text prompts | Stage 2: learn the image encoder |
|---|---|---|
| Trainable | only the per-identity prompt tokens | image side (backbone or prompts, BN, classifiers) |
| Frozen | image encoder + text encoder | text encoder, TA-Prompt |
| Loss | image↔text contrastive (SupCon) | ID + triplet + image→text cross-entropy |

PAD repeats both stages **for every new domain** and adds the lifelong components (VA-Prompt pool, TEXKD, VISKD).

## 4. Components, with equations and code pointers

Notation: $B$ = batch size, $v_i$ = 512-d projected image feature (CLS token after `ln_post @ proj`), $t_y$ = text
feature of identity $y$, $\mathcal{P}(i)$ = the batch items with the same identity as $i$.

### 4.1 TA-Prompt (Text-Anchored prompt), paper §3.3 · `pad/model.py: TAPromptLearner`
For identity $y$, the text input is the token sequence

$$\texttt{[SOS] a photo of a } [X]^y_1 [X]^y_2 [X]^y_3 [X]^y_4 \texttt{ person . [EOS]}$$

The four $[X]^y_j \in \mathbb{R}^{512}$ are **learnable word embeddings, unique to each identity** (initialised
$\mathcal{N}(0, 0.02^2)$). The rest are fixed CLIP token embeddings. The frozen text encoder maps this to $t_y$.

**Stage-1 loss: symmetric supervised contrastive (SupCon)** · `losses.py: SupConLoss`, `engine.py: do_train_stage1`

$$\mathcal{L}_{i2t} = -\frac{1}{B}\sum_i \frac{1}{|\mathcal{P}(i)|}\sum_{p\in\mathcal{P}(i)} \log\frac{\exp(v_i^\top t_p)}{\sum_{j}\exp(v_i^\top t_j)},\qquad \mathcal{L}_{supcon}=\mathcal{L}_{i2t}+\mathcal{L}_{t2i}$$

Note that the code uses temperature 1 and **unnormalised** features, as in CLIP-ReID. The image encoder is frozen in
this stage, so image features are computed **once** and cached, which makes Stage 1 cheap.

### 4.2 TEXKD (fixed textual distillation), paper §3.3.2 · `engine.py: do_train_stage1` (`textkd_on` branch)
From the 2nd domain on, a frozen copy of the model provides **anchor text features** $T^e$ (Fixed-T in the
figure). For each batch, the classes present plus **256 random negative classes** are taken, both the student's
and the anchor's text features are L2-normalised, and image→text similarity distributions are compared:

$$\mathcal{L}_{TEXKD}= \lambda_{t}\,\tau^2\,\mathrm{KL}\!\left(\mathrm{softmax}\!\left(\tfrac{s\,\hat v\,\hat T^{e\top}}{\tau}\right)\Big\|\ \mathrm{softmax}\!\left(\tfrac{s\,\hat v\,\hat T^{s\top}}{\tau}\right)\right),\quad s=7,\ \tau=0.07,\ \lambda_t=0.5$$

(implemented as `F.kl_div(log_softmax(student/τ), softmax(teacher/τ))·τ²`). **Intuition:** the new identity prompts
may move only in ways that keep the image–text similarity *structure* close to the fixed anchor, so the text space
stays a consistent reference across domains.

### 4.3 VA-Prompt (Visual Adaptive prompt pool), paper §3.4.2 · `model.py: VAPromptPool`, `clip/model.py: VisionTransformer.forward`
At **each of the 12 ViT layers** $\ell$:
* one **G-Prompt** $g^\ell \in \mathbb{R}^{6\times768}$ (general, shared by all domains);
* a pool of **36 E-Prompt slots** $e^\ell_k \in\mathbb{R}^{6\times768}$ (expert), each with a key $k^\ell_k\in\mathbb{R}^{768}$.

Layer forward:
1. Query $q^\ell = \mathrm{L2}(\text{mean of the layer's input tokens})$.
2. Choose the **top-4** active slots by cosine similarity $q^{\ell\top}\hat k^\ell_k$.
3. Insert $[g^\ell;\ e^\ell_{k_1};\dots;e^\ell_{k_4}]$ (30 tokens) **right after [CLS]**, run the block, then
   **remove** those 30 tokens again. The prompts influence CLS and patches through attention, but the patch
   layout and positional embeddings are untouched, and every layer gets fresh prompts ("deep" prompting).

**Lifelong slot allocation** (`allocate_new_domain_slots` + gradient hook `_register_va_grad_mask`):

| Domain | Market | CUHK-SYSU | Duke | MSMT17 | CUHK03 |
|---|---|---|---|---|---|
| new slots per layer | 8 | 8 | 8 | 8 | 4 |
| active slots after step | 8 | 16 | 24 | 32 | **36 (full)** |
| slots trainable in this step | 0–7 | 8–15 | 16–23 | 24–31 | 32–35 |

Old slots get **zero gradient** from then on, so the knowledge parametrised in them is preserved exactly.
Top-k selection still searches *all* active slots, so old experts can be reused for similar new data.

### 4.4 Selective unfreezing, paper §3.4.3 · `train_lifelong.py`
* **Domain 1 (Market):** everything on the visual side is trainable (full fine-tuning of ViT-B/16 + prompts).
* **Domains 2–5:** trainable = current VA-Prompt slots + G-Prompts + **last 4 transformer blocks** + BNNeck and
  classifier heads (≈ 4 × 7.1 M ≈ 28 M parameters for the blocks, about a third of the ViT). The patch embedding, blocks 1–8,
  `ln_post`, and `proj` stay frozen.

### 4.5 EMA teacher and VISKD, paper §3.4.1 · `utils.py: EMATeacher`, `losses.py: KDLosses`
The teacher starts as the previous-domain model and follows the student slowly:

$$\theta_{tea} \leftarrow m\,\theta_{tea} + (1-m)\,\theta_{stu},\qquad m=0.997\ \text{(after every iteration; BN statistics too)}$$

VISKD has two parts:

$$\mathcal{L}_{VISKD}=\underbrace{0.5\cdot\tfrac13\sum_{f\in\{f_{pen},f_{cls},f_{proj}\}}\mathrm{MSE}(f^{s},f^{t})}_{\text{feature level (Eq. 7)}}+\underbrace{0.5\cdot T^2\,\mathrm{KL}\!\left(\mathrm{softmax}(z^t/T)\,\|\,\mathrm{softmax}(z^s/T)\right)}_{\text{logit level (Eq. 8)},\ T=4}$$

where $f_{pen}$ = CLS after block 11, $f_{cls}$ = final CLS, $f_{proj}$ = projected CLS, and $z = v\,T_{bank}^\top$
are image→text logits against the current domain's text bank. **Why EMA rather than a frozen old model?** A frozen
teacher pins the student to the past and blocks plasticity. An EMA teacher drifts slowly, so it damps sudden
semantic drift without preventing adaptation.

### 4.6 Stage-2 objective · `losses.py: make_loss` + `engine.py: do_train_stage2`

$$\mathcal{L}_{S2}= 0.25\,[\mathrm{CE}_{ls}(W f_{cls}^{bn})+\mathrm{CE}_{ls}(W' f_{proj}^{bn})] + [\mathrm{Tri}(f_{pen})+\mathrm{Tri}(f_{cls})+\mathrm{Tri}(f_{proj})] + \mathrm{CE}_{ls}(v\,T_{bank}^\top) + \mathcal{L}_{VISKD}$$

* $\mathrm{CE}_{ls}$: cross-entropy with label smoothing $\varepsilon=0.1$. $f^{bn}$: after BNNeck.
* Tri: batch-hard triplet with margin 0.3. Batches are **PK-sampled**: 16 identities × 4 images (12 × 4 for CUHK03).
* The text bank $T_{bank}$ is computed once from the trained TA-Prompt and acts as a **text classifier**.

**Test feature:** $[f_{cls}\ (768) \,;\, f_{proj}\ (512)]$ *before* BN, L2-normalised, Euclidean ranking.

## 5. Training protocol (from `configs/pad.yml`)

| | Stage 1 (TA-Prompt) | Stage 2 (visual) |
|---|---|---|
| Optimiser | Adam; **prompts at 5e-3** (2e-3 on Market) | Adam; backbone/heads 5e-6, prompts 5e-3 (2e-3 on Market) |
| Schedule | cosine, 3 warm-up epochs | linear warm-up 10 epochs (×0.1 start), step ×0.1 at milestones |
| Epochs: Market / SYSU / Duke / MSMT / C03 | 20 / 12 / 12 / 15 / 10 | 30 / 25 / 25 / 32 / 28 (milestones 18-26 / 14-22 / 14-22 / 18-28 / 16-24) |
| Batch | 64 (48 on CUHK03) | 64 (48 on CUHK03) |
| Input | 256×128, flip, pad 10 + crop, random erasing p = 0.5 (0.6 on CUHK03), mixed precision (fp16) | |
| Hardware | **1 GPU** (README: multi-GPU DataParallel weakens distillation), seed 42 | |

**Evaluation.** After each step the model is evaluated on every domain seen so far (mAP and Rank-1). The headline is
the final step's per-domain numbers and their mean (**Seen-Avg**). Generalisation is measured on 7 **unseen**
datasets: GRID, PRID, and i-LIDS averaged over 10 splits; VIPeR and CUHK01 over 20 runs (10 splits × 2
directions); CUHK02 and SenseReID on one fixed split. Their mean is **Unseen-Avg**.

## 6. Reported results (AKA order-1, final step)

| | Market | CUHK-SYSU | Duke | MSMT17 | CUHK03 | Seen-Avg |
|---|---|---|---|---|---|---|
| PAD mAP | 77.5 | 93.9 | 71.1 | 37.7 | 66.4 | 69.3* |
| PAD Rank-1 | 89.8 | 94.9 | 82.6 | 64.0 | 68.5 | 80.0* |

\*Mean of the five columns. The paper also reports a **7-seed** result of **70.30 ± 0.49 mAP / 80.98 ± 0.31 R1**
for Seen-Avg. These values come from search-engine extracts of the arXiv HTML. Check them, and the
Unseen-Avg and order-2 numbers, in Tables 1–2 of the PDF, then edit `PAPER_REPORTED` in the notebook if needed.

**What counts as a successful replication?** The 7-seed std is about 0.5 mAP, so a single run within about **±1 point
of Seen-Avg** is consistent. Per-domain gaps of 1–2 points are normal for one seed. GPU type (T4 vs the authors'
GPU), cuDNN non-determinism, and dataset version differences also move numbers slightly.

## 7. Implementation observations (code vs. paper description)

These came from reading the official code carefully. They are not necessarily bugs, but they are worth raising
with your guide and in any write-up. The notebook reproduces the official behaviour in every case, so its numbers
stay comparable.

1. **The "Fixed-T" text anchor is the *initial* prompt of the current domain, not the previous domain's text.**
   On resume, only the visual branch is loaded (`_filter_resume_state_dict`), so the TA-Prompt of each new domain
   is freshly random. `model_old` is copied **before** Stage 1, so TEXKD pulls the student's similarity
   distribution toward that of the *untrained* prompts, i.e. toward the frozen encoder's response to roughly
   *"A photo of a person"*. That fits the paper's thesis (the frozen text encoder is the anchor), but it is a
   regulariser toward a generic text prior rather than a transfer of old identities' text features.
2. **E-Prompt keys are never trained.** Top-k selection runs under `@torch.no_grad()` and there is no
   key–query matching loss (unlike L2P/DualPrompt). The keys stay at their random initialisation, so slot
   selection works like a fixed random projection of the layer's mean token. Only the prompt values learn.
3. **Test-time slot count.** `test_lifelong.py` rebuilds `active_sizes` by counting slots with non-zero
   weights. Unused slots are randomly initialised (not zero), so this always yields **36**. After step *t* < 5,
   evaluation therefore lets top-k pick from slots that were never trained. The *final* result is unaffected
   (all 36 are allocated by then), but the intermediate forgetting curve is affected. The notebook switch
   `OFFICIAL_EVAL_SLOT_RECONSTRUCTION=False` evaluates with the training-time slot count, which makes a nice small
   ablation.
4. **CUHK-SYSU camera IDs.** The README says to rename all images to `{pid}_c1_{idx}.jpg`. If query and gallery
   both use camera 1, the standard evaluator (which ignores same-ID **and** same-camera gallery hits) discards
   every true match and fails. The notebook gives the query split camera 2, as the AKA/PTKP loaders do.
5. **Stage 1 trains prompts at `PROMPT_LR`** (5e-3 / 2e-3), not at `STAGE1.BASE_LR` (3.5e-4), because the optimiser
   routes every parameter whose name contains `prompt_learner` into the prompt group.
6. **VISKD includes the penultimate-layer CLS**, and the triplet loss is applied to all three features.
7. **Unseen data path.** The README shows `data/Unseen/<set>`, but the loaders read `data/<set>`.
8. **Single GPU matters.** With more than one GPU visible, the code silently switches to `nn.DataParallel` without
   SyncBN, which the authors warn increases forgetting. The notebook pins one GPU (Kaggle's T4 x2 exposes two).

## 8. The reproduction notebook

**What is identical to the official code:** model, prompt pool, losses, optimiser groups, schedulers, sampler,
augmentations, training order, per-domain overrides, seeds, deterministic cuDNN, fp32 evaluation, and the unseen
split protocol.

**Verified numerically.** A test loads the *official* `pad` package (CUDA redirected to CPU) next to the notebook
code and compares them. All of the following matched **exactly (difference 0.0)**:
* all CLIP-derived weights after positional-embedding resizing, and the TA-Prompt prefix/suffix embeddings (the
  notebook ships pre-computed token IDs, `[49406, 320, 1125, 539, 320, 343, 343, 343, 343, 2533, 269, 49407]`,
  so it needs no tokenizer vocabulary file);
* training-mode forward pass (ID scores, the three features, projection), eval feature, and text features;
* CMC and mAP from the notebook's chunked evaluator vs the official `_eval_func`;
* the set of trainable tensors and the optimiser groups/LRs in Stage 1 and Stage 2 of a later domain.

The whole notebook was also executed end to end on synthetic data in every supported dataset format: 5 domains,
all evaluations, 6 unseen sets, results table and figure, and resume from an attached previous output. A resumed
run reproduced the same metrics exactly.

**What is different (infrastructure only):**

| Change | Why | Effect on results |
|---|---|---|
| Kaggle dataset auto-discovery + symlinks | Kaggle datasets have arbitrary layouts | none |
| CUHK03 converted with h5py, mapped by the CUHK03-NP file list | the official converter assumes a scipy-readable `.mat`; the real file is v7.3/HDF5 | same split, same naming |
| CUHK-SYSU converter (raw or cuhksysu4reid input) | no converter shipped in the repo | see §7.4 |
| Chunked evaluator | the official one needs ~15 GB RAM for MSMT17 | identical numbers (verified) |
| Saves visual-branch weights only | the official resume loads only these anyway | none |
| CLIP weights: OpenAI URL → HF mirror fallback | Kaggle network reliability | same weights |
| 4 data-loader workers | Kaggle has 4 vCPUs | speed only |

**Running it:** see the notebook's first cells. In short: T4 x2 + Internet on, attach the four Kaggle datasets (§8.1), run once with
`RUN_MODE="quick"` (about 5 min), then `RUN_MODE="full"` with *Save & Run All*. Expect about 6–8 h on one T4
(MSMT17 is the longest step). If the 12 h limit is hit, attach the run's output as an input and rerun, and finished
domains are skipped.

**Datasets:** see §8.1. On Kaggle: Market-1501 `pengcw1/market-1501`, DukeMTMC-reID `whurobin/dukemtmcreid`,
CUHK03 `priyanagda/cuhk03` (these three confirmed by a real Kaggle run), CUHK-SYSU `manaschaiaonon/cuhk-sysu`.
MSMT17 images are not on Kaggle (request from the authors). Unseen sets are downloaded by the notebook where
public. Note that DukeMTMC-reID was withdrawn by its creators in 2019. Check your institution's policy on using it.

### 8.1 Kaggle-only protocol (`PROTOCOL = "kaggle-4"`, the notebook default)

The MSMT17 images and the seven unseen test sets are not on Kaggle, so by default the notebook runs the paper's
**AKA order-1 sequence with MSMT17 left out**:

**Market-1501 → CUHK-SYSU → DukeMTMC-reID → CUHK03** (Kaggle: `pengcw1/market-1501`, `manaschaiaonon/cuhk-sysu`,
`whurobin/dukemtmcreid`, `priyanagda/cuhk03`)

*Correction to an earlier version of this kit:* `achrafabid7/msmt17` on Kaggle contains a pretrained CLIP-ReID
**model checkpoint**, not the MSMT17 images, so it must not be attached. The notebook now flags any attached input
it cannot use and prints its folder tree. MSMT17 has to be requested from its authors
(http://www.pkuvmc.com/publications/msmt17.html); with it, set `PROTOCOL = "paper-5"`.

| What stays the same as the paper | What changes |
|---|---|
| CLIP ViT-B/16 start, both stages, every loss and weight, all LRs, epochs, batch sizes, and per-domain overrides (Market as the first domain without KD; CUHK03 batch 48, erasing 0.6, 4 new slots), seed, single GPU, and evaluation metric | 4 steps instead of 5, so there is one fewer domain to forget through |
| Prompt-pool mechanics (8 new slots per domain, 4 for CUHK03, old slots frozen) | the pool ends at **28 / 36** slots instead of full |
| | unseen evaluation on the **publicly downloadable** sets only (see below), not all 7 |

**How to read the results.** The paper has no published 4-domain numbers, so the notebook compares against the
paper's 5-domain numbers **for the same four domains** (paper average over Market/CUHK-SYSU/Duke/CUHK03: 77.2 mAP /
84.0 R1). Expected direction of the gap:
* **Market, CUHK-SYSU and Duke** should come out *equal or a little higher* than the paper, because the model skips
  the large MSMT17 step and so has less chance to forget them.
* **CUHK03** (the last step) should land *close to* the paper's number. It may also be slightly higher, since its
  starting model has not been through MSMT17.
* A result clearly *below* the paper, especially on CUHK03 or by many points on the earlier domains, would be a
  meaningful sign of a reproduction problem. That is the useful check to report to your guide.

**Prompt slots when the pool is not full.** Because the pool ends at 28/36, observation §7.3 now affects the
*final* numbers: the official test script lets top-k also pick the 8 never-trained random slots. The notebook
therefore evaluates the final model **twice** and prints both: (a) the official way (all 36 slots, for fidelity),
and (b) with only the 28 trained slots (`final_eval_trained_slots.csv`). Report (a) as "official code behaviour" and
(b) as a sanity variant. A large gap between them is itself a finding worth mentioning.

**Unseen domains with public data.** None of the 7 unseen sets are on Kaggle, so the notebook downloads the ones
that are public without a request form (`DOWNLOAD_PUBLIC_UNSEEN = True`; Internet must be on):

| Set | How it is obtained | Protocol (same as the paper's script) |
|---|---|---|
| GRID | original CUHK zip (**worked on Kaggle, Oct 2026**) | 10 official folds |
| VIPeR | original UCSC zip, then any Internet Archive copy, MD5-verified (**original host was down in Oct 2026; no archive copy found**) | 20 runs (10 splits × 2 directions) |
| i-LIDS (QMUL pedestrian) | original QMUL tgz, then any Internet Archive copy (**original returned 404 in Oct 2026**) | 10 random splits |
| SenseReID | Google Drive (`gdown`) (**file no longer public in Oct 2026**) | 1 fixed split |
| PRID2011 | optional: paste the `prid_2011.zip` link from the TU Graz page into `PRID_ZIP_URL` | 10 splits |
| CUHK01 / CUHK02 | request form only; attach if you have them | 20 runs / 1 split |

These hosts are old university servers, so a source can be offline on the day you run. Each set falls back to the
next source, and a set that cannot be fetched is skipped with a message (the notebook's log shows exactly which
sets were evaluated). The printed **Unseen-Avg covers only the available sets**, so it is *not* comparable to the
paper's 7-set Unseen-Avg. Compare per dataset instead (results in `unseen_summary.csv`). The DualNorm test-set
bundle is not used: it re-packs the sets into per-identity folders with fixed splits, which does not match the
official PAD loaders or the random-split protocol.

To run the full paper protocol later, upload CUHK-SYSU as a private Kaggle dataset and set `PROTOCOL = "paper-5"`.

### 8.2 Our run: results (Kaggle, one T4, `kaggle-4`, `RUN_MODE="full"`, seed 42)

**Setup actually used:** Market-1501 → CUHK-SYSU → DukeMTMC-reID → CUHK03 (AKA order-1 without MSMT17). Kaggle
inputs `pengcw1/market-1501`, `manaschaiaonon/cuhk-sysu` (raw release, converted in the notebook),
`whurobin/dukemtmcreid`, `priyanagda/cuhk03` (CUHK03-NP detected). Total wall time **6 h 12 min**: Market 1 h 05,
CUHK-SYSU 2 h 10, Duke about 1 h 50, CUHK03 46 min, plus evaluation.

**Dataset statistics match the standard protocols exactly:** Market 751/12,936 train, 3,368 query, 15,913 gallery ·
CUHK-SYSU 5,532/15,088 train, 2,900 query, 5,447 gallery · Duke 702/16,522 train, 2,228 query, 17,661 gallery ·
CUHK03-NP 767/7,365 train, 1,400 query, 5,332 gallery.

**Final model (after CUHK03), mAP / Rank-1 in %** (official evaluation, i.e. all 36 prompt slots):

| Domain | Ours mAP | Paper mAP | Δ | Ours R1 | Paper R1 | Δ |
|---|---|---|---|---|---|---|
| Market-1501 | 79.0 | 77.5 | +1.5 | 90.4 | 89.8 | +0.6 |
| CUHK-SYSU | 92.2 | 93.9 | −1.7 | 93.3 | 94.9 | −1.6 |
| DukeMTMC-reID | 66.7 | 71.1 | −4.4 | 79.4 | 82.6 | −3.2 |
| CUHK03 | 68.1 | 66.4 | +1.7 | 71.1 | 68.5 | +2.6 |
| **Average (4 domains)** | **76.5** | **77.2** | **−0.7** | **83.6** | **83.9** | **−0.4** |

Paper columns are PAD's AKA order-1 final-step numbers for the same four domains. They come from the 5-domain
sequence, and were taken from search extracts of the paper, so check them against Table 1 of the PDF.

**mAP after each step (forgetting matrix):**

| After step | Market | CUHK-SYSU | Duke | CUHK03 | Avg |
|---|---|---|---|---|---|
| Market | 85.5 | – | – | – | 85.5 |
| CUHK-SYSU | 82.3 | 93.9 | – | – | 88.1 |
| Duke | 76.8 | 91.7 | 75.1 | – | 81.2 |
| CUHK03 | 79.0 | 92.2 | 66.7 | 68.1 | 76.5 |

**Unseen domains** (final model; same split protocol as the paper's script):

| Set | Runs | Rank-1 | mAP | Source |
|---|---|---|---|---|
| GRID | 10 official folds | 44.2 | 54.9 | original CUHK link |
| i-LIDS | 10 random splits | 77.2 | 83.9 | Internet Archive copy (2015) of the QMUL file |
| VIPeR, PRID, CUHK01, CUHK02, SenseReID | – | – | – | not obtainable publicly in Oct 2026 |

Average over these 2 sets: 60.7 R1 / 69.4 mAP. This is **not** comparable to the paper's 7-set Unseen-Avg; compare
GRID and i-LIDS individually with the paper's per-dataset unseen columns, if Table 1 lists them.

**Evaluation with only the 28 trained prompt slots** (§7.3 check): Market 79.2, CUHK-SYSU 92.2, Duke 67.9,
CUHK03 69.7 mAP, average **77.3 mAP / 84.5 R1**, i.e. +0.8 mAP over the official evaluation. Letting top-k pick the 8
never-trained random slots costs a little accuracy but does not change the conclusion.

**Interpretation.**
1. **The method replicates.** On the four domains it covers, the overall average is within 0.7 mAP and 0.4 R1 of the
   paper, about the size of the paper's own seed-to-seed spread (±0.49 mAP on the 5-domain average). That holds
   even though one domain is missing and only one seed was run.
2. **Per domain, three of four are within ±1.7 mAP.** Market and CUHK03 are slightly above the paper, CUHK-SYSU
   slightly below.
3. **Duke is the clear exception (−4.4 mAP),** contrary to our expectation that earlier domains would do *better*
   without MSMT17. Right after training on it Duke reaches 75.1 mAP, but the CUHK03 step costs it 8.3 points, the
   largest drop in the run. One plausible reason is that in the paper's sequence the large, diverse MSMT17 step sits
   between Duke and CUHK03, and the EMA teacher carried into CUHK03 then already covers broader visual statistics.
   Here the model jumps straight from Duke to the small, visually distinct CUHK03. Confirming this needs either the
   5-domain run (with MSMT17) or more seeds.
4. **Backward transfer is visible:** Market *recovers* from 76.8 to 79.0 mAP after the CUHK03 step, and CUHK-SYSU
   barely moves (93.9 → 92.2). This matches the paper's claim that the frozen text anchor and EMA distillation
   limit drift.
5. **Limitations:** single seed; MSMT17 missing (so this is not Table 1's exact protocol); only 2 of 7 unseen sets;
   paper numbers not yet checked against the PDF.

### 8.3 Vehicle extension: generalized object ReID (`PROTOCOL = "kaggle-4+veh"`, the notebook default)
**Not part of the PAD paper.** The question is whether a lifelong ReID model built for persons can also learn a new
object category, and what that costs for the person domains.

**Sequence.** Market-1501 → CUHK-SYSU → DukeMTMC-reID → CUHK03 → **VeRi-776 → VRIC**. `"paper-5+veh"` inserts
MSMT17 as in the paper.

**Datasets.** Both are on Kaggle. VeRi-776 is the most widely reported vehicle ReID benchmark. VRIC adds a domain
shift inside the vehicle category: low resolution, motion blur, weather and illumination changes from traffic video.
VehicleID, the other common benchmark, is not on Kaggle (licence request at PKU), so it is not used.

| Dataset | Train | Test protocol | Source |
|---|---|---|---|
| VeRi-776 (20 cameras) | 576 IDs, 37,778 images | 1,678 queries vs 11,579 gallery images (200 IDs); same-vehicle same-camera matches removed | Kaggle `abhyudaya12/veri-vehicle-re-identification-dataset` |
| VRIC (60 cameras, UA-DETRAC traffic video) | the Kaggle copy holds only `vric/<id>/` folders (2,811 vehicles, the size of the official training part). The notebook splits them 50/50 by identity (seed 0); the official layout is used instead if attached | single-shot test like the official one: per test vehicle, earliest frame = query, latest frame = gallery (largest time gap) | Kaggle `starkking07/vehicle-reidentification-in-context` |

**Design choices**, each kept as close to PAD as possible:

| Choice | Setting | Why |
|---|---|---|
| Input size | **256×128 for every domain**, as PAD | One ViT position-embedding grid serves the whole sequence, and the person steps stay exactly as published. Vehicle papers use 256×256, so vehicle scores are somewhat lower than single-domain vehicle models |
| Text prompt | "A photo of a X X X X **vehicle**." on vehicle domains | as CLIP-ReID does for its vehicle datasets; "vehicle" is a single CLIP token (id 5299), so the template length is unchanged |
| VA-Prompt slots | 4 new slots per vehicle domain | `kaggle-4` uses 8+8+8+4 = 28 of 36 slots, so the pool ends exactly full (36). `paper-5` already uses 36, so `paper-5+veh` enlarges the pool to 44, which slightly changes the person steps |
| Schedule, losses, KD | PAD's shared per-domain settings (stage 1: 12 epochs; stage 2: 25 epochs; TEXKD + VISKD; last-4-block unfreezing) | no vehicle-specific tuning |
| VRIC layout | Kaggle by-identity folders (our split), official list files, per-split identity folders, or id-prefixed names | the Kaggle copy has no official test split, so VRIC numbers are not comparable to published VRIC results |

**What is reported:**
* the usual matrix (all seen domains after every step);
* the person domains after CUHK03 (still comparable to the paper) vs after the vehicle steps. The difference is the
  forgetting caused by learning a new category: Person-Avg Δ;
* the vehicle results when just learned and at the end (VeRi-776 forgetting after VRIC);
* Vehicle-Avg and All-Avg;
* VRIC Rank-1, Rank-5 and mAP with the single-shot test described above.

**Run time.** About 11–14 h on one T4, so 2 sessions; the second session resumes after the last finished domain.
Without VRIC attached, the sequence ends after VeRi-776.

### 8.4 Our run with the vehicle extension (Kaggle, one T4, `kaggle-4+veh`, `RUN_MODE="full"`, seed 42)
**What ran:** Market → CUHK-SYSU → Duke → CUHK03 → VeRi-776 in one session, **9 h 38 min**. Step times:

| Step | Time |
|---|---|
| Market | 59 min |
| CUHK-SYSU | 1 h 57 |
| Duke | 1 h 37 |
| CUHK03 | 42 min |
| VeRi-776 | 3 h 42 |

VeRi-776 matched the standard statistics exactly: 576 IDs / 37,778 train, 1,678 query, 11,579 gallery. VRIC was
**not** used. The Kaggle copy turned out to be `vric/<id>/*.jpg`, i.e. 2,811 vehicle folders and no probe/gallery
split, a layout the notebook did not yet read. It now does (§8.3), so the next session trains only the VRIC step.

**mAP / Rank-1 (%) after each step:**

| After step | Market | CUHK-SYSU | Duke | CUHK03 | VeRi-776 | Avg |
|---|---|---|---|---|---|---|
| Market | 85.5 / 93.1 | – | – | – | – | 85.5 / 93.1 |
| CUHK-SYSU | 82.5 / 91.7 | 94.1 / 94.8 | – | – | – | 88.3 / 93.2 |
| Duke | 74.9 / 88.4 | 90.7 / 91.8 | 73.8 / 84.0 | – | – | 79.8 / 88.1 |
| CUHK03 | 78.6 / 89.6 | 92.1 / 93.0 | 65.7 / 79.1 | 67.7 / 70.2 | – | 76.0 / 83.0 |
| VeRi-776 | 63.3 / 80.7 | 84.5 / 86.4 | 55.1 / 71.9 | 44.6 / 46.6 | 65.8 / 88.5 | 62.7 / 74.8 |

**1. The person part replicates PAD again.**
* After CUHK03: 76.0 mAP / 83.0 R1, against the paper's 77.2 / 83.9 (−1.2 / −0.9).
* The earlier `kaggle-4` run (§8.2) gave 76.5 / 83.6 with the same seed. The ≈0.5 mAP gap between the two runs is
  GPU non-determinism, about the paper's own ±0.49 seed spread.
* Duke is again the weakest domain (−5.4 here, −4.4 before). Seen twice, this looks systematic rather than noise:
  the missing MSMT17 step is the likely cause (§8.2, point 3).

**2. Learning vehicles costs the person domains a lot.** Person-Avg mAP after CUHK03 vs after VeRi-776:

| Domain | Δ mAP |
|---|---|
| Market | −15.4 |
| CUHK-SYSU | −7.6 |
| Duke | −10.6 |
| CUHK03 | −23.0 |
| **Person-Avg** | **−14.1 (76.0 → 61.9)** |

For comparison, the largest single-step loss *between person domains* was ≈8 mAP (Duke after CUHK03; Market after
Duke). So one cross-category step causes roughly **2–3× the forgetting of a person→person step**:
* CUHK03, the most recent and smallest set, suffers most;
* CUHK-SYSU, with many identities and the most varied scenes, suffers least.

**3. Generalisation to unseen person datasets also drops.** Final model of this run vs the final model of the
`kaggle-4` run (§8.2, a different run, same settings):

| Set | This run (after VeRi-776), R1 / mAP | `kaggle-4` run (after CUHK03), R1 / mAP |
|---|---|---|
| GRID | 26.7 / 36.4 | 44.2 / 54.9 |
| i-LIDS | 64.0 / 73.9 | 77.2 / 83.9 |

**4. The vehicle domain itself is learned reasonably well.** VeRi-776 reaches 65.8 mAP / 88.5 R1 at 256×128, with
only prompts and the last 4 ViT blocks trainable. That is well below single-dataset vehicle models (typically
80+ mAP at 256×256), but Rank-1 is high.

**5. The unused prompt slots do not matter.** Evaluating with only the 32 trained slots (pool not full because
VRIC was missing) changes every domain by ≤ 1.1 mAP.

**Likely reasons for the large cross-category forgetting.** These are hypotheses, each testable with the existing
switches:
* **Distillation only sees the current domain.** TEXKD and VISKD compare old and new model outputs on *vehicle*
  images. With no exemplars, nothing constrains the person feature manifold directly, and vehicle images are far
  from it.
* **More updates.** The VeRi-776 step has 37,778 images × 25 stage-2 epochs, the longest step of the run. Drift grows
  with the number of updates of the 4 unfrozen blocks.
* **Prompt routing has no category separation.** VA-Prompt keys are not pulled towards their queries (§7.2), so person
  images can select vehicle slots and the reverse.
* **Squeezed inputs.** 256×128 vehicle crops need a larger shift in the shared features than person crops do.

**Next experiments:**
* fewer unfrozen blocks or epochs for vehicle steps (`UNFREEZE.LAST_BLOCKS`, `SOLVER.STAGE2.MAX_EPOCHS` in
  `DOMAIN_OVERRIDES["veri776"]`);
* larger `DISTILL.LAMBDA_FEAT` and `LAMBDA_LOGIT`;
* routing analysis: which slots person vs vehicle images select;
* the reverse order (vehicles first).

## 9. Suggested follow-up experiments (cheap, informative)

* **Seed variance:** 2–3 seeds (`BASE_CFG["SOLVER"]["SEED"]`) to compare against the paper's ±0.49.
* **Ablations by switching off one component:** `TEXTKD.ENABLE=False`, `DISTILL.ENABLE=False`,
  `VA_PROMPT.ENABLE=False`, `UNFREEZE.LAST_BLOCKS=0`. Each changes one line in `BASE_CFG`.
* **Observation §7.3:** rerun the evaluation with `OFFICIAL_EVAL_SLOT_RECONSTRUCTION=False` (no retraining needed).
* **Observation §7.2:** add a key–query pull loss and see whether learned routing helps.
* **Vehicle extension (§8.3):** vehicles first (VeRi → VRIC → persons) to see whether forgetting is symmetric;
  256×256 input for all domains; VehicleID instead of VRIC if a licensed copy is available.

## 10. Sources
* PAD paper, arXiv 2605.05027 ([abs](https://arxiv.org/abs/2605.05027), [html](https://arxiv.org/html/2605.05027)) and code ([zu-zi/PAD](https://github.com/zu-zi/PAD)).
* CLIP-ReID (Li, Sun, Li; AAAI 2023): the two-stage text-prompt recipe PAD builds on.
* AKA benchmark (Pu et al., CVPR 2021; [TPCD/LifelongReID](https://github.com/TPCD/LifelongReID)): the LReID protocol and `cuhksysu4reid` preprocessing.
* DualPrompt (Wang et al., ECCV 2022): the G-/E-prompt design.
* CUHK03-NP split (Zhong et al., CVPR 2017; [person-re-ranking](https://github.com/zhunzhong07/person-re-ranking)).
* Kaggle datasets: [Market-1501](https://www.kaggle.com/datasets/pengcw1/market-1501), [DukeMTMC-reID](https://www.kaggle.com/datasets/whurobin/dukemtmcreid), [CUHK-SYSU](https://www.kaggle.com/datasets/manaschaiaonon/cuhk-sysu), [CUHK03](https://www.kaggle.com/datasets/priyanagda/cuhk03).
