# %% [markdown]
# ## Training
# All three stages run as subprocesses in `SRC_DIR`, with output streamed here. Each one resumes from its
# checkpoint in `runs/` when present.
#
# | Stage | Script | What it trains | Paper / code settings |
# |---|---|---|---|
# | 0 | `train_cls.py` | LoraCLIP degradation classifier → `best_cls_state.pth` | not specified in the paper; here Adam 5e-4, cosine, 10 epochs, batch 64, class-balanced CE |
# | 1 | `train_dmf.py --stage 1` (= `train_main0.py`) | encoder + `decode_vi` + `decode_ir` (DC-MoE) → `F_base.pth` | Adam 2e-4, 1,000 epochs, batch 1 |
# | 2 | `train_dmf.py --stage 2` (= `train_main1.py`) | FusionGate + `decode_fi` → `F.pth` | Adam 1e-4, 500 epochs, batch 1 |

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


D1, HAV = osp.join(DATA, "datasets1"), osp.join(DATA, "Havard-noise")
CLS_CKPT = osp.join(RUNS, "best_cls_state.pth")

# %% [markdown]
# ### Stage 0: degradation classifier

# %%
if osp.exists(CLS_CKPT):
    print("classifier already trained:", json.load(open(osp.join(RUNS, "cls_summary.json"))))
else:
    run([sys.executable, "train_cls.py", "--data", D1, "--hav", HAV, "--out", RUNS, "--epochs", str(CLS_EPOCHS),
         "--lora", CLS_LORA, "--workers", "4"] + (["--max_items", "64"] if RUN_MODE == "quick" else []))
print(pd.read_csv(osp.join(RUNS, "cls_log.csv")).to_string(index=False))

# %% [markdown]
# ### Stages 1 and 2: restoration, then fusion
# With `PROTOCOL="kaggle"`, the time left in this session (minus `EVAL_RESERVE_MIN`) is split between the two stages.
# Each stage measures its speed during its first epoch and sets its epoch count to fill its share.
#
# With `PROTOCOL="paper"`, the epoch counts are fixed at 1,000 / 500 and each session continues from the last
# checkpoint.

# %%
def train_stage(stage, budget_h):
    common = ["train_dmf.py", "--stage", str(stage), "--data", D1, "--hav", HAV, "--cls", CLS_CKPT, "--out", RUNS,
              "--epochs", str(EPOCHS_1 if stage == 1 else EPOCHS_2), "--lr", str(LR_1 if stage == 1 else LR_2),
              "--lr_schedule", LR_SCHEDULE, "--ssim_range", str(SSIM_RANGE), "--crop", str(CROP),
              "--workers", "2", "--seed", str(SEED),
              "--deadline", str(time.time() + budget_h * 3600)]
    if PROTOCOL == "kaggle":
        common += ["--fit_seconds", str(max(budget_h, 0.05) * 3600 * 0.97)]
    if QUICK_ITERS:
        common += ["--max_iters", str(QUICK_ITERS)]
    run(launcher() + common)


train_h = hours_left() - EVAL_RESERVE_MIN / 60
print(f"time left for training: {train_h:.2f} h")
if not stage_done(1):
    train_stage(1, train_h * STAGE1_SHARE if PROTOCOL == "kaggle" else train_h)
if stage_done(1) and not stage_done(2):
    train_stage(2, hours_left() - EVAL_RESERVE_MIN / 60)
print("stage 1 complete:", stage_done(1), "| stage 2 complete:", stage_done(2))

# %%
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
for i, st in enumerate((1, 2)):
    p = osp.join(RUNS, f"stage{st}_log.csv")
    if osp.exists(p):
        L = pd.read_csv(p)
        ax[i].plot(L.epoch + 1, L.loss, label="loss")
        ax2 = ax[i].twinx()
        ax2.plot(L.epoch + 1, L.lr, "r--", label="lr")
        ax2.set_yscale("log")
        ax[i].set_title(f"stage {st}: {len(L)} epochs (target {int(L.epochs.iloc[-1])})")
        ax[i].set_xlabel("epoch")
plt.tight_layout(); plt.savefig(osp.join(RUNS, "training_curves.png"), dpi=100); plt.show()
