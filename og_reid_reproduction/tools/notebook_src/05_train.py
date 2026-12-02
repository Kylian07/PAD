# %% [markdown]
# ## ▶ Train (official `train_meta.py`, `torchrun` on both GPUs)
# This is `dist_train_meta.sh` from the repository: `torchrun --nproc_per_node=2 train_meta.py --config_file ...
# MODEL.DIST_TRAIN True`. The official loop saves `ckpt_<epoch>.pth` (model, optimizer, scheduler, config) after
# every epoch. If an earlier session stopped, the newest checkpoint (from this session's output or an attached
# earlier output) is passed as `RESUME`, and training continues from the next epoch. The final weights are
# `transformer_meta_<epochs>.pth`.

# %%
FINAL_WEIGHTS = osp.join(TRAIN_OUT, f"transformer_meta_{_ep}.pth")


def _find_in_inputs(fname_glob):
    return sorted(glob.glob(osp.join(INPUT_ROOT, "**", "OGReID_outputs", "train", fname_glob), recursive=True))


def latest_checkpoint():
    cands = glob.glob(osp.join(TRAIN_OUT, "ckpt_*.pth")) + _find_in_inputs("ckpt_*.pth")
    if not cands:
        return None
    best = max(cands, key=lambda p: int(re.search(r"ckpt_(\d+)\.pth", p).group(1)))
    if not best.startswith(TRAIN_OUT):
        shutil.copy(best, TRAIN_OUT)
        for log in _find_in_inputs("train_log.txt")[:1]:
            if not osp.exists(osp.join(TRAIN_OUT, "train_log.txt")):
                shutil.copy(log, TRAIN_OUT)
        best = osp.join(TRAIN_OUT, osp.basename(best))
    return best


if not osp.isfile(FINAL_WEIGHTS):
    for p in _find_in_inputs(osp.basename(FINAL_WEIGHTS)):
        shutil.copy(p, FINAL_WEIGHTS); print("[resume] final weights found in", p); break

TRAINING_DONE = osp.isfile(FINAL_WEIGHTS)
if TRAINING_DONE:
    print(f"[skip] training already finished: {FINAL_WEIGHTS}")
else:
    ckpt = latest_checkpoint() if RESUME else None
    env = dict(os.environ, OMP_NUM_THREADS="2",
               OGREID_DEADLINE=str(T_NOTEBOOK_START + (MAX_SESSION_HOURS - EVAL_RESERVE_HOURS) * 3600))
    if PAIR_ALIGN_WITH_GRAD:
        env["OGREID_PAIR_GRAD"] = "1"
    if RUN_MODE != "full":
        env["OGREID_MAX_ITERS"] = str(QUICK["max_iters"])
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={NUM_GPUS}",
           "train_meta.py", "--config_file", RUN_CFG_PATH]
    if ckpt:
        cmd += ["RESUME", ckpt]
        print(f"[resume] from {ckpt}")
    if DEVICE != "cuda":
        print("!! no GPU: the official training code needs CUDA (DDP + AMP); skipping training")
    else:
        print("$", " ".join(cmd), "\n")
        t0 = time.time()
        log_path = osp.join(OUT_DIR, "torchrun_stdout.txt")
        with open(log_path, "a") as logf:
            proc = subprocess.Popen(cmd, cwd=SRC_DIR, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, bufsize=1)
            for line in proc.stdout:
                logf.write(line)
                print(line, end="")
                m = re.search(r"Epoch (\d+) done\. Total time: ([\d.]+)s", line)
                if m and RUN_MODE == "full":
                    ep, dt = int(m.group(1)), float(m.group(2))
                    left = (_ep - ep) * dt / 3600
                    print(f"   [estimate] {left:.1f} h of training left; "
                          f"{MAX_SESSION_HOURS - (time.time() - T_NOTEBOOK_START) / 3600:.1f} h left in this session")
            rc = proc.wait()
        print(f"\n[train] exit code {rc}, {timedelta(seconds=int(time.time() - t0))}")
        TRAINING_DONE = osp.isfile(FINAL_WEIGHTS)
        if not TRAINING_DONE:
            print("[stop] training not finished (session budget or error above). Attach this notebook's output as an "
                  "input and run again to resume from the last epoch checkpoint.")
