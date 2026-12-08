"""Degradation synthesis for DMFusion training data (notebook addition; the authors did not release this step).

The released training loader (data_loader/msrs_data1.py) needs, for every pair, a degraded input and a clean target:
    datasets1/{Vis, Inf, Vis_gt, Inf_gt}       (infrared-visible, task 0)
    Havard-noise/{CT, MRI, CT_gt, MRI_gt}      (medical, task 1)
The paper names the degradations (low light, noise, blur, over-exposure on visible; low contrast, noise, blur /
low resolution on infrared) but not their parameters, except for the medical benchmark (Sec. IV-D), which is
reproduced exactly:
    MRI : column-wise low-frequency bias field ("vertical banding"), amplitude 3/255 on the 8-bit scale
    CT  : y = 0.40 x + 0.114, then 4x down-sampling and bicubic up-sampling
Everything here is seeded per file, so re-running produces identical data.
"""
import zlib

import numpy as np
from PIL import Image
from scipy import ndimage

CLASSES = ["clean", "low_light", "over_exposure", "noise", "blur", "low_contrast", "stripe"]
VIS_TYPES = {"clean": 0.10, "low_light": 0.225, "over_exposure": 0.225, "noise": 0.225, "blur": 0.225}
IR_TYPES = {"clean": 0.10, "low_contrast": 0.30, "noise": 0.30, "blur": 0.30}
P_MIX = 0.30            # probability of an extra mild noise on top of a non-noise degradation (coupled degradations)


def file_rng(*keys):
    return np.random.default_rng(zlib.crc32("|".join(map(str, keys)).encode()))


def to_f(img):
    return np.asarray(img, dtype=np.float32) / 255.0


def to_pil(x):
    x = np.clip(np.round(x * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(x)


def _per_channel(fn, x):
    return np.stack([fn(x[..., c]) for c in range(x.shape[2])], -1) if x.ndim == 3 else fn(x)


def gaussian_noise(x, sigma, rng):
    return x + rng.normal(0.0, sigma, x.shape).astype(np.float32)


def blur(x, rng):
    if rng.random() < 0.5:
        s = rng.uniform(1.0, 3.0)
        return _per_channel(lambda c: ndimage.gaussian_filter(c, s), x), {"blur": "gauss", "sigma": round(s, 3)}
    L, ang = int(rng.integers(7, 16)), rng.uniform(0, 180)
    k = np.zeros((L, L), np.float32)
    k[L // 2, :] = 1.0
    k = ndimage.rotate(k, ang, reshape=False, order=1)
    k /= max(k.sum(), 1e-6)
    return _per_channel(lambda c: ndimage.convolve(c, k, mode="reflect"), x), {"blur": "motion", "len": L,
                                                                                 "angle": round(ang, 1)}


def down_up(x, factor, mode=Image.BICUBIC):
    h, w = x.shape[:2]
    im = to_pil(np.clip(x, 0, 1))
    im = im.resize((max(1, w // factor), max(1, h // factor)), mode).resize((w, h), mode)
    return to_f(im)


def pick(types, rng):
    k = list(types)
    return k[int(rng.choice(len(k), p=np.array([types[t] for t in k]) / sum(types.values())))]


def degrade_vis(x, rng, kind=None):
    """x: HxWx3 float [0,1] visible image -> degraded image, label, params."""
    lum = float(x.mean())
    if kind is None:
        kind = pick(VIS_TYPES, rng)
        if kind == "low_light" and lum < 0.25:        # already dark (e.g. MSRS night): darkening it is meaningless
            kind = "noise"
        if kind == "over_exposure" and lum > 0.6:
            kind = "blur"
    p = {}
    if kind == "low_light":
        g, s = rng.uniform(1.5, 2.5), rng.uniform(0.15, 0.45)
        y = s * np.power(x, g)
        k, sr = rng.uniform(0.002, 0.01), rng.uniform(0.005, 0.02)    # Poisson-Gaussian sensor noise
        y = y + rng.normal(0, 1, y.shape).astype(np.float32) * np.sqrt(k * np.clip(y, 0, 1)) + \
            rng.normal(0, sr, y.shape).astype(np.float32)
        p = {"gamma": round(g, 3), "scale": round(s, 3), "shot": round(k, 4), "read": round(sr, 4)}
    elif kind == "over_exposure":
        a, b = rng.uniform(1.6, 2.6), rng.uniform(0.05, 0.25)
        y = x * a + b
        p = {"gain": round(a, 3), "bias": round(b, 3)}
    elif kind == "noise":
        s = rng.uniform(10, 40) / 255
        y = gaussian_noise(x, s, rng)
        p = {"sigma255": round(s * 255, 2)}
    elif kind == "blur":
        y, p = blur(x, rng)
    else:
        y = x.copy()
    if kind not in ("clean", "noise", "low_light") and rng.random() < P_MIX:
        s = rng.uniform(3, 10) / 255
        y = gaussian_noise(y, s, rng)
        p["mix_noise255"] = round(s * 255, 2)
    return np.clip(y, 0, 1), kind, p


def degrade_ir(x, rng, kind=None):
    """x: HxW float [0,1] infrared image."""
    kind = kind or pick(IR_TYPES, rng)
    p = {}
    if kind == "low_contrast":
        a, b = rng.uniform(0.3, 0.6), rng.uniform(0.1, 0.35)
        y = a * x + b
        p = {"a": round(a, 3), "b": round(b, 3)}
    elif kind == "noise":
        s = rng.uniform(10, 40) / 255
        y = gaussian_noise(x, s, rng)
        p = {"sigma255": round(s * 255, 2)}
    elif kind == "blur":
        if rng.random() < 0.5:
            f = int(rng.integers(2, 5))
            y = down_up(x, f)
            p = {"blur": "lowres", "factor": f}
        else:
            y, p = blur(x, rng)
    else:
        y = x.copy()
    if kind not in ("clean", "noise") and rng.random() < P_MIX:
        s = rng.uniform(3, 10) / 255
        y = gaussian_noise(y, s, rng)
        p["mix_noise255"] = round(s * 255, 2)
    return np.clip(y, 0, 1), kind, p


# ---------------- medical (paper Sec. IV-D, exact recipe) ----------------
def mri_banding(x, rng, amp=3.0 / 255):
    """Column-wise low-frequency bias field of amplitude `amp` (fixed-pattern vertical banding)."""
    w = x.shape[1]
    t = np.linspace(0, 1, w, dtype=np.float32)
    prof = np.zeros(w, np.float32)
    for _ in range(3):
        prof += rng.uniform(0.5, 1.0) * np.sin(2 * np.pi * rng.uniform(1, 6) * t + rng.uniform(0, 2 * np.pi))
    prof /= max(np.abs(prof).max(), 1e-6)
    return np.clip(x + amp * prof[None, :], 0, 1), "stripe", {"amp255": round(amp * 255, 2)}


def ct_lowcontrast_blur(x):
    """y = 0.40 x + 0.114, then 4x down-sampling and bicubic up-sampling."""
    y = 0.40 * x + 0.114
    return np.clip(down_up(y, 4), 0, 1), "low_contrast", {"a": 0.40, "b": 0.114, "downup": 4}
