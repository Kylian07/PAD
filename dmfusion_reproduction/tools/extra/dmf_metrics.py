"""Python port of the fusion metrics in the repository's Evaluation/ folder (MATLAB toolbox of L. Tang et al.).

Conventions follow Evaluation/analysis_Reference.m and Evaluation_for_Single_Image.m:
  * RGB images are converted with MATLAB rgb2gray (0.2989 R + 0.5870 G + 0.1140 B, rounded to uint8);
  * EN and MI use the uint8 images; every other metric uses float images in [0, 255].
Ported: EN, SD, SF, AG (paper Table I/III), Nabf (paper), plus MI, SCD, CC, Qabf, PSNR/SSIM helpers.

Nabf argument order. analysis_Reference.m calls `analysis_nabf(img1_float, img2_float, img_f_float)` with
img1 = infrared and img2 = visible, but analysis_nabf.m is declared `analysis_nabf(f, I1, I2)` with the FUSED image
first. The toolbox therefore treats the infrared image as the "fused" one. `nabf_toolbox` reproduces that call
(this is what tables produced with this toolbox contain); `nabf` is the metric as defined (fused image first).
"""
import numpy as np
from scipy.signal import convolve2d


def rgb2gray_u8(img):
    a = np.asarray(img)
    if a.ndim == 3:
        a = a[..., :3].astype(np.float64)
        a = 0.298936021293775 * a[..., 0] + 0.587043074451121 * a[..., 1] + 0.114020904255103 * a[..., 2]
        a = np.clip(np.round(a), 0, 255)
    return a.astype(np.uint8)


def entropy_u8(u8):
    h = np.bincount(u8.ravel(), minlength=256).astype(np.float64)
    p = h[h > 0] / h.sum()
    return float(-(p * np.log2(p)).sum())


def EN(f_u8):
    return entropy_u8(f_u8)


def SD(f):
    f = f.astype(np.float64)
    return float(np.sqrt(((f - f.mean()) ** 2).mean()))


def SF(f):
    f = f.astype(np.float64)
    rf = np.sqrt((np.diff(f, axis=0) ** 2).mean())
    cf = np.sqrt((np.diff(f, axis=1) ** 2).mean())
    return float(np.sqrt(rf ** 2 + cf ** 2))


def AG(f):
    f = f.astype(np.float64)
    gy, gx = np.gradient(f)          # same as MATLAB gradient(band, 1, 1)
    r, c = f.shape
    return float(np.sqrt((gx ** 2 + gy ** 2) / 2).sum() / ((r - 1) * (c - 1)))


def _joint_entropy(a, b):
    h = np.bincount(a.ravel().astype(np.int64) * 256 + b.ravel(), minlength=65536).astype(np.float64)
    p = h[h > 0] / h.sum()
    return float(-(p * np.log2(p)).sum())


def MI(a_u8, b_u8, f_u8):
    ha, hb, hf = entropy_u8(a_u8), entropy_u8(b_u8), entropy_u8(f_u8)
    return (ha + hf - _joint_entropy(f_u8, a_u8)) + (hb + hf - _joint_entropy(f_u8, b_u8))


def _corr2(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


def SCD(a, b, f):
    a, b, f = (x.astype(np.float64) for x in (a, b, f))
    return _corr2(f - b, a) + _corr2(f - a, b)


def CC(a, b, f):
    a, b, f = (x.astype(np.float64) for x in (a, b, f))
    fm = f - f.mean()
    raf = ((a - a.mean()) * fm).sum() / np.sqrt(((a - a.mean()) ** 2).sum() * (fm ** 2).sum())
    rbf = ((b - a.mean()) * fm).sum() / np.sqrt(((b - b.mean()) ** 2).sum() * (fm ** 2).sum())   # sic: mean(A)
    return float((raf + rbf) / 2)


def _qabf_edges(p):
    h1 = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], np.float64)
    h3 = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float64)
    sx = convolve2d(p, h3, mode="same")
    sy = convolve2d(p, h1, mode="same")
    g = np.sqrt(sx ** 2 + sy ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(sx == 0, np.pi / 2, np.arctan(sy / sx))
    return g, a


def Qabf(a, b, f):
    L, Tg, kg, Dg, Ta, ka, Da = 1, 0.9994, -15, 0.5, 0.9879, -22, 0.8
    gA, aA = _qabf_edges(a.astype(np.float64))
    gB, aB = _qabf_edges(b.astype(np.float64))
    gF, aF = _qabf_edges(f.astype(np.float64))

    def q(gX, aX):
        with np.errstate(divide="ignore", invalid="ignore"):
            G = np.where(gX > gF, gF / gX, np.where(gX == gF, gF, gX / gF))
        A = 1 - np.abs(aX - aF) / (np.pi / 2)
        return (Tg / (1 + np.exp(kg * (G - Dg)))) * (Ta / (1 + np.exp(ka * (A - Da))))
    QAF, QBF = q(gA, aA), q(gB, aB)
    return float((QAF * gA + QBF * gB).sum() / (gA + gB).sum())


def _sobel_kumar(x):
    """Evaluation/sobel_fn.m: correlation with Sobel/8 after symmetric extension (per_extn_im_fn)."""
    xe = np.pad(x, 1, mode="reflect")
    v = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float64) / 8
    h = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], np.float64) / 8
    gv = np.zeros_like(x, dtype=np.float64)
    gh = np.zeros_like(x, dtype=np.float64)
    H, W = x.shape
    for i in range(3):
        for j in range(3):
            win = xe[i:i + H, j:j + W]
            gv += v[i, j] * win
            gh += h[i, j] * win
    return gv, gh


def nabf(f, I1, I2):
    """Evaluation/analysis_nabf.m (Kumar's modified N_abf), arguments in its declared order (fused, A, B)."""
    Td, wt_min, Lg = 2, 0.001, 1.5
    Nrg, kg, sg, Nra, ka, sa = 0.9999, 19, 0.5, 0.9995, 22, 0.5
    f, I1, I2 = (x.astype(np.float64) for x in (f, I1, I2))
    gvA, ghA = _sobel_kumar(I1)
    gvB, ghB = _sobel_kumar(I2)
    gvF, ghF = _sobel_kumar(f)
    gA, gB, gF = np.hypot(ghA, gvA), np.hypot(ghB, gvB), np.hypot(ghF, gvF)

    def rel(gX):
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(gX > gF, gF / gX, gX / gF)
        return np.where((gX == 0) | (gF == 0), 0.0, r)

    def ang(gv, gh):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where((gv == 0) & (gh == 0), 0.0, np.arctan(gv / gh))
    gAF, gBF = rel(gA), rel(gB)
    aA, aB, aF = ang(gvA, ghA), ang(gvB, ghB), ang(gvF, ghF)
    aAF = np.abs(np.abs(aA - aF) - np.pi / 2) * 2 / np.pi
    aBF = np.abs(np.abs(aB - aF) - np.pi / 2) * 2 / np.pi
    QAF = np.sqrt(Nrg / (1 + np.exp(-kg * (gAF - sg))) * Nra / (1 + np.exp(-ka * (aAF - sa))))
    QBF = np.sqrt(Nrg / (1 + np.exp(-kg * (gBF - sg))) * Nra / (1 + np.exp(-ka * (aBF - sa))))
    wtA = np.where(gA >= Td, gA ** Lg, wt_min)
    wtB = np.where(gB >= Td, gB ** Lg, wt_min)
    na = ((gF > gA) & (gF > gB)).astype(np.float64)
    return float((na * ((1 - QAF) * wtA + (1 - QBF) * wtB)).sum() / (wtA + wtB).sum())


def fusion_metrics(ir, vi, fused, extra=True):
    """ir, vi, fused: uint8 arrays (RGB allowed). Returns the paper's metrics (+ extras)."""
    ir8, vi8, f8 = rgb2gray_u8(ir), rgb2gray_u8(vi), rgb2gray_u8(fused)
    irf, vif, ff = (x.astype(np.float64) for x in (ir8, vi8, f8))
    out = {"SD": SD(ff), "AG": AG(ff), "EN": EN(f8), "SF": SF(ff),
           "Nabf": nabf(irf, vif, ff),          # toolbox call order (see module docstring)
           "Nabf_def": nabf(ff, irf, vif)}      # fused image first, as the metric is defined
    if extra:
        out.update({"MI": MI(ir8, vi8, f8), "SCD": SCD(irf, vif, ff), "CC": CC(irf, vif, ff),
                    "Qabf": Qabf(irf, vif, ff)})
    return out


def psnr(x, y, peak=255.0):
    mse = np.mean((x.astype(np.float64) - y.astype(np.float64)) ** 2)
    return float(10 * np.log10(peak ** 2 / max(mse, 1e-10)))
