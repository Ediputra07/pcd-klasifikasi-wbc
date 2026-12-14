"""Ekstraksi fitur buatan tangan dari inti (hasil segmentasi) dan area sekitarnya."""
import numpy as np
import cv2
from skimage import measure, morphology
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

from src import pipeline as P

CINCIN_PX = 20   # lebar "cincin sitoplasma" di sekitar inti (piksel)


def _stat_warna(rgb, mask, awalan):
    out = {}
    if mask.sum() < 10:
        mask = np.ones(mask.shape, bool)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[mask].astype(float)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[mask].astype(float)
    for nama, arr in (("H", hsv[:, 0]), ("S", hsv[:, 1]), ("V", hsv[:, 2]),
                      ("L", lab[:, 0]), ("a", lab[:, 1]), ("b", lab[:, 2])):
        out[f"{awalan}_{nama}_mean"] = arr.mean()
        out[f"{awalan}_{nama}_std"] = arr.std()
    return out


def _bentuk(mask):
    lab = measure.label(mask)
    props = measure.regionprops(lab)
    if not props:
        return {k: 0.0 for k in ["inti_luas", "inti_keliling", "inti_sirkularitas", "inti_soliditas",
                                 "inti_eksentrisitas", "inti_extent", "inti_n_lobus", "inti_rasio_lobus_terbesar",
                                 "inti_rasio_sumbu"]}
    luas = sum(p.area for p in props)
    kel = sum(p.perimeter for p in props)
    besar = max(props, key=lambda p: p.area)
    pts = cv2.findNonZero(mask.astype(np.uint8))
    hull = np.zeros(mask.shape, np.uint8)
    cv2.fillPoly(hull, [cv2.convexHull(pts)], 1)
    hull = hull.astype(bool)
    bb = measure.regionprops(hull.astype(np.uint8))[0]
    return {
        "inti_luas": luas,
        "inti_keliling": kel,
        "inti_sirkularitas": 4 * np.pi * luas / (kel ** 2 + 1e-9),
        "inti_soliditas": luas / (hull.sum() + 1e-9),          # rendah = inti berlobus / berlekuk
        "inti_eksentrisitas": bb.eccentricity,
        "inti_extent": luas / (bb.area_bbox + 1e-9),
        "inti_n_lobus": len(props),
        "inti_rasio_lobus_terbesar": besar.area / luas,
        "inti_rasio_sumbu": bb.axis_minor_length / (bb.axis_major_length + 1e-9),
    }


def _tekstur(gray, mask):
    ys, xs = np.where(mask)
    if len(ys) < 10:
        crop, m = gray, np.ones(gray.shape, bool)
    else:
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        crop, m = gray[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    q = (crop // 8).astype(np.uint8) + 1          # 32 tingkat (1..32); 0 = di luar inti
    q[~m] = 0
    glcm = graycomatrix(q, [1, 3], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=33, symmetric=True)
    glcm[0, :, :, :] = 0; glcm[:, 0, :, :] = 0      # abaikan pasangan yang melibatkan latar
    glcm = glcm.astype(float); glcm /= glcm.sum(axis=(0, 1), keepdims=True) + 1e-12
    out = {f"glcm_{p}": graycoprops(glcm, p).mean() for p in ["contrast", "homogeneity", "energy", "correlation"]}
    lbp = local_binary_pattern(crop, 8, 1, "uniform")
    h, _ = np.histogram(lbp[m], bins=10, range=(0, 10), density=True)
    out.update({f"lbp_{i}": v for i, v in enumerate(h)})
    return out


def ekstrak(rgb, metode="Multi-Otsu"):
    """Mengembalikan (dict fitur, dict tahap). Fitur warna hanya dari inti & cincin
    di sekitarnya (bukan dari latar) untuk mengurangi jalan pintas warna latar."""
    t = P.segmentasi_inti(rgb, metode)
    inti = t["mask"]
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * CINCIN_PX + 1, 2 * CINCIN_PX + 1))
    cincin = cv2.dilate(inti.astype(np.uint8), ker).astype(bool) & ~inti
    t["cincin"] = cincin
    gray = cv2.cvtColor(t["rgb_norm"], cv2.COLOR_RGB2GRAY)
    f = {}
    f.update(_bentuk(inti))
    f.update(_stat_warna(t["rgb_norm"], inti, "inti"))
    f.update(_stat_warna(t["rgb_norm"], cincin, "cincin"))
    f.update(_tekstur(gray, inti))
    f["rasio_luas_inti_cincin"] = inti.sum() / (cincin.sum() + 1e-9)
    return f, t
