"""Fungsi bersama pipeline klasik (dipakai notebook dan aplikasi demo)."""
import numpy as np
import cv2
from scipy import ndimage as ndi
from skimage import measure, morphology


def baca_rgb(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ---------- Bab 2-4: pra-pemrosesan ----------
REF_LATAR = np.array([215.0, 200.0, 210.0])   # warna latar acuan (RGB)


def normalisasi_latar(rgb, lebar=40):
    """Skala tiap kanal agar median strip tepi (latar + eritrosit) = warna acuan.
    Mengurangi beda pencahayaan/kamera antar sumber (lihat uji jalan pintas)."""
    tepi = np.concatenate([rgb[:lebar].reshape(-1, 3), rgb[-lebar:].reshape(-1, 3),
                           rgb[:, :lebar].reshape(-1, 3), rgb[:, -lebar:].reshape(-1, 3)])
    med = np.median(tepi, axis=0) + 1e-6
    out = rgb.astype(np.float32) * (REF_LATAR / med)
    return np.clip(out, 0, 255).astype(np.uint8)


def kanal_s(rgb):
    """Kanal Saturation (HSV): pemisah inti-latar terbaik pada uji GrTh."""
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1]


def clahe(gray, clip=2.0, tile=8):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(gray)


def praproses(rgb, pakai_norm=True, pakai_clahe=False, median_k=5):
    """Mengembalikan dict tahap: rgb_norm, s, s_enh, s_filt."""
    t = {"rgb": rgb}
    t["rgb_norm"] = normalisasi_latar(rgb) if pakai_norm else rgb
    t["s"] = kanal_s(t["rgb_norm"])
    t["s_enh"] = clahe(t["s"]) if pakai_clahe else t["s"]
    t["s_filt"] = cv2.medianBlur(t["s_enh"], median_k) if median_k else t["s_enh"]
    return t


# ---------- P5, P6, P10: segmentasi ----------
def bersihkan(mask, min_area=300, radius=3):
    """Morfologi (P6): opening -> isi lubang -> buang objek kecil -> simpan
    komponen di sekitar sel tengah (crop Raabin berpusat pada leukosit)."""
    se = morphology.disk(radius).astype(bool)
    m = ndi.binary_opening(mask, structure=se)
    m = ndi.binary_fill_holes(m)
    lab = measure.label(m)
    props = [p for p in measure.regionprops(lab) if p.area >= min_area]
    if not props:
        return np.zeros_like(m)
    h, w = m.shape
    utama = min(props, key=lambda p: np.hypot(p.centroid[0] - h / 2, p.centroid[1] - w / 2))
    r0 = np.array(utama.centroid)
    batas = 0.5 * utama.axis_major_length + 0.15 * min(h, w)
    keep = [p.label for p in props if np.linalg.norm(np.array(p.centroid) - r0) < batas]
    return np.isin(lab, keep)


def seg_otsu(s):
    t, _ = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return s > t


def seg_multiotsu(s, kelas=3):
    """Multi-Otsu: latar / sitoplasma+eritrosit / inti; ambil kelas tertinggi."""
    from skimage.filters import threshold_multiotsu
    t = threshold_multiotsu(s, classes=kelas)
    return s > t[-1]


def seg_kmeans(rgb_norm, k=3, seed=0, n_fit=20000):
    """K-Means pada ruang Lab; klaster dengan saturasi rata-rata tertinggi = inti.
    Pusat klaster dihitung dari sampel piksel (cepat), lalu semua piksel diberi label."""
    lab = cv2.cvtColor(rgb_norm, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    rng = np.random.default_rng(seed)
    sub = lab[rng.choice(len(lab), min(n_fit, len(lab)), replace=False)]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    cv2.setRNGSeed(seed)
    _, _, pusat = cv2.kmeans(sub, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    lbl = np.argmin(((lab[:, None, :] - pusat[None]) ** 2).sum(-1), axis=1).reshape(rgb_norm.shape[:2])
    s = kanal_s(rgb_norm)
    best = max(range(k), key=lambda i: s[lbl == i].mean() if (lbl == i).any() else -1)
    return lbl == best


def seg_canny(s, lo=30, hi=80):
    e = cv2.Canny(s, lo, hi)
    e = cv2.dilate(e, np.ones((3, 3), np.uint8), iterations=2)
    return ndi.binary_fill_holes(e > 0)


METODE = {"Otsu": lambda t: seg_otsu(t["s_filt"]),
          "Multi-Otsu": lambda t: seg_multiotsu(t["s_filt"]),
          "K-Means (k=3)": lambda t: seg_kmeans(t["rgb_norm"], k=3),
          "K-Means (k=4)": lambda t: seg_kmeans(t["rgb_norm"], k=4),
          "Canny": lambda t: seg_canny(t["s_filt"])}


def segmentasi_inti(rgb, metode="Multi-Otsu", **kw):
    t = praproses(rgb, **kw)
    mentah = METODE[metode](t)
    t["mask_mentah"] = mentah
    t["mask"] = bersihkan(mentah)
    return t


def iou_dice(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    inter = (pred & gt).sum(); uni = (pred | gt).sum(); s = pred.sum() + gt.sum()
    return (inter / uni if uni else 1.0), (2 * inter / s if s else 1.0)


def baca_gt(path, kelas):
    """GrTh: 0 latar, ~100 inti, ~255 sitoplasma. Basofil hanya diberi label sel utuh (~255)."""
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    inti = np.abs(g.astype(int) - 100) < 50
    sel = g > 50
    if kelas == "Basophil":
        inti = sel.copy()
    return inti, sel


def fitur_latar(rgb, lebar=40):
    """Statistik warna strip tepi (latar + eritrosit, tanpa leukosit di tengah).
    Dipakai untuk uji jalan pintas: bisakah kelas ditebak dari latar saja?"""
    tepi = np.concatenate([rgb[:lebar].reshape(-1, 3), rgb[-lebar:].reshape(-1, 3),
                           rgb[:, :lebar].reshape(-1, 3), rgb[:, -lebar:].reshape(-1, 3)])
    hsv = cv2.cvtColor(tepi[None], cv2.COLOR_RGB2HSV)[0]
    return np.concatenate([tepi.mean(0), tepi.std(0), hsv.mean(0), hsv.std(0)])
