"""Kanonik ön işlemeli, ışık/ölçek dayanıklı Renk, Şekil ve Doku öznitelik çıkarımı."""

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from skimage.feature import graycoprops, local_binary_pattern

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from utils import PROJECT_ROOT, imread_unicode, list_images

MASKS_DIR = PROJECT_ROOT / "data" / "03_masks"
SEGMENTED_DIR = PROJECT_ROOT / "data" / "04_segmented"
RESULTS_DIR = PROJECT_ROOT / "results"
FEATURES_CSV = RESULTS_DIR / "features.csv"

CANONICAL_SIZE = 256
CANONICAL_PAD_RATIO = 0.08

GLCM_PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]
GLCM_LEVELS = 32
GLCM_OFFSETS = [
    # d = 1: 0, 45, 90, 135 derece
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    # d = 2: 0, 45, 90, 135 derece
    (0, 2),
    (-2, 2),
    (-2, 0),
    (-2, -2),
]

# Bitki yaprağı tonlarına odaklı 6'lı Hue kutu sınırları (boş mor/pembe kutu patlamasını önler)
HUE_BIN_EDGES = np.array([0.0, 28.0, 42.0, 54.0, 68.0, 95.0, 180.0], dtype=np.float64)
SAT_BIN_EDGES = np.linspace(0.0, 256.0, 7, dtype=np.float64)

N_FOURIER_HARMONICS = 16
FOURIER_INDICES = [2, 3, 4, 5, 6, 7, 8, 9, -1, -2, -3, -4, -5, -6, -7, -8]
CONTOUR_RESAMPLE_N = 128


def canonicalize_leaf(
    segmented_bgr: np.ndarray,
    mask: np.ndarray,
    size: int = CANONICAL_SIZE,
    pad_ratio: float = CANONICAL_PAD_RATIO,
    bg_color: Tuple[int, int, int] = (0, 0, 0),
) -> Tuple[np.ndarray, np.ndarray]:
    """Yaprağı kendi kontur kutusundan kırpıp en-boy oranını koruyarak size x size tuvale ortalar.

    Hem eğitim hem tahmin aşamasında birebir aynı ölçeklendirme uygulanır;
    kamera zoom ve çözünürlük farklarını ortadan kaldırır.
    """
    mask_bin = ((mask > 127).astype(np.uint8)) * 255
    contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    canvas_bgr = np.full((size, size, 3), bg_color, dtype=np.uint8)
    canvas_mask = np.zeros((size, size), dtype=np.uint8)

    if not contours:
        return canvas_bgr, canvas_mask

    cnt = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(cnt)
    if w <= 1 or h <= 1:
        return canvas_bgr, canvas_mask

    crop_bgr = segmented_bgr[y : y + h, x : x + w]
    crop_mask = mask_bin[y : y + h, x : x + w]

    inner = max(8, int(round(size * (1.0 - 2.0 * pad_ratio))))
    scale = inner / float(max(w, h))
    new_w = max(1, min(inner, int(round(w * scale))))
    new_h = max(1, min(inner, int(round(h * scale))))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized_bgr = cv2.resize(crop_bgr, (new_w, new_h), interpolation=interp)
    resized_mask = cv2.resize(crop_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    resized_mask = ((resized_mask > 127).astype(np.uint8)) * 255

    x_off = (size - new_w) // 2
    y_off = (size - new_h) // 2

    canvas_mask[y_off : y_off + new_h, x_off : x_off + new_w] = resized_mask
    fg_bool = resized_mask > 0
    roi_dst = canvas_bgr[y_off : y_off + new_h, x_off : x_off + new_w]
    roi_dst[fg_bool] = resized_bgr[fg_bool]
    canvas_bgr[y_off : y_off + new_h, x_off : x_off + new_w] = roi_dst

    return canvas_bgr, canvas_mask


def normalize_leaf_illumination(
    canonical_bgr: np.ndarray, canonical_mask: np.ndarray
) -> np.ndarray:
    """Maske içi piksellere hafif Gray World beyaz dengesi ve CIE Lab L-kanalı CLAHE uygular."""
    mask_bool = canonical_mask > 0
    if int(np.count_nonzero(mask_bool)) < 16:
        return canonical_bgr.copy()

    # 1) Hafif (sönümlenmiş) Gray World beyaz dengesi: yaprağın yeşil tonunu bozmadan renk kaymasını azaltır
    bgr_f = canonical_bgr.astype(np.float32)
    b_mean = float(np.mean(bgr_f[:, :, 0][mask_bool]))
    g_mean = float(np.mean(bgr_f[:, :, 1][mask_bool]))
    r_mean = float(np.mean(bgr_f[:, :, 2][mask_bool]))
    gray_avg = (b_mean + g_mean + r_mean) / 3.0

    wb = bgr_f.copy()
    for ch_idx, ch_mean in enumerate((b_mean, g_mean, r_mean)):
        if ch_mean > 1.0:
            raw_gain = gray_avg / ch_mean
            damped_gain = float(np.clip(raw_gain ** 0.35, 0.78, 1.28))
            wb[:, :, ch_idx] *= damped_gain
    wb_u8 = np.clip(wb, 0.0, 255.0).astype(np.uint8)

    # 2) CIE Lab L-kanalında maske dışı siyah haleyi önleyerek CLAHE + yumuşak parlaklık hizalama
    lab = cv2.cvtColor(wb_u8, cv2.COLOR_BGR2LAB)
    l_ch = lab[:, :, 0].copy()
    med_l = int(round(float(np.median(l_ch[mask_bool]))))

    l_filled = l_ch.copy()
    l_filled[~mask_bool] = med_l

    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l_filled).astype(np.float32)

    # Ortalama parlaklığı kanonik 138 düzeyine kısmen yaklaştır (gölge/güneş farkını azalt)
    mean_l = float(np.mean(l_clahe[mask_bool]))
    l_shifted = np.clip(l_clahe + 0.65 * (138.0 - mean_l), 0.0, 255.0).astype(np.uint8)

    lab[:, :, 0] = l_shifted
    out_bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    out_bgr[~mask_bool] = 0
    return out_bgr


def preprocess_leaf_canonical(
    segmented_bgr: np.ndarray,
    mask: np.ndarray,
    size: int = CANONICAL_SIZE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Kanonik 256x256 siyah tuval + aydınlatma normalizasyonu çıktısı döndürür.

    Dönüş:
        (canonical_bgr, normalized_bgr, canonical_mask)
    """
    canonical_bgr, canonical_mask = canonicalize_leaf(
        segmented_bgr, mask, size=size, pad_ratio=CANONICAL_PAD_RATIO, bg_color=(0, 0, 0)
    )
    norm_bgr = normalize_leaf_illumination(canonical_bgr, canonical_mask)
    return canonical_bgr, norm_bgr, canonical_mask


def _resample_contour_uniform(cnt: np.ndarray, n_points: int = CONTOUR_RESAMPLE_N) -> np.ndarray:
    """Kapalı konturu yay uzunluğu boyunca eşit aralıklı n_points noktaya örnekler."""
    pts = cnt.reshape(-1, 2).astype(np.float64)
    if len(pts) < 3:
        return np.zeros((n_points, 2), dtype=np.float64)

    closed = np.vstack([pts, pts[0:1]])
    diffs = np.diff(closed, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum_len = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(cum_len[-1])
    if total_len < 1e-8:
        return np.tile(pts[0:1], (n_points, 1))

    target_s = np.linspace(0.0, total_len, n_points, endpoint=False)
    xs = np.interp(target_s, cum_len, closed[:, 0])
    ys = np.interp(target_s, cum_len, closed[:, 1])
    return np.column_stack([xs, ys])


def extract_color_features(norm_bgr: np.ndarray, canonical_mask: np.ndarray) -> Dict[str, float]:
    """H ve S ağırlıklı HSV + CIE Lab a/b renk öznitelikleri (parlaklığa düşük bağımlılık, 21 öznitelik)."""
    mask_bool = canonical_mask > 0
    feats: Dict[str, float] = {
        "color_h_mean": 0.0,
        "color_h_std": 0.0,
        "color_s_mean": 0.0,
        "color_s_std": 0.0,
        "color_v_std": 0.0,
        "color_lab_a_mean": 0.0,
        "color_lab_a_std": 0.0,
        "color_lab_b_mean": 0.0,
        "color_lab_b_std": 0.0,
    }
    for b in range(len(HUE_BIN_EDGES) - 1):
        feats[f"color_h_hist_{b}"] = 0.0
    for b in range(len(SAT_BIN_EDGES) - 1):
        feats[f"color_s_hist_{b}"] = 0.0

    if not np.any(mask_bool):
        return feats

    hsv = cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2LAB)

    h_vals = hsv[:, :, 0][mask_bool].astype(np.float64)
    s_vals = hsv[:, :, 1][mask_bool].astype(np.float64)
    v_vals = hsv[:, :, 2][mask_bool].astype(np.float64)
    a_vals = lab[:, :, 1][mask_bool].astype(np.float64)
    b_vals = lab[:, :, 2][mask_bool].astype(np.float64)

    # Dairesel Hue istatistikleri (0-180 aralığında 0/179 sarmalanmasına dayanıklı)
    h_rad = h_vals * (2.0 * np.pi / 180.0)
    mean_sin = float(np.mean(np.sin(h_rad)))
    mean_cos = float(np.mean(np.cos(h_rad)))
    circ_angle = np.arctan2(mean_sin, mean_cos)
    if circ_angle < 0:
        circ_angle += 2.0 * np.pi
    feats["color_h_mean"] = float(circ_angle * (180.0 / (2.0 * np.pi)))
    r_len = float(np.clip(np.hypot(mean_sin, mean_cos), 1e-8, 1.0))
    feats["color_h_std"] = float(np.sqrt(max(0.0, -2.0 * np.log(r_len))) * (180.0 / (2.0 * np.pi)))

    feats["color_s_mean"] = float(np.mean(s_vals))
    feats["color_s_std"] = float(np.std(s_vals))
    # Parlaklık (V) için yalnızca iç kontrast (std) alınır; ham parlaklık seviyesi kullanılmaz
    feats["color_v_std"] = float(np.std(v_vals))

    feats["color_lab_a_mean"] = float(np.mean(a_vals))
    feats["color_lab_a_std"] = float(np.std(a_vals))
    feats["color_lab_b_mean"] = float(np.mean(b_vals))
    feats["color_lab_b_std"] = float(np.std(b_vals))

    h_hist, _ = np.histogram(h_vals, bins=HUE_BIN_EDGES)
    h_hist = h_hist.astype(np.float64)
    if h_hist.sum() > 0:
        h_hist /= h_hist.sum()
    for b in range(len(h_hist)):
        feats[f"color_h_hist_{b}"] = float(h_hist[b])

    s_hist, _ = np.histogram(s_vals, bins=SAT_BIN_EDGES)
    s_hist = s_hist.astype(np.float64)
    if s_hist.sum() > 0:
        s_hist /= s_hist.sum()
    for b in range(len(s_hist)):
        feats[f"color_s_hist_{b}"] = float(s_hist[b])

    return feats


def extract_shape_features(canonical_mask: np.ndarray) -> Dict[str, float]:
    """Işıktan %100 bağımsız Şekil öznitelikleri (35 öznitelik):
    - Morfolojik oranlar (4)
    - Logaritmik Hu momentleri (7)
    - Fourier tanımlayıcıları (16 ölçek/döndürme bağımsız harmonik genlik)
    - Radyal kontur mesafe profili (4: std, min/max oranı, çarpıklık, tepe sayısı)
    - Dışbükeylik kusurları özeti (4: sayı, max derinlik, ortalama derinlik, toplam derinlik)
    """
    mask_u8 = ((canonical_mask > 127).astype(np.uint8)) * 255
    contours_simple, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours_dense, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    feats: Dict[str, float] = {
        "shape_aspect_ratio": 1.0,
        "shape_circularity": 0.0,
        "shape_solidity": 0.0,
        "shape_extent": 0.0,
    }
    for i in range(7):
        feats[f"shape_hu_{i}"] = 0.0
    for i in range(N_FOURIER_HARMONICS):
        feats[f"shape_fd_{i}"] = 0.0
    feats["shape_radial_std"] = 0.0
    feats["shape_radial_min_max_ratio"] = 0.0
    feats["shape_radial_skew"] = 0.0
    feats["shape_radial_peaks"] = 0.0
    feats["shape_defect_count"] = 0.0
    feats["shape_defect_max_depth"] = 0.0
    feats["shape_defect_mean_depth"] = 0.0
    feats["shape_defect_depth_sum"] = 0.0

    if not contours_simple or not contours_dense:
        return feats

    cnt = max(contours_simple, key=cv2.contourArea)
    cnt_dense = max(contours_dense, key=cv2.contourArea)
    area = float(cv2.contourArea(cnt))
    if area < 25.0:
        return feats

    perimeter = float(cv2.arcLength(cnt, True))

    # 1) Morfolojik oranlar (4)
    (_, (rw, rh), _) = cv2.minAreaRect(cnt)
    min_side = min(rw, rh)
    max_side = max(rw, rh)
    feats["shape_aspect_ratio"] = float(max_side / (min_side + 1e-8)) if max_side > 0 else 1.0
    feats["shape_circularity"] = (
        float(4.0 * np.pi * area / (perimeter * perimeter + 1e-8)) if perimeter > 0 else 0.0
    )

    hull = cv2.convexHull(cnt)
    hull_area = float(cv2.contourArea(hull))
    feats["shape_solidity"] = float(area / (hull_area + 1e-8)) if hull_area > 0 else 0.0

    rect_area = float(rw * rh)
    feats["shape_extent"] = float(area / (rect_area + 1e-8)) if rect_area > 0 else 0.0

    # 2) 7 adet logaritmik Hu Momenti
    moments = cv2.moments(cnt)
    hu = cv2.HuMoments(moments).ravel()
    hu_log = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)
    for i in range(7):
        feats[f"shape_hu_{i}"] = float(hu_log[i])

    # Eşit yay uzunluklu kontur örneklemesi (Fourier + Radyal profil için ortak)
    resampled = _resample_contour_uniform(cnt_dense, n_points=CONTOUR_RESAMPLE_N)
    if moments["m00"] > 0:
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
    else:
        cx = float(np.mean(resampled[:, 0]))
        cy = float(np.mean(resampled[:, 1]))

    # 3) Fourier Tanımlayıcıları (16 ölçek, döndürme ve yönelimden bağımsız harmonik genlik)
    z = (resampled[:, 0] - cx) + 1j * (resampled[:, 1] - cy)
    fft_vals = np.fft.fft(z)
    if np.abs(fft_vals[-1]) > np.abs(fft_vals[1]):
        z = z[::-1]
        fft_vals = np.fft.fft(z)
    f1 = float(np.abs(fft_vals[1])) + 1e-8
    for idx_out, freq_k in enumerate(FOURIER_INDICES):
        feats[f"shape_fd_{idx_out}"] = float(np.abs(fft_vals[freq_k]) / f1)

    # 4) Radyal Kontur Mesafe Profili (4)
    radii = np.hypot(resampled[:, 0] - cx, resampled[:, 1] - cy)
    r_mean = float(np.mean(radii))
    if r_mean > 1e-6:
        r_norm = radii / r_mean
        r_std = float(np.std(r_norm))
        r_min = float(np.min(r_norm))
        r_max = float(np.max(r_norm))
        feats["shape_radial_std"] = r_std
        feats["shape_radial_min_max_ratio"] = float(r_min / (r_max + 1e-8))
        if r_std > 1e-6:
            feats["shape_radial_skew"] = float(np.mean(((r_norm - 1.0) / r_std) ** 3))
        else:
            feats["shape_radial_skew"] = 0.0

        # Dairesel yumuşatma ve baskın tepe (lob/uç) sayısı
        pad = 12
        r_wrap = np.pad(r_norm, pad_width=pad, mode="wrap")
        kernel_x = np.arange(-6, 7, dtype=np.float64)
        gauss_k = np.exp(-0.5 * (kernel_x / 2.0) ** 2)
        gauss_k /= gauss_k.sum()
        r_smooth = np.convolve(r_wrap, gauss_k, mode="same")[pad:-pad]

        # 3 kopya birleştirip yalnızca orta periyottaki tepeleri say (dairesel sınır güvenliği)
        n_pts = len(r_smooth)
        tiled = np.tile(r_smooth, 3)
        peaks, _ = find_peaks(tiled, prominence=0.065, distance=6)
        valid_peaks = [p for p in peaks if n_pts <= p < 2 * n_pts]
        feats["shape_radial_peaks"] = float(len(valid_peaks))

    # 5) Dışbükeylik Kusurları (Convexity Defects) özeti (4)
    eq_radius = float(np.sqrt(area / np.pi)) + 1e-8
    defects = None
    for candidate_cnt in (
        cnt,
        cv2.approxPolyDP(cnt, max(1.0, 0.0025 * perimeter), True),
    ):
        if len(candidate_cnt) < 4:
            continue
        try:
            hull_idx = cv2.convexHull(candidate_cnt, returnPoints=False)
            if hull_idx is not None and len(hull_idx) >= 3:
                defects = cv2.convexityDefects(candidate_cnt, hull_idx)
                break
        except cv2.error:
            defects = None

    if defects is not None and len(defects) > 0:
        defects_2d = np.asarray(defects).reshape(-1, 4)
        norm_depths = (defects_2d[:, 3].astype(np.float64) / 256.0) / eq_radius
        sig_depths = norm_depths[norm_depths > 0.05]
        if len(sig_depths) > 0:
            feats["shape_defect_count"] = float(len(sig_depths))
            feats["shape_defect_max_depth"] = float(np.max(sig_depths))
            feats["shape_defect_mean_depth"] = float(np.mean(sig_depths))
            feats["shape_defect_depth_sum"] = float(np.sum(sig_depths))

    return feats


def _compute_masked_glcm(quantized: np.ndarray, mask_bool: np.ndarray) -> np.ndarray:
    """Yalnızca her iki ucu da maske içinde kalan piksel çiftlerinden 32 seviyeli simetrik GLCM hesaplar."""
    h, w = quantized.shape
    n_offsets = len(GLCM_OFFSETS)
    glcm = np.zeros((GLCM_LEVELS, GLCM_LEVELS, 1, n_offsets), dtype=np.float64)

    for idx, (dy, dx) in enumerate(GLCM_OFFSETS):
        y1_s = max(0, -dy)
        y1_e = min(h, h - dy)
        x1_s = max(0, -dx)
        x1_e = min(w, w - dx)

        y2_s = y1_s + dy
        y2_e = y1_e + dy
        x2_s = x1_s + dx
        x2_e = x1_e + dx

        if y1_e <= y1_s or x1_e <= x1_s:
            continue

        valid = mask_bool[y1_s:y1_e, x1_s:x1_e] & mask_bool[y2_s:y2_e, x2_s:x2_e]
        if not np.any(valid):
            continue

        q1 = quantized[y1_s:y1_e, x1_s:x1_e][valid].astype(np.int32)
        q2 = quantized[y2_s:y2_e, x2_s:x2_e][valid].astype(np.int32)
        counts = np.bincount(q1 * GLCM_LEVELS + q2, minlength=GLCM_LEVELS * GLCM_LEVELS)
        mat = counts.reshape(GLCM_LEVELS, GLCM_LEVELS).astype(np.float64)
        mat = mat + mat.T
        total = float(mat.sum())
        if total > 0:
            mat /= total
        glcm[:, :, 0, idx] = mat

    return glcm


def extract_texture_features(norm_bgr: np.ndarray, canonical_mask: np.ndarray) -> Dict[str, float]:
    """256x256 kanonik görüntü üzerinde maskeli 32 seviyeli GLCM (5) + çok ölçekli LBP R=1,2 (20) = 25 öznitelik."""
    gray = cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2GRAY)
    mask_u8 = ((canonical_mask > 127).astype(np.uint8)) * 255
    mask_bool = mask_u8 > 0

    feats: Dict[str, float] = {}
    for prop in GLCM_PROPS:
        feats[f"texture_glcm_{prop}"] = 0.0
    for b in range(10):
        feats[f"texture_lbp_r1_{b}"] = 0.0
    for b in range(10):
        feats[f"texture_lbp_r2_{b}"] = 0.0

    if int(np.count_nonzero(mask_bool)) < 25:
        return feats

    # 1) Maske dışı siyah piksellerden arındırılmış 32 seviyeli GLCM
    quantized = np.clip(gray // 8, 0, GLCM_LEVELS - 1).astype(np.uint8)
    glcm = _compute_masked_glcm(quantized, mask_bool)
    if float(glcm.sum()) > 0:
        for prop in GLCM_PROPS:
            vals = graycoprops(glcm, prop)
            feats[f"texture_glcm_{prop}"] = float(np.mean(vals))

    # 2) Çok ölçekli Uniform LBP (R=1 ve R=2) — sınır geçiş etkisini azaltmak için iç çekirdek maske
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    inner_mask = cv2.erode(mask_u8, k3, iterations=1) > 0
    lbp_mask = inner_mask if int(np.count_nonzero(inner_mask)) >= 50 else mask_bool

    for radius, tag in ((1, "r1"), (2, "r2")):
        lbp = local_binary_pattern(gray, P=8, R=radius, method="uniform")
        lbp_vals = lbp[lbp_mask]
        hist, _ = np.histogram(lbp_vals, bins=np.arange(0, 11), range=(0, 10))
        hist = hist.astype(np.float64)
        hist_sum = float(hist.sum())
        if hist_sum > 0:
            hist /= hist_sum
        for b in range(10):
            feats[f"texture_lbp_{tag}_{b}"] = float(hist[b])

    return feats


def extract_all_features(segmented_bgr: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    """Kanonik ön işleme sonrası Renk (21) + Şekil (35) + Doku (25) = 81 öznitelik döndürür."""
    _, norm_bgr, canonical_mask = preprocess_leaf_canonical(
        segmented_bgr, mask, size=CANONICAL_SIZE
    )
    features: Dict[str, float] = {}
    features.update(extract_color_features(norm_bgr, canonical_mask))
    features.update(extract_shape_features(canonical_mask))
    features.update(extract_texture_features(norm_bgr, canonical_mask))
    return features


def main() -> None:
    class_dirs = sorted([d for d in SEGMENTED_DIR.iterdir() if d.is_dir()])
    if not class_dirs:
        raise FileNotFoundError(f"Segmente görsel klasörleri bulunamadı: {SEGMENTED_DIR}")

    rows: List[Dict[str, object]] = []
    for cls_dir in class_dirs:
        cls_name = cls_dir.name
        seg_files = list_images(cls_dir)
        for seg_path in seg_files:
            mask_path = MASKS_DIR / cls_name / seg_path.name
            if not mask_path.exists():
                raise FileNotFoundError(f"Eşleşen maske bulunamadı: {mask_path}")

            seg_bgr = imread_unicode(seg_path, cv2.IMREAD_COLOR)
            mask = imread_unicode(mask_path, cv2.IMREAD_GRAYSCALE)

            feat_dict = extract_all_features(seg_bgr, mask)
            row: Dict[str, object] = {"filename": f"{cls_name}/{seg_path.name}"}
            row.update(feat_dict)
            row["label"] = cls_name
            rows.append(row)

    df = pd.DataFrame(rows)
    feature_cols = [c for c in df.columns if c not in ("filename", "label")]

    numeric_vals = df[feature_cols].to_numpy(dtype=np.float64)
    n_nan = int(np.isnan(numeric_vals).sum())
    n_inf = int(np.isinf(numeric_vals).sum())
    if n_nan > 0 or n_inf > 0:
        raise ValueError(
            f"Öznitelik tablosunda geçersiz değer tespit edildi: NaN={n_nan}, Inf={n_inf}"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(FEATURES_CSV, index=False, encoding="utf-8")

    n_color = sum(c.startswith("color_") for c in feature_cols)
    n_shape = sum(c.startswith("shape_") for c in feature_cols)
    n_texture = sum(c.startswith("texture_") for c in feature_cols)
    print(f"[OK] Öznitelikler kaydedildi: {FEATURES_CSV}")
    print(
        f"     Örnek sayısı: {len(df)} | Öznitelik sayısı: {len(feature_cols)} "
        f"(Renk={n_color}, Şekil={n_shape}, Doku={n_texture})"
    )
    print("     NaN sayısı: 0 | Inf sayısı: 0 (Doğrulandı)")


if __name__ == "__main__":
    main()
