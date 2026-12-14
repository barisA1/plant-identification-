"""Düz ve karmaşık arka planlı yaprak görselleri için otomatik segmentasyon modülü."""

import math
import sys
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from apply_threshold import load_saved_segmentation_method, segment_leaf
from utils import resize_max


def is_plain_background(
    img: np.ndarray, border_ratio: float = 0.05, std_threshold: float = 18.0
) -> bool:
    """Görüntünün 4 kenar şeridindeki standart sapmaya göre arka planın düz olup olmadığını belirler."""
    resized = resize_max(img, max_dim=450)
    h, w = resized.shape[:2]
    b = max(5, int(round(min(h, w) * border_ratio)))
    b = min(b, max(1, min(h, w) // 4))

    top = resized[:b, :].reshape(-1, resized.shape[2] if resized.ndim == 3 else 1)
    bottom = resized[-b:, :].reshape(-1, resized.shape[2] if resized.ndim == 3 else 1)
    left = resized[b:-b, :b].reshape(-1, resized.shape[2] if resized.ndim == 3 else 1)
    right = resized[b:-b, -b:].reshape(-1, resized.shape[2] if resized.ndim == 3 else 1)

    border_pixels = np.vstack([top, bottom, left, right]).astype(np.float32)
    channel_stds = np.std(border_pixels, axis=0)
    mean_std = float(np.mean(channel_stds))
    return mean_std < std_threshold


def _select_main_leaf_contour(
    binary_mask: np.ndarray,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Konturlar arasından (alan × görüntü merkezine yakınlık) skoru en yüksek olanı seçer."""
    h, w = binary_mask.shape[:2]
    contours, _ = cv2.findContours(
        binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    clean = np.zeros_like(binary_mask)
    if not contours:
        return clean, None

    cx_img, cy_img = w / 2.0, h / 2.0
    max_dist = math.hypot(cx_img, cy_img) + 1e-8

    best_contour: Optional[np.ndarray] = None
    best_score = -1.0

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < 25.0:
            continue

        moments = cv2.moments(cnt)
        if moments["m00"] > 0:
            cx = moments["m10"] / moments["m00"]
            cy = moments["m01"] / moments["m00"]
        else:
            x, y, bw, bh = cv2.boundingRect(cnt)
            cx = x + bw / 2.0
            cy = y + bh / 2.0

        norm_dist = math.hypot(cx - cx_img, cy - cy_img) / max_dist
        center_proximity = max(0.05, 1.0 - norm_dist)
        score = area * center_proximity

        if score > best_score:
            best_score = score
            best_contour = cnt

    if best_contour is None:
        best_contour = max(contours, key=cv2.contourArea)

    cv2.drawContours(clean, [best_contour], -1, 255, thickness=cv2.FILLED)
    return clean, best_contour


def _clean_morphology(raw_mask: np.ndarray) -> np.ndarray:
    """Morfolojik kapama (MORPH_CLOSE) ve açma (MORPH_OPEN) ile maskeyi temizler."""
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    closed = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, k_close, iterations=1)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, k_open, iterations=1)
    return opened


def segment_complex_background(
    img: np.ndarray, roi: Optional[Tuple[int, int, int, int]] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Karmaşık arka planlı yaprak görsellerini ExG + HSV + GrabCut ile segmente eder."""
    # a) 450px'e ölçekle ve hafif Gaussian Blur uygula (kenar taşmasını önlemek için 3x3)
    resized = resize_max(img, max_dim=450)
    blurred = cv2.GaussianBlur(resized, (3, 3), 0)
    h, w = blurred.shape[:2]

    gc_mask = np.zeros((h, w), dtype=np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    use_rect_roi = False
    rect: Optional[Tuple[int, int, int, int]] = None
    if roi is not None:
        rx, ry, rw, rh = [int(v) for v in roi]
        rx = max(0, min(rx, w - 2))
        ry = max(0, min(ry, h - 2))
        rw = max(1, min(rw, w - rx))
        rh = max(1, min(rh, h - ry))
        if rw >= 10 and rh >= 10:
            rect = (rx, ry, rw, rh)
            use_rect_roi = True

    if use_rect_roi and rect is not None:
        # b) Kullanıcı ROI kutusu verdiyse doğrudan GC_INIT_WITH_RECT ile GrabCut (5 iterasyon)
        cv2.grabCut(
            blurred, gc_mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT
        )
    else:
        # c) Tam otomatik mod: Excess Green (ExG) + HSV yeşil aralığı + GrabCut maske başlatma
        b_ch, g_ch, r_ch = cv2.split(blurred.astype(np.float32))
        exg = 2.0 * g_ch - r_ch - b_ch

        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        hsv_green = (
            cv2.inRange(
                hsv,
                np.array([22, 30, 25], dtype=np.uint8),
                np.array([95, 255, 255], dtype=np.uint8),
            )
            > 0
        )

        exg_pos = exg > 15.0
        green_candidates = hsv_green & exg_pos
        if int(np.count_nonzero(green_candidates)) < max(50, int(0.005 * h * w)):
            green_candidates = hsv_green | (exg > 20.0)

        # GrabCut maskesini başlat: varsayılan GC_PR_BGD (olası arka plan)
        gc_mask[:] = cv2.GC_PR_BGD

        # Kenar şeritlerini kesin arka plan (GC_BGD) olarak işaretle
        border = max(5, int(round(min(h, w) * 0.04)))
        border = min(border, max(1, min(h, w) // 5))
        border_mask = np.zeros((h, w), dtype=bool)
        border_mask[:border, :] = True
        border_mask[-border:, :] = True
        border_mask[:, :border] = True
        border_mask[:, -border:] = True

        # Olası ön plan (GC_PR_FGD): kenar dışı yeşil adayları
        pr_fg_mask = green_candidates & (~border_mask)
        gc_mask[pr_fg_mask] = cv2.GC_PR_FGD

        # Merkezdeki güçlü yeşil pikselleri kesin ön plan (GC_FGD) olarak işaretle
        center_mask = np.zeros((h, w), dtype=bool)
        y1, y2 = int(h * 0.12), int(h * 0.88)
        x1, x2 = int(w * 0.12), int(w * 0.88)
        center_mask[y1:y2, x1:x2] = True

        center_green = pr_fg_mask & center_mask
        if np.any(center_green):
            exg_thresh = float(np.percentile(exg[center_green], 55))
            strong_core = (center_green & (exg >= exg_thresh)).astype(np.uint8) * 255
            # Sınır piksellerini GC_PR_FGD'de tutmak için çekirdeği hafifçe aşındır
            k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            eroded_core = cv2.erode(strong_core, k_erode, iterations=1) > 0
            if np.any(eroded_core):
                gc_mask[eroded_core] = cv2.GC_FGD
            else:
                gc_mask[center_green] = cv2.GC_FGD

        # Kenarları kesin arka plan yap
        gc_mask[border_mask] = cv2.GC_BGD

        has_fg = bool(
            np.any((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD))
        )
        has_bg = bool(
            np.any((gc_mask == cv2.GC_BGD) | (gc_mask == cv2.GC_PR_BGD))
        )

        if has_fg and has_bg:
            cv2.grabCut(
                blurred,
                gc_mask,
                None,
                bgd_model,
                fgd_model,
                5,
                cv2.GC_INIT_WITH_MASK,
            )
        else:
            # Güvenli yedek: merkez dikdörtgeni ile GrabCut
            fallback_rect = (
                border,
                border,
                max(10, w - 2 * border),
                max(10, h - 2 * border),
            )
            gc_mask[:] = 0
            cv2.grabCut(
                blurred,
                gc_mask,
                fallback_rect,
                bgd_model,
                fgd_model,
                5,
                cv2.GC_INIT_WITH_RECT,
            )

    raw_mask = np.where(
        (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)

    # d) Morfolojik kapama ve açma ile temizlik
    cleaned = _clean_morphology(raw_mask)

    # e) Alan × görüntü merkezine yakınlık skoru en yüksek konturu ana yaprak olarak seç
    final_mask, main_contour = _select_main_leaf_contour(cleaned)

    # Kenarlarda 1 piksellik arka plan renk sızıntısını önlemek için hafif sınır daraltma
    if final_mask.any():
        k_trim = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        trimmed = cv2.erode(final_mask, k_trim, iterations=1)
        if int(np.count_nonzero(trimmed)) >= max(100, int(0.5 * np.count_nonzero(final_mask))):
            final_mask, main_contour = _select_main_leaf_contour(trimmed)

    segmented = cv2.bitwise_and(resized, resized, mask=final_mask)

    return resized, segmented, final_mask, main_contour


def segment_leaf_auto(
    img: np.ndarray,
    mode: str = "auto",
    roi: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], str]:
    """Mod seçimine göre düz veya karmaşık arka plan segmentasyonu uygular.

    Dönüş:
        (orig, segmented, mask, contour, used_mode)
    """
    mode_norm = mode.strip().lower()
    if mode_norm not in {"auto", "plain", "complex"}:
        raise ValueError(f"Geçersiz segmentasyon modu: {mode}. ('auto', 'plain', 'complex')")

    if mode_norm == "plain":
        used_mode = "plain"
    elif mode_norm == "complex" or roi is not None:
        used_mode = "complex"
    else:
        used_mode = "plain" if is_plain_background(img) else "complex"

    if used_mode == "plain":
        seg_method = load_saved_segmentation_method(default="lab_a_otsu")
        resized, mask, segmented = segment_leaf(img, method=seg_method, max_dim=450)
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        main_contour = max(contours, key=cv2.contourArea) if contours else None
        return resized, segmented, mask, main_contour, "plain"

    resized, segmented, mask, main_contour = segment_complex_background(img, roi=roi)
    return resized, segmented, mask, main_contour, "complex"
