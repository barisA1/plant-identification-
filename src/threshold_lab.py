"""4 farklı eşikleme (thresholding) yöntemini örnek yaprak üzerinde karşılaştırır."""

import sys
from pathlib import Path
from typing import Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from utils import PROJECT_ROOT, imread_unicode, list_images, resize_max

LABELED_DIR = PROJECT_ROOT / "data" / "02_labeled"
RESULTS_DIR = PROJECT_ROOT / "results"


def is_light_background(gray: np.ndarray, border: int = 8) -> bool:
    """Görüntü kenar piksellerinin ortalama parlaklığından açık/koyu arka planı algılar."""
    h, w = gray.shape[:2]
    b = max(1, min(border, h // 10, w // 10))
    border_pixels = np.concatenate(
        [
            gray[:b, :].ravel(),
            gray[-b:, :].ravel(),
            gray[b:-b, :b].ravel(),
            gray[b:-b, -b:].ravel(),
        ]
    )
    return float(np.mean(border_pixels)) > 127.0


def ensure_leaf_is_foreground(mask: np.ndarray, border: int = 8) -> np.ndarray:
    """Kenar piksellerinin çoğu beyazsa maskeyi ters çevirerek yaprağı ön plan (255) yapar."""
    h, w = mask.shape[:2]
    b = max(1, min(border, h // 10, w // 10))
    border_pixels = np.concatenate(
        [
            mask[:b, :].ravel(),
            mask[-b:, :].ravel(),
            mask[b:-b, :b].ravel(),
            mask[b:-b, -b:].ravel(),
        ]
    )
    if float(np.mean(border_pixels > 0)) > 0.5:
        return cv2.bitwise_not(mask)
    return mask


def compute_threshold_methods(
    bgr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Örnek görüntü üzerinde 4 eşikleme yöntemini uygular."""
    blurred_bgr = cv2.GaussianBlur(bgr, (5, 5), 0)
    gray = cv2.cvtColor(blurred_bgr, cv2.COLOR_BGR2GRAY)
    light_bg = is_light_background(gray)

    # 1) Global Sabit Thresholding (T=180)
    thresh_flag_fixed = cv2.THRESH_BINARY_INV if light_bg else cv2.THRESH_BINARY
    _, mask_fixed = cv2.threshold(gray, 180, 255, thresh_flag_fixed)

    # 2) Otsu Otomatik Thresholding (açık/koyu arka plan otomatik algılamalı)
    thresh_flag_otsu = (
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        if light_bg
        else cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    otsu_val, mask_otsu = cv2.threshold(gray, 0, 255, thresh_flag_otsu)

    # 3) Adaptive Gaussian Thresholding (blockSize=31, C=7)
    adapt_flag = cv2.THRESH_BINARY_INV if light_bg else cv2.THRESH_BINARY
    mask_adaptive = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        adapt_flag,
        blockSize=31,
        C=7,
    )

    # 4) CIE Lab a-kanalı + Otsu Thresholding
    lab = cv2.cvtColor(blurred_bgr, cv2.COLOR_BGR2LAB)
    a_channel = lab[:, :, 1]
    lab_otsu_val, mask_lab = cv2.threshold(
        a_channel, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    mask_lab = ensure_leaf_is_foreground(mask_lab)

    return mask_fixed, mask_otsu, mask_adaptive, mask_lab, float(otsu_val), float(lab_otsu_val)


def pick_sample_image() -> Path:
    """Karşılaştırma için görsel olarak belirgin bir örnek yaprak seçer."""
    preferred_classes = ["japanese_maple", "ginkgo", "chinese_tulip_tree", "chinese_redbud"]
    for cls_name in preferred_classes:
        cls_dir = LABELED_DIR / cls_name
        if cls_dir.exists():
            imgs = list_images(cls_dir)
            if imgs:
                return imgs[len(imgs) // 2]

    all_imgs = list_images(LABELED_DIR, recursive=True)
    if not all_imgs:
        raise FileNotFoundError(f"Hiç etiketli görsel bulunamadı: {LABELED_DIR}")
    return all_imgs[0]


def main() -> None:
    sample_path = pick_sample_image()
    print(f"[INFO] Örnek görsel seçildi: {sample_path}")

    bgr = resize_max(imread_unicode(sample_path), max_dim=450)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    mask_fixed, mask_otsu, mask_adaptive, mask_lab, otsu_t, lab_t = compute_threshold_methods(bgr)

    fig, axes = plt.subplots(1, 5, figsize=(20, 4.3), dpi=200)
    panels = [
        (rgb, f"Orijinal\n({sample_path.parent.name})", None),
        (mask_fixed, "1) Global Sabit\n(T = 180)", "gray"),
        (mask_otsu, f"2) Otsu Otomatik\n(Gri, T = {otsu_t:.0f})", "gray"),
        (mask_adaptive, "3) Adaptive Gaussian\n(blockSize=31, C=7)", "gray"),
        (mask_lab, f"4) CIE Lab a-Kanalı\n+ Otsu (T = {lab_t:.0f})", "gray"),
    ]

    for ax, (img_data, title, cmap) in zip(axes, panels):
        if cmap:
            ax.imshow(img_data, cmap=cmap, vmin=0, vmax=255)
        else:
            ax.imshow(img_data)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.axis("off")

    fig.suptitle(
        "Yaprak Segmentasyonu için Eşikleme (Thresholding) Yöntemleri Karşılaştırması",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()

    save_path = RESULTS_DIR / "threshold_comparison.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Eşikleme karşılaştırma grafiği kaydedildi: {save_path}")


if __name__ == "__main__":
    main()
