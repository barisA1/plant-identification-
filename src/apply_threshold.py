"""Tüm etiketli yapraklara segmentasyon uygular, maske/segmente çıktılarını ve ızgara görselini üretir."""

import json
import random
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from threshold_lab import ensure_leaf_is_foreground, is_light_background
from utils import (
    PROJECT_ROOT,
    imread_unicode,
    imwrite_unicode,
    list_images,
    resize_max,
)

LABELED_DIR = PROJECT_ROOT / "data" / "02_labeled"
MASKS_DIR = PROJECT_ROOT / "data" / "03_masks"
SEGMENTED_DIR = PROJECT_ROOT / "data" / "04_segmented"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
SEG_CONFIG_PATH = MODELS_DIR / "segmentation_config.json"


def raw_threshold_gray_otsu(blurred_bgr: np.ndarray) -> np.ndarray:
    """Gri seviye + otomatik arka plan algılamalı Otsu eşiklemesi."""
    gray = cv2.cvtColor(blurred_bgr, cv2.COLOR_BGR2GRAY)
    light_bg = is_light_background(gray)
    flag = (
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        if light_bg
        else cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    _, mask = cv2.threshold(gray, 0, 255, flag)
    return ensure_leaf_is_foreground(mask)


def raw_threshold_lab_a_otsu(blurred_bgr: np.ndarray) -> np.ndarray:
    """CIE Lab a-kanalı + Otsu eşiklemesi."""
    lab = cv2.cvtColor(blurred_bgr, cv2.COLOR_BGR2LAB)
    a_channel = lab[:, :, 1]
    _, mask = cv2.threshold(
        a_channel, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    return ensure_leaf_is_foreground(mask)


def clean_binary_mask(raw_mask: np.ndarray) -> np.ndarray:
    """Morfolojik kapama, açma ve en büyük kontur filtresi ile maskeyi temizler."""
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    closed = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, k_close, iterations=2)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, k_open, iterations=1)

    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clean = np.zeros_like(opened)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(clean, [largest], -1, 255, thickness=cv2.FILLED)
    return clean


def segment_leaf(
    bgr: np.ndarray, method: str = "gray_otsu", max_dim: int = 450
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tek bir yaprak görüntüsünü yeniden boyutlandırır, maskeler ve arka planı temizler."""
    resized = resize_max(bgr, max_dim=max_dim)
    blurred = cv2.GaussianBlur(resized, (5, 5), 0)

    if method == "lab_a_otsu":
        raw_mask = raw_threshold_lab_a_otsu(blurred)
    else:
        raw_mask = raw_threshold_gray_otsu(blurred)

    mask = clean_binary_mask(raw_mask)
    segmented = cv2.bitwise_and(resized, resized, mask=mask)
    return resized, mask, segmented


def evaluate_method_quality(img_paths: List[Path], method: str) -> Dict[str, float]:
    """Verilen thresholding yönteminin doluluk, kenar temizliği ve parçalılık skorunu hesaplar."""
    coherence_scores: List[float] = []
    fill_scores: List[float] = []
    border_clean_scores: List[float] = []
    valid_area_scores: List[float] = []

    for path in img_paths:
        bgr = resize_max(imread_unicode(path), max_dim=450)
        blurred = cv2.GaussianBlur(bgr, (5, 5), 0)
        raw = (
            raw_threshold_lab_a_otsu(blurred)
            if method == "lab_a_otsu"
            else raw_threshold_gray_otsu(blurred)
        )
        clean = clean_binary_mask(raw)

        total_px = float(raw.shape[0] * raw.shape[1])
        raw_fg = float(np.count_nonzero(raw))
        clean_fg = float(np.count_nonzero(clean))

        if clean_fg <= 0:
            coherence_scores.append(0.0)
            fill_scores.append(0.0)
            border_clean_scores.append(0.0)
            valid_area_scores.append(0.0)
            continue

        # 1) Ham maskenin en büyük kontur içinde kalma oranı (gürültüsüzlük)
        overlap = float(np.count_nonzero((raw > 0) & (clean > 0)))
        coherence = overlap / max(raw_fg, 1.0)

        # 2) İç deliksizlik / doluluk tutarlılığı
        fill_consistency = overlap / max(clean_fg, 1.0)

        # 3) Kenarlarda arka plan sızıntısı olmaması
        b = 4
        border_px = np.concatenate(
            [
                clean[:b, :].ravel(),
                clean[-b:, :].ravel(),
                clean[b:-b, :b].ravel(),
                clean[b:-b, -b:].ravel(),
            ]
        )
        border_clean = 1.0 - float(np.mean(border_px > 0))

        # 4) Makul yaprak alan oranı (ne boş ne tüm ekran)
        area_ratio = clean_fg / total_px
        valid_area = 1.0 if 0.03 <= area_ratio <= 0.85 else 0.0

        coherence_scores.append(coherence)
        fill_scores.append(fill_consistency)
        border_clean_scores.append(border_clean)
        valid_area_scores.append(valid_area)

    mean_coherence = float(np.mean(coherence_scores))
    mean_fill = float(np.mean(fill_scores))
    mean_border = float(np.mean(border_clean_scores))
    mean_valid = float(np.mean(valid_area_scores))
    composite = (
        0.35 * mean_coherence
        + 0.35 * mean_fill
        + 0.20 * mean_border
        + 0.10 * mean_valid
    )

    return {
        "coherence": mean_coherence,
        "fill_consistency": mean_fill,
        "border_cleanliness": mean_border,
        "valid_area_ratio": mean_valid,
        "composite_score": composite,
    }


def select_best_threshold_method(class_dirs: List[Path]) -> Tuple[str, Dict[str, Dict[str, float]]]:
    """Her sınıftan örnekler alarak Gri Otsu ile CIE Lab a-kanalı Otsu'yu kıyaslar."""
    rng = random.Random(42)
    sample_paths: List[Path] = []
    for cls_dir in class_dirs:
        imgs = list_images(cls_dir)
        if imgs:
            sample_paths.extend(rng.sample(imgs, min(3, len(imgs))))

    gray_stats = evaluate_method_quality(sample_paths, "gray_otsu")
    lab_stats = evaluate_method_quality(sample_paths, "lab_a_otsu")

    print("\n[INFO] Eşikleme Yöntemi Kalite Karşılaştırması (30 örnek üzerinde):")
    for name, stats in [("gray_otsu", gray_stats), ("lab_a_otsu", lab_stats)]:
        print(
            f"  - {name:10s} | bütünlük={stats['coherence']:.4f}, "
            f"doluluk={stats['fill_consistency']:.4f}, "
            f"kenar_temiz={stats['border_cleanliness']:.4f}, "
            f"toplam_skor={stats['composite_score']:.4f}"
        )

    best_method = (
        "gray_otsu"
        if gray_stats["composite_score"] >= lab_stats["composite_score"]
        else "lab_a_otsu"
    )
    print(f"[OK] Seçilen segmentasyon yöntemi: {best_method}\n")
    return best_method, {"gray_otsu": gray_stats, "lab_a_otsu": lab_stats}


def plot_segmentation_grid(
    records: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]],
    save_path: Path,
    method_name: str,
) -> None:
    """Farklı sınıflardan 6 örneğin Orijinal | Maske | Segmente Yaprak ızgarasını kaydeder."""
    n_rows = len(records)
    fig, axes = plt.subplots(n_rows, 3, figsize=(11, 2.7 * n_rows), dpi=200)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = ["Orijinal Yaprak", "İkili Maske", "Segmente Yaprak"]
    for col_idx, title in enumerate(col_titles):
        axes[0, col_idx].set_title(title, fontsize=12, fontweight="bold", pad=10)

    for row_idx, (cls_name, orig_bgr, mask, seg_bgr) in enumerate(records):
        orig_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)
        seg_rgb = cv2.cvtColor(seg_bgr, cv2.COLOR_BGR2RGB)

        axes[row_idx, 0].imshow(orig_rgb)
        axes[row_idx, 0].set_ylabel(
            cls_name.replace("_", "\n"),
            fontsize=10,
            fontweight="bold",
            rotation=0,
            labelpad=48,
            va="center",
        )
        axes[row_idx, 1].imshow(mask, cmap="gray", vmin=0, vmax=255)
        axes[row_idx, 2].imshow(seg_rgb)

        for col_idx in range(3):
            axes[row_idx, col_idx].set_xticks([])
            axes[row_idx, col_idx].set_yticks([])

    fig.suptitle(
        f"Segmentasyon Sonuçları Örnek Izgarası (Yöntem: {method_name})",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Segmentasyon ızgara görseli kaydedildi: {save_path}")


def clear_dir(directory: Path) -> None:
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)


def load_saved_segmentation_method(default: str = "gray_otsu") -> str:
    """Kaydedilmiş segmentasyon yapılandırmasından yöntemi okur."""
    if SEG_CONFIG_PATH.exists():
        try:
            data = json.loads(SEG_CONFIG_PATH.read_text(encoding="utf-8"))
            return str(data.get("method", default))
        except Exception:
            return default
    return default


def main() -> None:
    class_dirs = sorted([d for d in LABELED_DIR.iterdir() if d.is_dir()])
    if not class_dirs:
        raise FileNotFoundError(f"Sınıf klasörleri bulunamadı: {LABELED_DIR}")

    best_method, eval_stats = select_best_threshold_method(class_dirs)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    SEG_CONFIG_PATH.write_text(
        json.dumps(
            {
                "method": best_method,
                "max_dim": 450,
                "evaluation": eval_stats,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    clear_dir(MASKS_DIR)
    clear_dir(SEGMENTED_DIR)

    rng = random.Random(42)
    grid_candidates_by_class: Dict[str, List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]]] = {}
    total_processed = 0

    for cls_dir in class_dirs:
        cls_name = cls_dir.name
        imgs = list_images(cls_dir)
        mask_cls_dir = MASKS_DIR / cls_name
        seg_cls_dir = SEGMENTED_DIR / cls_name
        mask_cls_dir.mkdir(parents=True, exist_ok=True)
        seg_cls_dir.mkdir(parents=True, exist_ok=True)

        chosen_idx = rng.randrange(len(imgs)) if imgs else -1
        for idx, img_path in enumerate(imgs):
            bgr = imread_unicode(img_path)
            resized, mask, segmented = segment_leaf(bgr, method=best_method, max_dim=450)

            out_name = f"{img_path.stem}.png"
            imwrite_unicode(mask_cls_dir / out_name, mask)
            imwrite_unicode(seg_cls_dir / out_name, segmented)
            total_processed += 1

            if idx == chosen_idx:
                grid_candidates_by_class[cls_name] = [(cls_name, resized, mask, segmented)]

    print(f"[OK] Toplam {total_processed} görsel segmente edildi.")
    print(f"     Maskeler  -> {MASKS_DIR}")
    print(f"     Segmente  -> {SEGMENTED_DIR}")

    # Farklı sınıflardan 6 rastgele örnek seç
    available_classes = sorted(grid_candidates_by_class.keys())
    selected_classes = rng.sample(available_classes, min(6, len(available_classes)))
    grid_records = [grid_candidates_by_class[c][0] for c in selected_classes]
    plot_segmentation_grid(grid_records, RESULTS_DIR / "segmentation_grid.png", best_method)


if __name__ == "__main__":
    main()
