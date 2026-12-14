"""Leafsnap veri setinden birebir botanik tür eşleşmeli gerçek yaprak fotoğrafları ekler.

Kesin Etiket Güvenliği Kuralı:
  Yalnızca mevcut 10 Flavia sınıfıyla birebir aynı botanik türe sahip Leafsnap türleri dahil edilir:
    - Acer palmatum        -> japanese_maple
    - Ginkgo biloba        -> ginkgo
    - Magnolia grandiflora -> southern_magnolia
    - Cedrus deodara       -> deodar
  Benzer fakat farklı türler (ör. Cercis canadensis, Liriodendron tulipifera,
  Cedrus atlantica, Cedrus libani) kesinlikle hariç tutulur.
"""

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import kagglehub
import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from advanced_segmentation import segment_leaf_auto
from apply_threshold import load_saved_segmentation_method, segment_leaf
from utils import PROJECT_ROOT, imread_unicode, imwrite_unicode, list_images

LABELED_DIR = PROJECT_ROOT / "data" / "02_labeled"
LABELS_CSV = PROJECT_ROOT / "data" / "labels.csv"
DATASET_SLUG = "xhlulu/leafsnap-dataset"

# Birebir botanik tür eşleşmeleri (Leafsnap species -> proje sınıf adı)
EXACT_BOTANICAL_MAP: Dict[str, str] = {
    "Acer palmatum": "japanese_maple",
    "Ginkgo biloba": "ginkgo",
    "Magnolia grandiflora": "southern_magnolia",
    "Cedrus deodara": "deodar",
}


def _border_touch_ratio(mask: np.ndarray, border: int = 3) -> float:
    b = max(1, border)
    px = np.concatenate(
        [
            mask[:b, :].ravel(),
            mask[-b:, :].ravel(),
            mask[:, :b].ravel(),
            mask[:, -b:].ravel(),
        ]
    )
    return float(np.mean(px > 0))


def _compute_dhash(bgr: np.ndarray, mask: np.ndarray, hash_size: int = 8) -> np.ndarray:
    """Yaprak bölgesinin döndürme-öncesi hızlı 64-bit fark özeti (near-duplicate kontrolü)."""
    ys, xs = np.where(mask > 0)
    if len(ys) < 10:
        crop = bgr
    else:
        crop = bgr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).ravel()


def _is_near_duplicate(h: np.ndarray, existing: List[np.ndarray], max_hamming: int = 6) -> bool:
    for prev in existing:
        if int(np.count_nonzero(h != prev)) <= max_hamming:
            return True
    return False


def _is_elongated_needle(mask: np.ndarray) -> bool:
    """Sedir iğnesi maskesinin gerçekten ince-uzun iğne geometrisinde olduğunu doğrular."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False
    cnt = max(contours, key=cv2.contourArea)
    (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
    short_s = max(min(rw, rh), 1.0)
    long_s = max(rw, rh)
    return (long_s / short_s) >= 5.0


def _extract_needle_mask_blackhat(bgr: np.ndarray) -> Optional[np.ndarray]:
    """Düzensiz kağıt gölgesini yok ederek ince sedir iğnesini (black-hat) temizce çıkarır."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    # Kenarlardaki kamera vinyetini yok say
    h, w = bh.shape
    bh[: int(0.03 * h), :] = 0
    bh[int(0.97 * h) :, :] = 0
    bh[:, : int(0.03 * w)] = 0
    bh[:, int(0.97 * w) :] = 0

    max_v = float(bh.max())
    if max_v < 40.0:
        return None
    thr = max(30.0, max_v * 0.38)
    raw = ((bh >= thr).astype(np.uint8)) * 255
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, k_close, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    total_px = float(h * w)
    best_mask: Optional[np.ndarray] = None
    best_area = 0.0
    for c in contours:
        area = cv2.contourArea(c)
        if area < 80.0:
            continue
        tmp = np.zeros_like(closed)
        cv2.drawContours(tmp, [c], -1, 255, thickness=cv2.FILLED)
        fg_ratio = area / total_px
        if not (0.0005 <= fg_ratio <= 0.05):
            continue
        if _border_touch_ratio(tmp, border=3) > 0.01:
            continue
        if not _is_elongated_needle(tmp):
            continue
        if area > best_area:
            best_area = area
            best_mask = tmp
    return best_mask


def _extract_leaf_mask_lab(crop_bgr: np.ndarray, is_needle: bool) -> Optional[np.ndarray]:
    """Renk skalası kırpılmış Leafsnap lab görüntüsünden temiz yaprak maskesi çıkarır."""
    if is_needle:
        return _extract_needle_mask_blackhat(crop_bgr)

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    candidates: List[np.ndarray] = []

    # 1) Standart Otsu
    _, m_otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    candidates.append(m_otsu)

    # 2) Arka plan medyanına göre uyarlamalı koyuluk eşiği
    bg_med = float(np.percentile(blurred, 85))
    thresh_val = max(30.0, bg_med - 28.0)
    m_med = ((blurred < thresh_val).astype(np.uint8)) * 255
    candidates.append(m_med)

    best_mask: Optional[np.ndarray] = None
    best_score = -1.0
    total_px = float(gray.shape[0] * gray.shape[1])

    for raw in candidates:
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        m = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, k_close, iterations=2)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k_open, iterations=1)

        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        # Kenara değmeyen en büyük konturu seç
        valid_cnts = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < 400.0:
                continue
            tmp = np.zeros_like(m)
            cv2.drawContours(tmp, [c], -1, 255, thickness=cv2.FILLED)
            if _border_touch_ratio(tmp, border=3) > 0.015:
                continue
            valid_cnts.append((area, tmp))

        if not valid_cnts:
            continue

        area, tmp = max(valid_cnts, key=lambda t: t[0])
        fg_ratio = area / total_px
        if not (0.008 <= fg_ratio <= 0.70):
            continue

        # Yaprak içi gerçek koyuluk/doygunluk kontrolü (beyaz gölge parçası olmasın)
        hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
        mean_s = float(hsv[:, :, 1][tmp > 0].mean())
        mean_v = float(hsv[:, :, 2][tmp > 0].mean())
        if mean_v > 185.0 and mean_s < 25.0:
            continue

        score = mean_s + (200.0 - mean_v) * 0.5
        if score > best_score:
            best_score = score
            best_mask = tmp

    return best_mask


def _extract_leaf_mask_field(bgr: np.ndarray, is_needle: bool) -> Optional[np.ndarray]:
    """Leafsnap field (mobil kamera) fotoğrafından temiz yaprak maskesi çıkarır."""
    if is_needle:
        return _extract_needle_mask_blackhat(bgr)

    h, w = bgr.shape[:2]
    # Kenarlardaki parmak / kağıt sınırı riskini azaltmak için %3 dış şeridi yok sayarak aday üret
    candidates: List[np.ndarray] = []

    _, m_gray, _ = segment_leaf(bgr, method="gray_otsu", max_dim=max(h, w))
    if m_gray.shape[:2] != (h, w):
        m_gray = cv2.resize(m_gray, (w, h), interpolation=cv2.INTER_NEAREST)
    candidates.append(m_gray)

    _, m_lab, _ = segment_leaf(bgr, method="lab_a_otsu", max_dim=max(h, w))
    if m_lab.shape[:2] != (h, w):
        m_lab = cv2.resize(m_lab, (w, h), interpolation=cv2.INTER_NEAREST)
    candidates.append(m_lab)

    # Ayrıca karmaşık arka plan GrabCut yedeği
    try:
        orig_c, _, m_gc, _, _ = segment_leaf_auto(bgr, mode="complex")
        if m_gc is not None and m_gc.size > 0:
            m_gc_full = cv2.resize(m_gc, (w, h), interpolation=cv2.INTER_NEAREST)
            candidates.append(((m_gc_full > 127).astype(np.uint8)) * 255)
    except Exception:
        pass

    total_px = float(h * w)
    best_mask: Optional[np.ndarray] = None
    best_score = -1.0

    for m in candidates:
        fg_ratio = float(np.count_nonzero(m > 0)) / total_px
        min_fg = 0.002 if is_needle else 0.025
        if not (min_fg <= fg_ratio <= 0.65):
            continue
        bt = _border_touch_ratio(m, border=4)
        if bt > 0.025:
            continue

        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        mean_s = float(hsv[:, :, 1][m > 0].mean())
        mean_v = float(hsv[:, :, 2][m > 0].mean())
        if mean_s < 28.0 and mean_v > 140.0:
            continue

        # Kenara değmeme + yeşil/koyu yaprak kontrastı puanı
        score = (1.0 - bt * 10.0) * 100.0 + mean_s * 0.6 + (180.0 - mean_v) * 0.3
        if score > best_score:
            best_score = score
            best_mask = m

    return best_mask


def _compose_clean_white_frame(
    bgr: np.ndarray, mask: np.ndarray, pad_frac: float = 0.18
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Gerçek yaprak piksellerini koruyarak temiz beyaz tuvale (Flavia oranında) yerleştirir."""
    ys, xs = np.where(mask > 0)
    if len(ys) < 30:
        return None
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    bh, bw = y1 - y0 + 1, x1 - x0 + 1
    pad = max(16, int(round(max(bh, bw) * pad_frac)))

    ch, cw = bh + 2 * pad, bw + 2 * pad
    white = np.full((ch, cw, 3), 255, dtype=np.uint8)
    gt_out = np.zeros((ch, cw), dtype=np.uint8)

    sub_bgr = bgr[y0 : y1 + 1, x0 : x1 + 1]
    sub_mask = (mask[y0 : y1 + 1, x0 : x1 + 1] > 127)

    # Sınırda 1px yumuşak geçiş, çekirdekte %100 orijinal gerçek yaprak pikseli
    white[pad : pad + bh, pad : pad + bw][sub_mask] = sub_bgr[sub_mask]
    gt_out[pad : pad + bh, pad : pad + bw][sub_mask] = 255
    return white, gt_out


def _passes_pipeline_segmentation(
    white_bgr: np.ndarray,
    ref_mask: np.ndarray,
    seg_method: str,
    is_needle: bool,
) -> bool:
    """Üretilen görüntünün proje segmentasyon hattından (segment_leaf) hatasız geçtiğini doğrular."""
    _, pred_mask, _ = segment_leaf(white_bgr, method=seg_method, max_dim=450)
    ref_r = cv2.resize(
        ref_mask, (pred_mask.shape[1], pred_mask.shape[0]), interpolation=cv2.INTER_NEAREST
    )
    ref_bin = ref_r > 127
    pred_bin = pred_mask > 127

    union = int(np.logical_or(ref_bin, pred_bin).sum())
    if union == 0:
        return False
    iou = float(np.logical_and(ref_bin, pred_bin).sum()) / float(union)
    fg_ratio = float(pred_bin.mean())
    bt = _border_touch_ratio(pred_mask, border=3)

    min_iou = 0.65 if is_needle else 0.84
    min_fg = 0.008 if is_needle else 0.035
    max_fg = 0.085 if is_needle else 0.78
    if is_needle and not _is_elongated_needle(pred_mask):
        return False
    return (iou >= min_iou) and (min_fg <= fg_ratio <= max_fg) and (bt <= 0.01)


def rebuild_labels_csv() -> Dict[str, Dict[str, int]]:
    """data/02_labeled altındaki tüm görselleri kaynak bilgisiyle data/labels.csv dosyasına yazar."""
    rows: List[Tuple[str, str, str]] = []
    summary: Dict[str, Dict[str, int]] = {}
    for cls_dir in sorted([d for d in LABELED_DIR.iterdir() if d.is_dir()]):
        cls_name = cls_dir.name
        summary[cls_name] = {"flavia": 0, "leafsnap_lab": 0, "leafsnap_field": 0, "total": 0}
        for img_path in list_images(cls_dir):
            stem = img_path.stem.lower()
            if stem.startswith("leafsnap_lab_"):
                src = "leafsnap_lab"
            elif stem.startswith("leafsnap_field_"):
                src = "leafsnap_field"
            else:
                src = "flavia"
            rows.append((f"{cls_name}/{img_path.name}", cls_name, src))
            summary[cls_name][src] += 1
            summary[cls_name]["total"] += 1

    with LABELS_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "label", "source"])
        writer.writerows(rows)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Leafsnap birebir botanik eşleşmeleriyle veri setini güvenli biçimde genişletir."
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=45,
        help="Eşleşen her sınıf için eklenecek en fazla gerçek Leafsnap örneği (varsayılan: 45)",
    )
    parser.add_argument(
        "--max-lab",
        type=int,
        default=30,
        help="Eşleşen her sınıf için en fazla tekil lab örneği (varsayılan: 30)",
    )
    parser.add_argument(
        "--max-field",
        type=int,
        default=20,
        help="Eşleşen her sınıf için en fazla tekil field (mobil kamera) örneği (varsayılan: 20)",
    )
    args = parser.parse_args()

    seg_method = load_saved_segmentation_method(default="lab_a_otsu")
    print(f"[INFO] Proje segmentasyon doğrulama yöntemi: {seg_method}")

    index_path = kagglehub.dataset_download(DATASET_SLUG, path="leafsnap-dataset-images.txt")
    df_idx = pd.read_csv(index_path, sep="\t")

    # Önce eski leafsnap_* kopyalarını temizle (idempotent çalışma; Flavia'ya dokunma!)
    removed_old = 0
    for cls_name in EXACT_BOTANICAL_MAP.values():
        cls_dir = LABELED_DIR / cls_name
        if cls_dir.exists():
            for p in list(cls_dir.glob("leafsnap_*")):
                p.unlink()
                removed_old += 1
    if removed_old > 0:
        print(f"[INFO] Önceki çalıştırmadan kalan {removed_old} Leafsnap kopyası temizlendi.")

    total_added = 0
    added_breakdown: Dict[str, Tuple[int, int]] = {}

    for species_name, cls_name in EXACT_BOTANICAL_MAP.items():
        is_needle = cls_name == "deodar"
        sub = df_idx[df_idx["species"] == species_name].copy()
        cls_dir = LABELED_DIR / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)

        # 1) Lab adayları: fiziksel örnek (specimen) başına YALNIZCA 1 fotoğraf (-1) al (sızıntı önleme!)
        lab_df = sub[sub["source"] == "lab"].copy()
        lab_df["specimen"] = lab_df["image_path"].apply(
            lambda x: "-".join(Path(str(x)).stem.split("-")[:2])
        )
        lab_unique = lab_df.drop_duplicates(subset=["specimen"], keep="first").reset_index(drop=True)

        # 2) Field adayları: farklı çekim oturumlarından dengeli sıra
        fld_df = sub[sub["source"] == "field"].reset_index(drop=True)

        seen_hashes: List[np.ndarray] = []
        added_lab = 0
        added_fld = 0

        print(
            f"\n[INFO] İşleniyor: {species_name} -> {cls_name} "
            f"(tekil lab adayı={len(lab_unique)}, field adayı={len(fld_df)})"
        )

        # Önce field (gerçek mobil kamera / farklı ışık ve yansıma!)
        for _, row in fld_df.iterrows():
            if added_fld >= args.max_field or (added_lab + added_fld) >= args.max_per_class:
                break
            rel_path = "leafsnap-dataset/" + str(row["image_path"]).lstrip("/")
            try:
                local_img = Path(kagglehub.dataset_download(DATASET_SLUG, path=rel_path))
                bgr = imread_unicode(local_img, cv2.IMREAD_COLOR)
            except Exception:
                continue

            mask = _extract_leaf_mask_field(bgr, is_needle=is_needle)
            if mask is None:
                continue

            composed = _compose_clean_white_frame(bgr, mask, pad_frac=0.18)
            if composed is None:
                continue
            white_bgr, gt_out = composed

            if not _passes_pipeline_segmentation(white_bgr, gt_out, seg_method, is_needle=is_needle):
                continue

            dh = _compute_dhash(white_bgr, gt_out)
            if _is_near_duplicate(dh, seen_hashes, max_hamming=6):
                continue
            seen_hashes.append(dh)

            out_name = f"leafsnap_field_{local_img.stem}.jpg"
            imwrite_unicode(cls_dir / out_name, white_bgr, params=[cv2.IMWRITE_JPEG_QUALITY, 95])
            added_fld += 1

        # Ardından lab (tekil Smithsonian örnekleri, renk barı temizlenmiş)
        for _, row in lab_unique.iterrows():
            if added_lab >= args.max_lab or (added_lab + added_fld) >= args.max_per_class:
                break
            rel_path = "leafsnap-dataset/" + str(row["image_path"]).lstrip("/")
            try:
                local_img = Path(kagglehub.dataset_download(DATASET_SLUG, path=rel_path))
                bgr = imread_unicode(local_img, cv2.IMREAD_COLOR)
            except Exception:
                continue

            h_img, w_img = bgr.shape[:2]
            # Leafsnap lab sağ (%18) ve alt (%18) kalibrasyon şeritlerini çıkar
            crop_bgr = bgr[int(0.02 * h_img) : int(0.80 * h_img), int(0.02 * w_img) : int(0.80 * w_img)]
            mask = _extract_leaf_mask_lab(crop_bgr, is_needle=is_needle)
            if mask is None:
                continue

            composed = _compose_clean_white_frame(crop_bgr, mask, pad_frac=0.18)
            if composed is None:
                continue
            white_bgr, gt_out = composed

            if not _passes_pipeline_segmentation(white_bgr, gt_out, seg_method, is_needle=is_needle):
                continue

            dh = _compute_dhash(white_bgr, gt_out)
            if _is_near_duplicate(dh, seen_hashes, max_hamming=6):
                continue
            seen_hashes.append(dh)

            out_name = f"leafsnap_lab_{local_img.stem}.jpg"
            imwrite_unicode(cls_dir / out_name, white_bgr, params=[cv2.IMWRITE_JPEG_QUALITY, 95])
            added_lab += 1

        added_breakdown[cls_name] = (added_lab, added_fld)
        total_added += added_lab + added_fld
        print(
            f"[OK] {cls_name:20s}: +{added_lab + added_fld} gerçek Leafsnap görseli eklendi "
            f"(lab={added_lab}, field={added_fld})"
        )

    summary = rebuild_labels_csv()
    grand_total = sum(v["total"] for v in summary.values())
    print("\n================ GÜNCEL VERİ SETİ ÖZETİ ================")
    for cls_name, stats in summary.items():
        print(
            f"  {cls_name:22s} | Flavia={stats['flavia']:3d} | "
            f"Leafsnap(lab={stats['leafsnap_lab']:2d}, field={stats['leafsnap_field']:2d}) | "
            f"Toplam={stats['total']:3d}"
        )
    print(f"--------------------------------------------------------")
    print(f"  Eklenen yeni gerçek örnek : +{total_added}")
    print(f"  Yeni toplam gerçek örnek  : {grand_total}")
    print(f"  Güncellenen etiket dosyası: {LABELS_CSV}")
    print("========================================================\n")


if __name__ == "__main__":
    main()
