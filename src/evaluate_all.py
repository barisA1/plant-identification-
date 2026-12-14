"""Uçtan uca Fotometrik Artırmalı Klasik Ensemble, Derin+ML ve Hibrit eğitim + değerlendirme."""

import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from advanced_segmentation import segment_leaf_auto
from apply_threshold import load_saved_segmentation_method, segment_leaf
from background_generator import composite_leaf_on_bg
from deep_features import extract_deep_features_batch, is_torch_available
from feature_extraction import extract_all_features
from model_utils import (
    HybridLeafClassifier,
    augment_leaf_sample,
    build_classical_baselines,
    build_classical_ensemble,
    build_deep_ml_model,
)
from threshold_lab import compute_threshold_methods
from utils import (
    PROJECT_ROOT,
    imread_unicode,
    imwrite_unicode,
    list_images,
)

LABELED_DIR = PROJECT_ROOT / "data" / "02_labeled"
COMPLEX_TEST_DIR = PROJECT_ROOT / "data" / "05_complex_test"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
COMPLEX_EXAMPLES_DIR = RESULTS_DIR / "complex_examples"

DPI = 250
AUG_PHOTOMETRIC_PER_TRAIN = 3
AUG_COMPLEX_BG_PER_TRAIN = 1
AUG_VARIANTS_PER_TRAIN = AUG_PHOTOMETRIC_PER_TRAIN + AUG_COMPLEX_BG_PER_TRAIN
HYBRID_CLASSICAL_WEIGHT = 0.45
HYBRID_DEEP_WEIGHT = 0.55


def apply_academic_style() -> None:
    """Tüm grafikler için temiz beyaz arka planlı, okunaklı akademik stil ayarlar."""
    sns.set_theme(style="whitegrid")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "grid.color": "#BDBDBD",
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
            "font.family": "DejaVu Sans",
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.labelweight": "bold",
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CCCCCC",
        }
    )


def pretty_name(cls_name: str) -> str:
    return cls_name.replace("_", " ").title()


def collect_labeled_records() -> List[Tuple[Path, str]]:
    """data/02_labeled altındaki tüm görsel dosya yollarını ve sınıf etiketlerini toplar."""
    records: List[Tuple[Path, str]] = []
    class_dirs = sorted([d for d in LABELED_DIR.iterdir() if d.is_dir()])
    for cls_dir in class_dirs:
        for img_path in list_images(cls_dir):
            records.append((img_path, cls_dir.name))
    if not records:
        raise FileNotFoundError(f"Etiketli görsel bulunamadı: {LABELED_DIR}")
    return records


def segment_plain_records(
    records: List[Tuple[Path, str]], seg_method: str
) -> List[Dict[str, object]]:
    """Düz zemin kayıtlarını segmente edip (orig, mask, segmented) olarak döndürür."""
    items: List[Dict[str, object]] = []
    for img_path, label in records:
        bgr = imread_unicode(img_path, cv2.IMREAD_COLOR)
        orig, mask, segmented = segment_leaf(bgr, method=seg_method, max_dim=450)
        items.append(
            {
                "path": img_path,
                "filename": f"{label}/{img_path.name}",
                "label": label,
                "orig": orig,
                "mask": mask,
                "segmented": segmented,
            }
        )
    return items


def build_augmented_training_items(
    train_plain_items: List[Dict[str, object]],
    n_variants: int = AUG_PHOTOMETRIC_PER_TRAIN,
    n_complex_bg: int = AUG_COMPLEX_BG_PER_TRAIN,
    seed: int = 42,
) -> List[Dict[str, object]]:
    """Yalnızca eğitim seti için orijinal + çoklu alan (fotometrik/perspektif + beton/toprak) varyasyon üretir.

    Her öğeye orig_idx atanır; böylece 5-Fold CV içinde veri sızıntısı olmadan gruplu bölme yapılır.
    """
    rng = np.random.default_rng(seed)
    all_items: List[Dict[str, object]] = []
    complex_ok = 0
    complex_fallback = 0

    for orig_idx, item in enumerate(train_plain_items):
        all_items.append(
            {
                "orig_idx": orig_idx,
                "is_aug": False,
                "filename": item["filename"],
                "label": item["label"],
                "segmented": item["segmented"],
                "mask": item["mask"],
            }
        )
        variants = augment_leaf_sample(
            item["segmented"], item["mask"], rng=rng, n_variants=n_variants
        )
        for v_i, (aug_seg, aug_mask) in enumerate(variants, start=1):
            all_items.append(
                {
                    "orig_idx": orig_idx,
                    "is_aug": True,
                    "filename": f"{item['filename']}#aug{v_i}",
                    "label": item["label"],
                    "segmented": aug_seg,
                    "mask": aug_mask,
                }
            )

        # Beton / toprak zeminli çoklu alan eğitim örnekleri (yalnızca train_idx içinde!)
        orig_area = max(1, int(np.count_nonzero(item["mask"] > 127)))
        for c_i in range(n_complex_bg):
            bg_type = "concrete" if (orig_idx + c_i) % 2 == 0 else "soil"
            bg_seed = 50000 + orig_idx * 31 + c_i * 7
            comp_bgr = composite_leaf_on_bg(
                item["orig"], item["mask"], bg_type=bg_type, seed=bg_seed
            )
            _, c_seg, c_mask, _, _ = segment_leaf_auto(comp_bgr, mode="complex")
            c_area = int(np.count_nonzero(c_mask > 127))
            area_ratio = c_area / float(orig_area)
            # GrabCut maskesi geçerliyse (aşırı kopma/taşma yoksa) karmaşık eğitim örneğini ekle
            if 0.35 <= area_ratio <= 2.20 and c_area >= 60:
                all_items.append(
                    {
                        "orig_idx": orig_idx,
                        "is_aug": True,
                        "filename": f"{item['filename']}#bg_{bg_type}_{c_i + 1}",
                        "label": item["label"],
                        "segmented": c_seg,
                        "mask": c_mask,
                    }
                )
                complex_ok += 1
            else:
                fb_seg, fb_mask = augment_leaf_sample(
                    item["segmented"], item["mask"], rng=rng, n_variants=1
                )[0]
                all_items.append(
                    {
                        "orig_idx": orig_idx,
                        "is_aug": True,
                        "filename": f"{item['filename']}#aug_fb_{c_i + 1}",
                        "label": item["label"],
                        "segmented": fb_seg,
                        "mask": fb_mask,
                    }
                )
                complex_fallback += 1

    if n_complex_bg > 0:
        print(
            f"[INFO] Karmaşık zemin (beton/toprak) eğitim örnekleri: "
            f"{complex_ok} başarılı, {complex_fallback} yedek fotometrik"
        )
    return all_items


def extract_classical_matrix(
    items: List[Dict[str, object]],
    seg_key: str = "segmented",
    mask_key: str = "mask",
) -> Tuple[pd.DataFrame, List[str]]:
    """Verilen öğe listesinden kanonik 81 klasik özniteliği çıkarır."""
    rows: List[Dict[str, object]] = []
    for it in items:
        feats = extract_all_features(it[seg_key], it[mask_key])
        row: Dict[str, object] = {"filename": it["filename"]}
        row.update(feats)
        row["label"] = it["label"]
        rows.append(row)
    df = pd.DataFrame(rows)
    feature_cols = [c for c in df.columns if c not in ("filename", "label")]
    return df, feature_cols


def generate_complex_test_set(
    test_plain_items: List[Dict[str, object]],
) -> List[Dict[str, object]]:
    """Yalnızca %20 test setini dönüşümlü beton ve toprak zeminlere yerleştirip GrabCut ile segmente eder."""
    if COMPLEX_TEST_DIR.exists():
        shutil.rmtree(COMPLEX_TEST_DIR)
    COMPLEX_TEST_DIR.mkdir(parents=True, exist_ok=True)

    per_class_idx: Dict[str, int] = {}
    complex_items: List[Dict[str, object]] = []

    for global_idx, item in enumerate(test_plain_items):
        label = str(item["label"])
        img_path = Path(item["path"])
        cls_i = per_class_idx.get(label, 0)
        per_class_idx[label] = cls_i + 1
        bg_type = "concrete" if cls_i % 2 == 0 else "soil"
        seed = 1000 + global_idx * 17

        orig_plain = item["orig"]
        plain_mask = item["mask"]
        plain_seg = item["segmented"]

        comp_bgr = composite_leaf_on_bg(
            orig_plain, plain_mask, bg_type=bg_type, seed=seed
        )

        out_dir = COMPLEX_TEST_DIR / label
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{img_path.stem}_{bg_type}.png"
        imwrite_unicode(out_path, comp_bgr)

        c_orig, c_seg, c_mask, _cnt, used_mode = segment_leaf_auto(
            comp_bgr, mode="complex"
        )
        feats = extract_all_features(c_seg, c_mask)

        complex_items.append(
            {
                "filename": f"{label}/{out_path.name}",
                "raw_path": img_path,
                "complex_path": out_path,
                "label": label,
                "bg_type": bg_type,
                "seed": seed,
                "plain_orig": orig_plain,
                "plain_mask": plain_mask,
                "plain_seg": plain_seg,
                "complex_orig": c_orig,
                "complex_mask": c_mask,
                "complex_seg": c_seg,
                "used_mode": used_mode,
                "features": feats,
            }
        )

    return complex_items


def leak_free_cv_evaluate(
    estimator_template,
    X_all_train: np.ndarray,
    y_all_train: np.ndarray,
    orig_ids: np.ndarray,
    is_aug_flags: np.ndarray,
    orig_splits: List[Tuple[np.ndarray, np.ndarray]],
) -> Tuple[float, float]:
    """Veri sızıntısız 5-Fold CV: her katta yalnızca eğitim yapraklarının artırılmış kopyalarıyla eğitir,
    yalnızca doğrulama yapraklarının artırılmamış orijinalleri üzerinde ölçer."""
    fold_accs: List[float] = []
    for tr_orig, val_orig in orig_splits:
        tr_set = set(int(i) for i in tr_orig)
        val_set = set(int(i) for i in val_orig)
        tr_mask = np.array([int(oid) in tr_set for oid in orig_ids], dtype=bool)
        val_mask = np.array(
            [(int(oid) in val_set) and (not bool(aug)) for oid, aug in zip(orig_ids, is_aug_flags)],
            dtype=bool,
        )

        est = clone(estimator_template)
        est.fit(X_all_train[tr_mask], y_all_train[tr_mask])
        preds = est.predict(X_all_train[val_mask])
        fold_accs.append(float(accuracy_score(y_all_train[val_mask], preds)))
    return float(np.mean(fold_accs)), float(np.std(fold_accs))


def leak_free_cv_hybrid(
    X_cls_train: np.ndarray,
    X_deep_train: np.ndarray,
    y_all_train: np.ndarray,
    orig_ids: np.ndarray,
    is_aug_flags: np.ndarray,
    orig_splits: List[Tuple[np.ndarray, np.ndarray]],
    w_cls: float = HYBRID_CLASSICAL_WEIGHT,
    w_deep: float = HYBRID_DEEP_WEIGHT,
) -> Tuple[float, float]:
    """Hibrit model için veri sızıntısız 5-Fold CV doğruluğu hesaplar."""
    fold_accs: List[float] = []
    for tr_orig, val_orig in orig_splits:
        tr_set = set(int(i) for i in tr_orig)
        val_set = set(int(i) for i in val_orig)
        tr_mask = np.array([int(oid) in tr_set for oid in orig_ids], dtype=bool)
        val_mask = np.array(
            [(int(oid) in val_set) and (not bool(aug)) for oid, aug in zip(orig_ids, is_aug_flags)],
            dtype=bool,
        )

        m_cls = build_classical_ensemble()
        m_deep = build_deep_ml_model()
        m_cls.fit(X_cls_train[tr_mask], y_all_train[tr_mask])
        m_deep.fit(X_deep_train[tr_mask], y_all_train[tr_mask])

        p_cls = m_cls.predict_proba(X_cls_train[val_mask])
        p_deep = m_deep.predict_proba(X_deep_train[val_mask])
        probs = (w_cls * p_cls + w_deep * p_deep) / (w_cls + w_deep)
        preds = np.argmax(probs, axis=1)
        fold_accs.append(float(accuracy_score(y_all_train[val_mask], preds)))
    return float(np.mean(fold_accs)), float(np.std(fold_accs))


# ---------------------------------------------------------------------------
# GRAFİK ÜRETİM FONKSİYONLARI (Temiz Beyaz Arka Plan, 250 DPI)
# ---------------------------------------------------------------------------


def plot_class_distribution_stacked(
    train_labels: List[str],
    test_labels: List[str],
    class_names: List[str],
    save_path: Path,
) -> None:
    """Sınıf başına Eğitim/Test dağılımını yığılmış yatay çubuk grafikle gösterir."""
    train_counts = [train_labels.count(c) for c in class_names]
    test_counts = [test_labels.count(c) for c in class_names]
    totals = [tr + te for tr, te in zip(train_counts, test_counts)]
    display_names = [pretty_name(c) for c in class_names]

    y = np.arange(len(class_names))
    fig, ax = plt.subplots(figsize=(11, 6.2), dpi=DPI, facecolor="white")
    ax.set_facecolor("white")

    ax.barh(
        y,
        train_counts,
        height=0.62,
        color="#2E86AB",
        edgecolor="#1B4F72",
        linewidth=0.7,
        label=f"Eğitim Seti (%80, n={sum(train_counts)} -> Artırmalı {sum(train_counts)*(1+AUG_VARIANTS_PER_TRAIN)})",
    )
    ax.barh(
        y,
        test_counts,
        left=train_counts,
        height=0.62,
        color="#F39C12",
        edgecolor="#9A6300",
        linewidth=0.7,
        label=f"Test Seti (%20, n={sum(test_counts)}, Dokunulmamış)",
    )

    for idx, (tr, te, tot) in enumerate(zip(train_counts, test_counts, totals)):
        ax.text(tr / 2.0, idx, str(tr), ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        ax.text(tr + te / 2.0, idx, str(te), ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        ax.text(tot + 1.0, idx, f"Toplam: {tot}", ha="left", va="center", color="#222222", fontsize=9, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(display_names, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Görsel Sayısı")
    ax.set_ylabel("Bitki Sınıfı")
    ax.set_title(
        f"Veri Seti Sınıf Dağılımı: Eğitim ve Test Ayrımı (Toplam: {sum(totals)} Görsel)",
        pad=14,
    )
    ax.set_xlim(0, max(totals) * 1.24)
    ax.grid(axis="x", alpha=0.3)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=9.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(save_path, dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Kaydedildi: {save_path}")


def plot_threshold_comparison_2x6(
    sample_item: Dict[str, object], save_path: Path
) -> None:
    """2x6 Eşikleme karşılaştırması: Üst satır Düz Zemin, Alt satır Beton/Toprak Zemin."""
    plain_bgr: np.ndarray = sample_item["plain_orig"]
    comp_bgr: np.ndarray = sample_item["complex_orig"]
    cls_title = pretty_name(str(sample_item["label"]))
    bg_tr = "Beton" if sample_item["bg_type"] == "concrete" else "Toprak"

    p_fixed, p_otsu, p_adapt, p_lab, _, _ = compute_threshold_methods(plain_bgr)
    _, _, p_grab, _, _ = segment_leaf_auto(plain_bgr, mode="complex")

    c_fixed, c_otsu, c_adapt, c_lab, _, _ = compute_threshold_methods(comp_bgr)
    _, _, c_grab, _, _ = segment_leaf_auto(comp_bgr, mode="complex")

    fig, axes = plt.subplots(2, 6, figsize=(21, 7.2), dpi=DPI, facecolor="white")
    col_titles = [
        "Orijinal Görüntü",
        "Global Sabit\n(T = 180)",
        "Otsu Otomatik\n(Gri Seviye)",
        "Adaptive Gaussian\n(block=31, C=7)",
        "CIE Lab a-Kanalı\n+ Otsu",
        "ExG + HSV\n+ GrabCut",
    ]
    row_data = [
        (
            f"Düz Zemin\n({cls_title})",
            [
                (cv2.cvtColor(plain_bgr, cv2.COLOR_BGR2RGB), None),
                (p_fixed, "gray"),
                (p_otsu, "gray"),
                (p_adapt, "gray"),
                (p_lab, "gray"),
                (p_grab, "gray"),
            ],
        ),
        (
            f"{bg_tr} Zemin\n({cls_title})",
            [
                (cv2.cvtColor(comp_bgr, cv2.COLOR_BGR2RGB), None),
                (c_fixed, "gray"),
                (c_otsu, "gray"),
                (c_adapt, "gray"),
                (c_lab, "gray"),
                (c_grab, "gray"),
            ],
        ),
    ]

    for r_idx, (row_lbl, imgs) in enumerate(row_data):
        for c_idx, (im, cmap) in enumerate(imgs):
            ax = axes[r_idx, c_idx]
            ax.set_facecolor("white")
            if cmap:
                ax.imshow(im, cmap=cmap, vmin=0, vmax=255)
            else:
                ax.imshow(im)
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=10.5, fontweight="bold", pad=8)
            if c_idx == 0:
                ax.set_ylabel(row_lbl, fontsize=10.5, fontweight="bold", rotation=0, labelpad=62, va="center")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#CCCCCC")
                spine.set_linewidth(0.8)

    fig.suptitle(
        "Düz ve Karmaşık (Beton/Toprak) Zeminlerde Eşikleme ve Segmentasyon Yöntemlerinin Karşılaştırılması",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0.02, 0.0, 1.0, 0.95])
    fig.savefig(save_path, dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Kaydedildi: {save_path}")


def plot_segmentation_grid_dual(
    items_6: List[Dict[str, object]], save_path: Path
) -> None:
    """6 farklı sınıftan Düz Zemin vs Beton/Toprak Zemin segmentasyon karşılaştırma ızgarası."""
    n_rows = len(items_6)
    fig, axes = plt.subplots(n_rows, 5, figsize=(17.5, 2.75 * n_rows), dpi=DPI, facecolor="white")
    col_titles = [
        "Düz Zemin\n(Orijinal)",
        "Düz Zemin\nSegmente (Lab-Otsu)",
        "Beton / Toprak\nKarmaşık Zemin",
        "ExG + GrabCut\nİkili Maske",
        "Karmaşık Zemin\nSegmente Yaprak",
    ]

    for r_idx, item in enumerate(items_6):
        bg_tr = "Beton" if item["bg_type"] == "concrete" else "Toprak"
        row_label = f"{pretty_name(str(item['label']))}\n({bg_tr})"
        panels = [
            (cv2.cvtColor(item["plain_orig"], cv2.COLOR_BGR2RGB), None),
            (cv2.cvtColor(item["plain_seg"], cv2.COLOR_BGR2RGB), None),
            (cv2.cvtColor(item["complex_orig"], cv2.COLOR_BGR2RGB), None),
            (item["complex_mask"], "gray"),
            (cv2.cvtColor(item["complex_seg"], cv2.COLOR_BGR2RGB), None),
        ]
        for c_idx, (im, cmap) in enumerate(panels):
            ax = axes[r_idx, c_idx]
            ax.set_facecolor("white")
            if cmap:
                ax.imshow(im, cmap=cmap, vmin=0, vmax=255)
            else:
                ax.imshow(im)
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=10.5, fontweight="bold", pad=8)
            if c_idx == 0:
                ax.set_ylabel(row_label, fontsize=9.8, fontweight="bold", rotation=0, labelpad=62, va="center")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#CCCCCC")
                spine.set_linewidth(0.8)

    fig.suptitle(
        "6 Farklı Bitki Sınıfında Düz Zemin ve Beton/Toprak Zemin Segmentasyon Karşılaştırması",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0.02, 0.0, 1.0, 0.975])
    fig.savefig(save_path, dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Kaydedildi: {save_path}")


def plot_model_comparison_3way(
    model_results: List[Dict[str, object]], save_path: Path
) -> None:
    """Tüm modellerin (Klasik Bazlar + Klasik Ensemble + Derin+ML + Hibrit) 5-Fold CV, Düz Test ve Beton/Toprak kıyaslaması."""
    names = [str(r.get("short_name", r["model"])) for r in model_results]
    cv_vals = [float(r["cv_mean"]) * 100.0 for r in model_results]
    cv_stds = [float(r["cv_std"]) * 100.0 for r in model_results]
    plain_vals = [float(r["plain_test_acc"]) * 100.0 for r in model_results]
    complex_vals = [float(r["complex_test_acc"]) * 100.0 for r in model_results]

    x = np.arange(len(names)) * 1.18
    w = 0.28

    fig, ax = plt.subplots(figsize=(15.0, 6.4), dpi=DPI, facecolor="white")
    ax.set_facecolor("white")

    b1 = ax.bar(
        x - w,
        cv_vals,
        w,
        yerr=cv_stds,
        capsize=3.5,
        label="5-Fold CV (Sızıntısız, %)",
        color="#2E86AB",
        edgecolor="#1B4F72",
        linewidth=0.8,
    )
    b2 = ax.bar(
        x,
        plain_vals,
        w,
        label="Düz Zemin Test Doğruluğu (%)",
        color="#27AE60",
        edgecolor="#145A32",
        linewidth=0.8,
    )
    b3 = ax.bar(
        x + w,
        complex_vals,
        w,
        label="Beton/Toprak Test Doğruluğu (%)",
        color="#E67E22",
        edgecolor="#935116",
        linewidth=0.8,
    )

    for bars, offsets in [(b1, cv_stds), (b2, [0.0] * len(names)), (b3, [0.0] * len(names))]:
        for bar, off in zip(bars, offsets):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + off + 0.85,
                f"%{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color="#222222",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9.3, fontweight="bold")
    ax.set_ylabel("Doğruluk (%)")
    ax.set_title(
        "Model Performans Karşılaştırması: Geliştirilmiş Klasik, Derin+ML ve Hibrit Modeller",
        pad=14,
    )
    ax.set_ylim(70, 108)
    ax.grid(axis="y", alpha=0.3)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower right", fontsize=9.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(save_path, dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Kaydedildi: {save_path}")


def plot_ablation_dual(
    ablation_results: List[Dict[str, object]],
    save_path: Path,
) -> None:
    """Renk, Şekil, Doku, Klasik Tam, Derin+ML ve Hibrit ablasyon karşılaştırması."""
    labels = [str(r["plot_label"]) for r in ablation_results]
    plain_vals = [float(r["plain_test_acc"]) * 100.0 for r in ablation_results]
    complex_vals = [float(r["complex_test_acc"]) * 100.0 for r in ablation_results]

    x = np.arange(len(labels))
    w = 0.34

    fig, ax = plt.subplots(figsize=(12.2, 6.0), dpi=DPI, facecolor="white")
    ax.set_facecolor("white")

    b1 = ax.bar(
        x - w / 2,
        plain_vals,
        w,
        label="Düz Zemin Test Doğruluğu (%)",
        color="#2980B9",
        edgecolor="#1B4F72",
        linewidth=0.8,
    )
    b2 = ax.bar(
        x + w / 2,
        complex_vals,
        w,
        label="Beton/Toprak Test Doğruluğu (%)",
        color="#E67E22",
        edgecolor="#935116",
        linewidth=0.8,
    )

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.0,
                f"%{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.8,
                fontweight="bold",
                color="#222222",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Test Doğruluğu (%)")
    ax.set_title(
        "Ablasyon Analizi: Klasik Öznitelik Grupları, Derin+ML ve Hibrit Sistemin Katkısı",
        pad=14,
    )
    ax.set_ylim(0, 112)
    ax.grid(axis="y", alpha=0.3)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower right", fontsize=9.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(save_path, dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Kaydedildi: {save_path}")


def plot_per_class_f1_comparison(
    class_names: List[str],
    plain_f1: List[float],
    complex_f1: List[float],
    best_model_name: str,
    save_path: Path,
) -> None:
    """10 bitki sınıfının Düz Zemin vs Beton/Toprak F1-Skoru yatay gruplu çubuk grafiği."""
    display_names = [pretty_name(c) for c in class_names]
    y = np.arange(len(class_names))
    h = 0.36

    fig, ax = plt.subplots(figsize=(11.2, 6.8), dpi=DPI, facecolor="white")
    ax.set_facecolor("white")

    b1 = ax.barh(
        y - h / 2,
        [v * 100.0 for v in plain_f1],
        h,
        label="Düz Zemin F1-Skoru (%)",
        color="#27AE60",
        edgecolor="#145A32",
        linewidth=0.7,
    )
    b2 = ax.barh(
        y + h / 2,
        [v * 100.0 for v in complex_f1],
        h,
        label="Beton/Toprak Zemin F1-Skoru (%)",
        color="#E67E22",
        edgecolor="#935116",
        linewidth=0.7,
    )

    for bars in (b1, b2):
        for bar in bars:
            w_val = bar.get_width()
            ax.text(
                w_val + 0.9,
                bar.get_y() + bar.get_height() / 2.0,
                f"%{w_val:.1f}",
                ha="left",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color="#222222",
            )

    ax.set_yticks(y)
    ax.set_yticklabels(display_names, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("F1-Skoru (%)")
    ax.set_ylabel("Bitki Sınıfı")
    ax.set_title(
        f"Sınıf Bazlı F1-Skoru Karşılaştırması: Düz Zemin vs. Beton/Toprak ({best_model_name})",
        pad=34,
    )
    ax.set_xlim(0, 114)
    ax.grid(axis="x", alpha=0.3)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.075), ncol=2, fontsize=9.5, frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(save_path, dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Kaydedildi: {save_path}")


def plot_confusion_matrix_clean(
    cm: np.ndarray,
    class_names: List[str],
    title: str,
    cmap_name: str,
    save_path: Path,
) -> None:
    """Temiz beyaz arka planlı karmaşıklık matrisi."""
    short_names = [pretty_name(c) for c in class_names]
    fig, ax = plt.subplots(figsize=(10.2, 8.4), dpi=DPI, facecolor="white")
    ax.set_facecolor("white")

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap=cmap_name,
        xticklabels=short_names,
        yticklabels=short_names,
        linewidths=0.6,
        linecolor="#EAEAEA",
        cbar_kws={"label": "Örnek Sayısı", "shrink": 0.85},
        annot_kws={"size": 9.5, "weight": "bold"},
        ax=ax,
    )
    ax.set_xlabel("Tahmin Edilen Sınıf", labelpad=10)
    ax.set_ylabel("Gerçek Sınıf", labelpad=10)
    ax.set_title(title, fontsize=12.0, fontweight="bold", pad=14)
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)

    plt.tight_layout()
    fig.savefig(save_path, dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Kaydedildi: {save_path}")


def plot_feature_importance_colored(
    rf_clf: RandomForestClassifier, feature_cols: List[str], save_path: Path
) -> List[Tuple[str, float]]:
    """Random Forest ilk 15 klasik öznitelik (Renk: yeşil, Şekil: mavi, Doku: turuncu)."""
    importances = rf_clf.feature_importances_
    order = np.argsort(importances)[::-1][:15]
    top_names = [feature_cols[i] for i in order]
    top_vals = [float(importances[i]) for i in order]

    n_color = sum(c.startswith("color_") for c in feature_cols)
    n_shape = sum(c.startswith("shape_") for c in feature_cols)
    n_texture = sum(c.startswith("texture_") for c in feature_cols)

    color_map = {"color_": "#27AE60", "shape_": "#2980B9", "texture_": "#E67E22"}
    edge_map = {"color_": "#145A32", "shape_": "#1B4F72", "texture_": "#935116"}

    bar_colors, bar_edges = [], []
    for name in top_names:
        fc, ec = "#7F8C8D", "#4D5656"
        for prefix in color_map:
            if name.startswith(prefix):
                fc = color_map[prefix]
                ec = edge_map[prefix]
                break
        bar_colors.append(fc)
        bar_edges.append(ec)

    fig, ax = plt.subplots(figsize=(11.0, 6.8), dpi=DPI, facecolor="white")
    ax.set_facecolor("white")

    bars = ax.barh(
        top_names, top_vals, height=0.68, color=bar_colors, edgecolor=bar_edges, linewidth=0.8
    )
    for bar, val in zip(bars, top_vals):
        ax.text(
            bar.get_width() + 0.0012,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.4f}",
            ha="left",
            va="center",
            fontsize=8.8,
            fontweight="bold",
            color="#222222",
        )

    ax.invert_yaxis()
    ax.set_xlabel("Önem Skoru (Gini Importance)")
    ax.set_ylabel("Öznitelik Adı")
    ax.set_title("Random Forest Modelinde En Önemli İlk 15 Geliştirilmiş Klasik Öznitelik", pad=14)
    ax.set_xlim(0, max(top_vals) * 1.18)
    ax.grid(axis="x", alpha=0.3)
    ax.grid(axis="y", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_handles = [
        Patch(facecolor="#27AE60", edgecolor="#145A32", label=f"Renk (HSV + Lab a/b — {n_color})"),
        Patch(
            facecolor="#2980B9",
            edgecolor="#1B4F72",
            label=f"Şekil (Morfoloji + Hu + Fourier + Radyal + Kusur — {n_shape})",
        ),
        Patch(facecolor="#E67E22", edgecolor="#935116", label=f"Doku (Maskeli GLCM + Çok Ölçekli LBP — {n_texture})"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=9.0, title="Öznitelik Grubu", title_fontsize=9.5)

    plt.tight_layout()
    fig.savefig(save_path, dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Kaydedildi: {save_path}")
    return list(zip(top_names, top_vals))


def plot_per_class_concrete_soil_panel(
    cls_name: str,
    concrete_entry: Dict[str, object],
    soil_entry: Dict[str, object],
    save_path: Path,
) -> None:
    """Her bitki sınıfı için 2x4 panel (Üst: Beton, Alt: Toprak; 4. sütun Top-3 olasılık grafiği)."""
    fig, axes = plt.subplots(
        2,
        4,
        figsize=(17.5, 8.2),
        dpi=DPI,
        facecolor="white",
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.0, 1.25]},
    )

    col_titles = [
        "Karmaşık Zemin Görüntüsü",
        "ExG + GrabCut Maske",
        "Segmente Yaprak",
        "İlk 3 Tahmin Olasılık Grafiği",
    ]
    rows_spec = [("Beton Zemin", concrete_entry), ("Toprak Zemin", soil_entry)]

    for r_idx, (bg_label, entry) in enumerate(rows_spec):
        orig_rgb = cv2.cvtColor(entry["complex_orig"], cv2.COLOR_BGR2RGB)
        seg_rgb = cv2.cvtColor(entry["complex_seg"], cv2.COLOR_BGR2RGB)
        mask = entry["complex_mask"]
        top3: List[Tuple[str, float]] = entry["top3"]
        pred_cls, pred_prob = top3[0]
        is_correct = pred_cls == cls_name
        accent_color = "#1E8449" if is_correct else "#C0392B"
        status_str = "DOĞRU" if is_correct else "YANLIŞ"

        axes[r_idx, 0].imshow(orig_rgb)
        axes[r_idx, 0].set_ylabel(
            f"{bg_label}\n({status_str})",
            fontsize=10.5,
            fontweight="bold",
            color=accent_color,
            rotation=0,
            labelpad=54,
            va="center",
        )
        axes[r_idx, 1].imshow(mask, cmap="gray", vmin=0, vmax=255)
        axes[r_idx, 2].imshow(seg_rgb)

        for c_idx in range(3):
            ax = axes[r_idx, c_idx]
            ax.set_facecolor("white")
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=11, fontweight="bold", pad=10)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor(accent_color if c_idx == 2 else "#CCCCCC")
                spine.set_linewidth(1.8 if c_idx == 2 else 0.8)

        ax_bar = axes[r_idx, 3]
        ax_bar.set_facecolor("white")
        p_names = [pretty_name(c) for c, _ in top3]
        p_vals = [p * 100.0 for _, p in top3]
        bar_cols = [accent_color if i == 0 else "#95A5A6" for i in range(len(top3))]
        y_pos = np.arange(len(top3))
        bars = ax_bar.barh(y_pos, p_vals, height=0.52, color=bar_cols, edgecolor="#333333", linewidth=0.7)
        for bar, val in zip(bars, p_vals):
            ax_bar.text(
                val + 1.5,
                bar.get_y() + bar.get_height() / 2.0,
                f"%{val:.1f}",
                ha="left",
                va="center",
                fontsize=9.2,
                fontweight="bold",
                color="#222222",
            )
        ax_bar.set_yticks(y_pos)
        ax_bar.set_yticklabels(p_names, fontsize=9.2, fontweight="bold")
        ax_bar.invert_yaxis()
        ax_bar.set_xlim(0, 118)
        ax_bar.set_xlabel("Güven Olasılığı (%)", fontsize=9.5)
        ax_bar.grid(axis="x", alpha=0.3)
        ax_bar.grid(axis="y", visible=False)
        ax_bar.spines["top"].set_visible(False)
        ax_bar.spines["right"].set_visible(False)
        ax_bar.set_title(
            f"{col_titles[3]}\nTahmin: {pretty_name(pred_cls)} (%{pred_prob*100:.1f}) — {status_str}"
            if r_idx == 0
            else f"Tahmin: {pretty_name(pred_cls)} (%{pred_prob*100:.1f}) — {status_str}",
            fontsize=10,
            fontweight="bold",
            color=accent_color,
            pad=8,
        )

    fig.suptitle(
        f"Karmaşık Arka Plan Segmentasyon ve Tahmin Testi — {pretty_name(cls_name)}",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0.02, 0.0, 1.0, 0.955])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_all_classes_complex_summary(
    summary_entries: List[Dict[str, object]], save_path: Path
) -> None:
    """Tüm 10 sınıfı tek bir genel bakış ızgarasında (5 satır x 6 sütun) gösterir."""
    n_classes = len(summary_entries)
    n_rows = (n_classes + 1) // 2
    fig, axes = plt.subplots(n_rows, 6, figsize=(21, 3.35 * n_rows), dpi=DPI, facecolor="white")

    for idx, entry in enumerate(summary_entries):
        row = idx // 2
        col_offset = (idx % 2) * 3
        cls_name = str(entry["label"])
        bg_tr = "Beton" if entry["bg_type"] == "concrete" else "Toprak"
        pred_cls, pred_prob = entry["top3"][0]
        is_correct = pred_cls == cls_name
        status_col = "#1E8449" if is_correct else "#C0392B"
        mark = "✓" if is_correct else "✗"

        trio = [
            (cv2.cvtColor(entry["complex_orig"], cv2.COLOR_BGR2RGB), None, f"{pretty_name(cls_name)}\n({bg_tr} Zemin)", "#222222"),
            (entry["complex_mask"], "gray", "ExG+GrabCut Maske", "#444444"),
            (cv2.cvtColor(entry["complex_seg"], cv2.COLOR_BGR2RGB), None, f"{mark} {pretty_name(pred_cls)} (%{pred_prob*100:.1f})", status_col),
        ]
        for k, (im, cmap, title, tcol) in enumerate(trio):
            ax = axes[row, col_offset + k]
            ax.set_facecolor("white")
            if cmap:
                ax.imshow(im, cmap=cmap, vmin=0, vmax=255)
            else:
                ax.imshow(im)
            ax.set_title(title, fontsize=9.8, fontweight="bold", color=tcol, pad=6)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor(status_col if k == 2 else "#CCCCCC")
                spine.set_linewidth(1.8 if k == 2 else 0.8)

    fig.suptitle(
        "Tüm 10 Bitki Sınıfı İçin Beton ve Toprak Arka Plan Segmentasyon & Tahmin Özeti (Hibrit Model)",
        fontsize=15,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.975])
    fig.savefig(save_path, dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Kaydedildi: {save_path}")


# ---------------------------------------------------------------------------
# ANA AKIŞ
# ---------------------------------------------------------------------------


def main() -> None:
    apply_academic_style()
    seg_method = load_saved_segmentation_method(default="lab_a_otsu")
    use_deep = is_torch_available()
    print(f"[INFO] Düz zemin segmentasyon yöntemi : {seg_method}")
    print(f"[INFO] Derin Öznitelik (MobileNetV2)  : {'AKTİF' if use_deep else 'DEVRE DIŞI (PyTorch yok)'}")

    # 1) Dosya yolu düzeyinde %80 Eğitim / %20 Test bölme (stratify=y, random_state=42)
    all_records = collect_labeled_records()
    all_labels = [lbl for _, lbl in all_records]

    le = LabelEncoder()
    y_all = le.fit_transform(all_labels)
    class_names = list(le.classes_)

    idx_all = np.arange(len(all_records))
    train_idx, test_idx = train_test_split(
        idx_all, test_size=0.20, stratify=y_all, random_state=42
    )
    train_records = [all_records[i] for i in train_idx]
    test_records = [all_records[i] for i in test_idx]

    print(
        f"[INFO] Toplam görsel: {len(all_records)} | Eğitim (%80): {len(train_records)} | Test (%20): {len(test_records)}"
    )

    # 2) Düz zemin segmentasyonu
    print("[INFO] Eğitim ve Test görselleri segmente ediliyor...")
    train_plain_items = segment_plain_records(train_records, seg_method=seg_method)
    test_plain_items = segment_plain_records(test_records, seg_method=seg_method)

    # 3) YALNIZCA %80 Eğitim setine Çoklu Alan (Fotometrik + Perspektif + Beton/Toprak) Veri Artırma uygula
    print(
        f"[INFO] Eğitim setine çoklu alan veri artırma uygulanıyor "
        f"(yaprak başına +{AUG_PHOTOMETRIC_PER_TRAIN} fotometrik/perspektif "
        f"+ {AUG_COMPLEX_BG_PER_TRAIN} beton/toprak varyasyonu)..."
    )
    train_aug_items = build_augmented_training_items(
        train_plain_items,
        n_variants=AUG_PHOTOMETRIC_PER_TRAIN,
        n_complex_bg=AUG_COMPLEX_BG_PER_TRAIN,
        seed=42,
    )
    print(
        f"[INFO] Eğitim havuzu: {len(train_plain_items)} orijinal + "
        f"{len(train_aug_items) - len(train_plain_items)} sentetik = {len(train_aug_items)} örnek"
    )

    # 4) Klasik 81 öznitelik çıkarımı (Kanonik 256x256 + Aydınlatma Norm + Şekil/Renk/Doku)
    print("[INFO] Geliştirilmiş klasik öznitelikler çıkarılıyor (Eğitim + Düz Test)...")
    df_train_aug, feature_cols = extract_classical_matrix(train_aug_items)
    df_test_plain, _ = extract_classical_matrix(test_plain_items)

    X_cls_train = df_train_aug[feature_cols].to_numpy(dtype=np.float64)
    y_train_aug = le.transform(df_train_aug["label"].to_numpy())
    orig_ids = np.array([int(it["orig_idx"]) for it in train_aug_items], dtype=np.int32)
    is_aug_flags = np.array([bool(it["is_aug"]) for it in train_aug_items], dtype=bool)

    X_cls_test_plain = df_test_plain[feature_cols].to_numpy(dtype=np.float64)
    y_test_plain = le.transform(df_test_plain["label"].to_numpy())

    # 5) Karmaşık (Beton/Toprak) Test Seti oluştur (YALNIZCA %20 testten!) ve öznitelik çıkar
    print("[INFO] Beton ve Toprak test seti üretiliyor ve ExG+GrabCut ile segmente ediliyor...")
    complex_items = generate_complex_test_set(test_plain_items)
    complex_rows = []
    for item in complex_items:
        row: Dict[str, object] = {
            "filename": item["filename"],
            "bg_type": item["bg_type"],
        }
        row.update(item["features"])
        row["label"] = item["label"]
        complex_rows.append(row)
    df_test_complex = pd.DataFrame(complex_rows)
    X_cls_test_complex = df_test_complex[feature_cols].to_numpy(dtype=np.float64)
    y_test_complex = le.transform(df_test_complex["label"].to_numpy())

    for tag, arr in [
        ("train_aug", X_cls_train),
        ("test_plain", X_cls_test_plain),
        ("test_complex", X_cls_test_complex),
    ]:
        if np.isnan(arr).any() or np.isinf(arr).any():
            raise ValueError(f"{tag} klasik öznitelik matrisinde NaN veya Inf tespit edildi!")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # Artırılmamış 607 orijinal görsel için features.csv güncelle
    df_train_orig_only = df_train_aug[~is_aug_flags].reset_index(drop=True)
    df_all_orig = pd.concat([df_train_orig_only, df_test_plain], ignore_index=True)
    try:
        df_all_orig.to_csv(RESULTS_DIR / "features.csv", index=False, encoding="utf-8")
    except PermissionError:
        print("[WARN] results/features.csv kilitli olduğu için results/features_v2.csv olarak kaydedildi.")
        df_all_orig.to_csv(RESULTS_DIR / "features_v2.csv", index=False, encoding="utf-8")
    df_test_complex.to_csv(RESULTS_DIR / "complex_test_features.csv", index=False, encoding="utf-8")

    test_split_info = [
        {"filename": str(it["filename"]), "true_label": str(it["label"])}
        for it in test_plain_items
    ]
    (RESULTS_DIR / "test_split_files.json").write_text(
        json.dumps(test_split_info, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 6) Derin Öznitelik Çıkarımı (MobileNetV2 1280-dim L2-normalize)
    X_deep_train: Optional[np.ndarray] = None
    X_deep_test_plain: Optional[np.ndarray] = None
    X_deep_test_complex: Optional[np.ndarray] = None
    if use_deep:
        print("[INFO] MobileNetV2 derin öznitelikleri çıkarılıyor (Eğitim + Düz Test + Beton/Toprak Test)...")
        X_deep_train = extract_deep_features_batch(
            [(it["segmented"], it["mask"]) for it in train_aug_items], batch_size=32, dual_bg=True
        ).astype(np.float64)
        X_deep_test_plain = extract_deep_features_batch(
            [(it["segmented"], it["mask"]) for it in test_plain_items], batch_size=32, dual_bg=True
        ).astype(np.float64)
        X_deep_test_complex = extract_deep_features_batch(
            [(it["complex_seg"], it["complex_mask"]) for it in complex_items], batch_size=32, dual_bg=True
        ).astype(np.float64)
        print(
            f"[OK] Derin öznitelik matrisleri hazır: train={X_deep_train.shape}, "
            f"plain_test={X_deep_test_plain.shape}, complex_test={X_deep_test_complex.shape}"
        )

    # 7) Sızıntısız 5-Fold Stratified CV bölünmeleri (485 orijinal eğitim yaprağı üzerinden)
    y_train_orig_only = le.transform([str(it["label"]) for it in train_plain_items])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    orig_splits = list(skf.split(np.arange(len(train_plain_items)), y_train_orig_only))

    model_results: List[Dict[str, object]] = []
    fitted_baselines: Dict[str, object] = {}

    print("\n--- MODEL KARŞILAŞTIRMASI (Sızıntısız 5-Fold CV | Düz Test | Beton/Toprak Test) ---")

    # 7a) Tekil Geliştirilmiş Klasik Bazlar
    baselines = build_classical_baselines()
    short_map = {
        "SVM (RBF, Clipped)": "SVM\n(RBF-Clip)",
        "Random Forest (300)": "Random\nForest",
        "Extra Trees (300)": "Extra\nTrees",
        "Logistic Regression": "Logistic\nReg.",
    }
    for name, template in baselines.items():
        cv_m, cv_s = leak_free_cv_evaluate(
            template, X_cls_train, y_train_aug, orig_ids, is_aug_flags, orig_splits
        )
        est = clone(template)
        est.fit(X_cls_train, y_train_aug)
        yp_p = est.predict(X_cls_test_plain)
        yp_c = est.predict(X_cls_test_complex)

        acc_p = float(accuracy_score(y_test_plain, yp_p))
        f1_p = float(f1_score(y_test_plain, yp_p, average="macro"))
        acc_c = float(accuracy_score(y_test_complex, yp_c))
        f1_c = float(f1_score(y_test_complex, yp_c, average="macro"))

        fitted_baselines[name] = est
        model_results.append(
            {
                "model": name,
                "short_name": short_map.get(name, name),
                "cv_mean": cv_m,
                "cv_std": cv_s,
                "plain_test_acc": acc_p,
                "plain_macro_f1": f1_p,
                "complex_test_acc": acc_c,
                "complex_macro_f1": f1_c,
            }
        )
        print(
            f"  {name:30s} | CV: %{cv_m*100:6.2f} (±{cv_s*100:.2f}) "
            f"| Düz Test: %{acc_p*100:6.2f} | Beton/Toprak: %{acc_c*100:6.2f}"
        )

    # 7b) Model 1: Geliştirilmiş Klasik Ensemble -> models/classical_model.pkl
    classical_ens_name = "Geliştirilmiş Klasik Ensemble"
    classical_ens_tpl = build_classical_ensemble()
    cv_m_ce, cv_s_ce = leak_free_cv_evaluate(
        classical_ens_tpl, X_cls_train, y_train_aug, orig_ids, is_aug_flags, orig_splits
    )
    classical_ens = clone(classical_ens_tpl)
    classical_ens.fit(X_cls_train, y_train_aug)
    yp_ce_plain = classical_ens.predict(X_cls_test_plain)
    yp_ce_complex = classical_ens.predict(X_cls_test_complex)

    acc_ce_p = float(accuracy_score(y_test_plain, yp_ce_plain))
    f1_ce_p = float(f1_score(y_test_plain, yp_ce_plain, average="macro"))
    acc_ce_c = float(accuracy_score(y_test_complex, yp_ce_complex))
    f1_ce_c = float(f1_score(y_test_complex, yp_ce_complex, average="macro"))

    model_results.append(
        {
            "model": classical_ens_name,
            "short_name": "Klasik\nEnsemble",
            "cv_mean": cv_m_ce,
            "cv_std": cv_s_ce,
            "plain_test_acc": acc_ce_p,
            "plain_macro_f1": f1_ce_p,
            "complex_test_acc": acc_ce_c,
            "complex_macro_f1": f1_ce_c,
        }
    )
    print(
        f"  {classical_ens_name:30s} | CV: %{cv_m_ce*100:6.2f} (±{cv_s_ce*100:.2f}) "
        f"| Düz Test: %{acc_ce_p*100:6.2f} | Beton/Toprak: %{acc_ce_c*100:6.2f}"
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(classical_ens, MODELS_DIR / "classical_model.pkl")

    # 7c) Model 2 & 3: Derin+ML ve Hibrit Model
    deep_model = None
    hybrid_model = None
    best_model_name = classical_ens_name
    best_y_plain = yp_ce_plain
    best_y_complex = yp_ce_complex
    best_complex_probs = classical_ens.predict_proba(X_cls_test_complex)

    cv_m_dm = cv_s_dm = acc_dm_p = f1_dm_p = acc_dm_c = f1_dm_c = 0.0
    cv_m_hy = cv_s_hy = acc_hy_p = f1_hy_p = acc_hy_c = f1_hy_c = 0.0

    if use_deep and X_deep_train is not None:
        deep_name = "Derin+ML (MobileNetV2)"
        deep_tpl = build_deep_ml_model()
        cv_m_dm, cv_s_dm = leak_free_cv_evaluate(
            deep_tpl, X_deep_train, y_train_aug, orig_ids, is_aug_flags, orig_splits
        )
        deep_model = clone(deep_tpl)
        deep_model.fit(X_deep_train, y_train_aug)
        yp_dm_plain = deep_model.predict(X_deep_test_plain)
        yp_dm_complex = deep_model.predict(X_deep_test_complex)

        acc_dm_p = float(accuracy_score(y_test_plain, yp_dm_plain))
        f1_dm_p = float(f1_score(y_test_plain, yp_dm_plain, average="macro"))
        acc_dm_c = float(accuracy_score(y_test_complex, yp_dm_complex))
        f1_dm_c = float(f1_score(y_test_complex, yp_dm_complex, average="macro"))

        model_results.append(
            {
                "model": deep_name,
                "short_name": "Derin+ML\n(MobileNetV2)",
                "cv_mean": cv_m_dm,
                "cv_std": cv_s_dm,
                "plain_test_acc": acc_dm_p,
                "plain_macro_f1": f1_dm_p,
                "complex_test_acc": acc_dm_c,
                "complex_macro_f1": f1_dm_c,
            }
        )
        print(
            f"  {deep_name:30s} | CV: %{cv_m_dm*100:6.2f} (±{cv_s_dm*100:.2f}) "
            f"| Düz Test: %{acc_dm_p*100:6.2f} | Beton/Toprak: %{acc_dm_c*100:6.2f}"
        )
        joblib.dump(deep_model, MODELS_DIR / "deep_ml_model.pkl")

        # Model 3: Hibrit Model (Önerilen Ana Model) -> models/best_model.pkl
        hybrid_name = "Hibrit Model (Klasik + Derin)"
        cv_m_hy, cv_s_hy = leak_free_cv_hybrid(
            X_cls_train,
            X_deep_train,
            y_train_aug,
            orig_ids,
            is_aug_flags,
            orig_splits,
            w_cls=HYBRID_CLASSICAL_WEIGHT,
            w_deep=HYBRID_DEEP_WEIGHT,
        )
        hybrid_model = HybridLeafClassifier(
            classical_weight=HYBRID_CLASSICAL_WEIGHT,
            deep_weight=HYBRID_DEEP_WEIGHT,
            n_classical=len(feature_cols),
        ).fit_from_fitted(
            classical_ens, deep_model, np.arange(len(class_names)), len(feature_cols)
        )

        hy_probs_plain = hybrid_model.predict_proba_split(X_cls_test_plain, X_deep_test_plain)
        hy_probs_complex = hybrid_model.predict_proba_split(X_cls_test_complex, X_deep_test_complex)
        yp_hy_plain = np.argmax(hy_probs_plain, axis=1)
        yp_hy_complex = np.argmax(hy_probs_complex, axis=1)

        acc_hy_p = float(accuracy_score(y_test_plain, yp_hy_plain))
        f1_hy_p = float(f1_score(y_test_plain, yp_hy_plain, average="macro"))
        acc_hy_c = float(accuracy_score(y_test_complex, yp_hy_complex))
        f1_hy_c = float(f1_score(y_test_complex, yp_hy_complex, average="macro"))

        model_results.append(
            {
                "model": hybrid_name,
                "short_name": "Hibrit Model\n(Ana Model)",
                "cv_mean": cv_m_hy,
                "cv_std": cv_s_hy,
                "plain_test_acc": acc_hy_p,
                "plain_macro_f1": f1_hy_p,
                "complex_test_acc": acc_hy_c,
                "complex_macro_f1": f1_hy_c,
            }
        )
        print(
            f"  {hybrid_name:30s} | CV: %{cv_m_hy*100:6.2f} (±{cv_s_hy*100:.2f}) "
            f"| Düz Test: %{acc_hy_p*100:6.2f} | Beton/Toprak: %{acc_hy_c*100:6.2f}"
        )

        joblib.dump(hybrid_model, MODELS_DIR / "best_model.pkl")
        best_model_name = hybrid_name
        best_y_plain = yp_hy_plain
        best_y_complex = yp_hy_complex
        best_complex_probs = hy_probs_complex
    else:
        joblib.dump(classical_ens, MODELS_DIR / "best_model.pkl")

    joblib.dump(le, MODELS_DIR / "label_encoder.pkl")
    (MODELS_DIR / "feature_columns.json").write_text(
        json.dumps(feature_cols, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n[OK] Kaydedildi: models/classical_model.pkl")
    if use_deep:
        print(f"[OK] Kaydedildi: models/deep_ml_model.pkl")
    print(f"[OK] Ana model kaydedildi: {best_model_name} -> models/best_model.pkl")

    # Beton vs Toprak alt-kırılım doğrulukları
    bg_types_arr = np.array([item["bg_type"] for item in complex_items])
    concrete_mask = bg_types_arr == "concrete"
    soil_mask = bg_types_arr == "soil"
    concrete_acc = float(accuracy_score(y_test_complex[concrete_mask], best_y_complex[concrete_mask]))
    soil_acc = float(accuracy_score(y_test_complex[soil_mask], best_y_complex[soil_mask]))
    print(
        f"[INFO] Karmaşık Test Alt Kırılım ({best_model_name}): "
        f"Beton (n={int(concrete_mask.sum())}): %{concrete_acc*100:.2f} | "
        f"Toprak (n={int(soil_mask.sum())}): %{soil_acc*100:.2f}"
    )

    # 8) Ablasyon Çalışması
    color_idx = [i for i, c in enumerate(feature_cols) if c.startswith("color_")]
    shape_idx = [i for i, c in enumerate(feature_cols) if c.startswith("shape_")]
    texture_idx = [i for i, c in enumerate(feature_cols) if c.startswith("texture_")]

    ablation_groups = [
        (f"Sadece Renk\n({len(color_idx)} özn.)", f"Sadece Renk ({len(color_idx)})", color_idx),
        (f"Sadece Şekil\n({len(shape_idx)} özn.)", f"Sadece Şekil ({len(shape_idx)})", shape_idx),
        (f"Sadece Doku\n({len(texture_idx)} özn.)", f"Sadece Doku ({len(texture_idx)})", texture_idx),
    ]

    print("\n--- ABLASYON ANALİZİ (Sızıntısız CV | Düz Test | Beton/Toprak Test) ---")
    ablation_results: List[Dict[str, object]] = []
    for plot_lbl, rep_lbl, col_indices in ablation_groups:
        cv_m, cv_s = leak_free_cv_evaluate(
            classical_ens_tpl,
            X_cls_train[:, col_indices],
            y_train_aug,
            orig_ids,
            is_aug_flags,
            orig_splits,
        )
        est_abl = clone(classical_ens_tpl)
        est_abl.fit(X_cls_train[:, col_indices], y_train_aug)
        yp_p = est_abl.predict(X_cls_test_plain[:, col_indices])
        yp_c = est_abl.predict(X_cls_test_complex[:, col_indices])

        acc_p = float(accuracy_score(y_test_plain, yp_p))
        f1_p = float(f1_score(y_test_plain, yp_p, average="macro"))
        acc_c = float(accuracy_score(y_test_complex, yp_c))
        f1_c = float(f1_score(y_test_complex, yp_c, average="macro"))

        ablation_results.append(
            {
                "plot_label": plot_lbl,
                "report_label": rep_lbl,
                "num_features": len(col_indices),
                "cv_mean": cv_m,
                "cv_std": cv_s,
                "plain_test_acc": acc_p,
                "plain_macro_f1": f1_p,
                "complex_test_acc": acc_c,
                "complex_macro_f1": f1_c,
            }
        )
        print(
            f"  {rep_lbl:36s} | CV: %{cv_m*100:6.2f} | Düz Test: %{acc_p*100:6.2f} | Beton/Toprak: %{acc_c*100:6.2f}"
        )

    # Klasik Tam + Derin+ML + Hibrit satırlarını ablasyona ekle
    ablation_results.append(
        {
            "plot_label": f"Klasik Tam\n({len(feature_cols)} özn.)",
            "report_label": f"Klasik Tam Sistem ({len(feature_cols)})",
            "num_features": len(feature_cols),
            "cv_mean": cv_m_ce,
            "cv_std": cv_s_ce,
            "plain_test_acc": acc_ce_p,
            "plain_macro_f1": f1_ce_p,
            "complex_test_acc": acc_ce_c,
            "complex_macro_f1": f1_ce_c,
        }
    )
    print(
        f"  {'Klasik Tam Sistem (' + str(len(feature_cols)) + ')':36s} | CV: %{cv_m_ce*100:6.2f} "
        f"| Düz Test: %{acc_ce_p*100:6.2f} | Beton/Toprak: %{acc_ce_c*100:6.2f}"
    )

    if use_deep:
        ablation_results.append(
            {
                "plot_label": "Derin+ML\n(MobileNetV2)",
                "report_label": "Derin+ML (MobileNetV2, 1280)",
                "num_features": 1280,
                "cv_mean": cv_m_dm,
                "cv_std": cv_s_dm,
                "plain_test_acc": acc_dm_p,
                "plain_macro_f1": f1_dm_p,
                "complex_test_acc": acc_dm_c,
                "complex_macro_f1": f1_dm_c,
            }
        )
        ablation_results.append(
            {
                "plot_label": "Hibrit Model\n(Klasik+Derin)",
                "report_label": "Hibrit Model (Klasik + MobileNetV2)",
                "num_features": len(feature_cols) + 1280,
                "cv_mean": cv_m_hy,
                "cv_std": cv_s_hy,
                "plain_test_acc": acc_hy_p,
                "plain_macro_f1": f1_hy_p,
                "complex_test_acc": acc_hy_c,
                "complex_macro_f1": f1_hy_c,
            }
        )
        print(
            f"  {'Derin+ML (MobileNetV2, 1280)':36s} | CV: %{cv_m_dm*100:6.2f} "
            f"| Düz Test: %{acc_dm_p*100:6.2f} | Beton/Toprak: %{acc_dm_c*100:6.2f}"
        )
        print(
            f"  {'Hibrit Model (Klasik + MobileNetV2)':36s} | CV: %{cv_m_hy*100:6.2f} "
            f"| Düz Test: %{acc_hy_p*100:6.2f} | Beton/Toprak: %{acc_hy_c*100:6.2f}"
        )

    # 9) Sınıf Bazlı Beton & Toprak Örnek Panelleri
    if COMPLEX_EXAMPLES_DIR.exists():
        shutil.rmtree(COMPLEX_EXAMPLES_DIR)
    COMPLEX_EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    for idx, item in enumerate(complex_items):
        probs = best_complex_probs[idx]
        top_idx = np.argsort(probs)[::-1][:3]
        item["top3"] = [
            (str(le.inverse_transform([k])[0]), float(probs[k])) for k in top_idx
        ]

    summary_entries: List[Dict[str, object]] = []
    for cls_idx, cls_name in enumerate(class_names):
        cls_concretes = [it for it in complex_items if it["label"] == cls_name and it["bg_type"] == "concrete"]
        cls_soils = [it for it in complex_items if it["label"] == cls_name and it["bg_type"] == "soil"]
        concrete_ex = cls_concretes[0]
        soil_ex = cls_soils[0]

        panel_path = COMPLEX_EXAMPLES_DIR / f"{cls_name}_beton_toprak.png"
        plot_per_class_concrete_soil_panel(cls_name, concrete_ex, soil_ex, panel_path)
        summary_entries.append(concrete_ex if cls_idx % 2 == 0 else soil_ex)

    print(f"[OK] 10 sınıf için beton/toprak panelleri üretildi: {COMPLEX_EXAMPLES_DIR}")
    plot_all_classes_complex_summary(summary_entries, RESULTS_DIR / "all_classes_complex_summary.png")

    # 10) Rapor Grafikleri (Temiz Beyaz Arka Plan, 250 DPI)
    plot_class_distribution_stacked(
        [lbl for _, lbl in train_records],
        [lbl for _, lbl in test_records],
        class_names,
        RESULTS_DIR / "class_distribution.png",
    )

    thresh_sample = next((it for it in complex_items if it["label"] == "japanese_maple"), complex_items[0])
    plot_threshold_comparison_2x6(thresh_sample, RESULTS_DIR / "threshold_comparison.png")

    grid_classes = [
        "japanese_maple",
        "ginkgo",
        "chinese_redbud",
        "oleander",
        "castor_aralia",
        "southern_magnolia",
    ]
    grid_items = []
    for g_i, g_cls in enumerate(grid_classes):
        wanted_bg = "concrete" if g_i % 2 == 0 else "soil"
        match = next(
            (it for it in complex_items if it["label"] == g_cls and it["bg_type"] == wanted_bg),
            next(it for it in complex_items if it["label"] == g_cls),
        )
        grid_items.append(match)
    plot_segmentation_grid_dual(grid_items, RESULTS_DIR / "segmentation_grid.png")

    plot_model_comparison_3way(model_results, RESULTS_DIR / "model_comparison.png")
    plot_ablation_dual(ablation_results, RESULTS_DIR / "ablation_study.png")

    plain_f1_per_cls = list(
        f1_score(y_test_plain, best_y_plain, average=None, labels=np.arange(len(class_names)))
    )
    complex_f1_per_cls = list(
        f1_score(y_test_complex, best_y_complex, average=None, labels=np.arange(len(class_names)))
    )
    plot_per_class_f1_comparison(
        class_names,
        plain_f1_per_cls,
        complex_f1_per_cls,
        best_model_name,
        RESULTS_DIR / "per_class_comparison.png",
    )

    best_plain_acc = float(accuracy_score(y_test_plain, best_y_plain))
    best_complex_acc = float(accuracy_score(y_test_complex, best_y_complex))
    cm_plain = confusion_matrix(y_test_plain, best_y_plain)
    cm_complex = confusion_matrix(y_test_complex, best_y_complex)

    plot_confusion_matrix_clean(
        cm_plain,
        class_names,
        f"Karmaşıklık Matrisi — Düz Zemin Test Seti ({best_model_name}, Doğruluk: %{best_plain_acc*100:.2f})",
        "Blues",
        RESULTS_DIR / "confusion_matrix_plain.png",
    )
    shutil.copy2(RESULTS_DIR / "confusion_matrix_plain.png", RESULTS_DIR / "confusion_matrix.png")

    plot_confusion_matrix_clean(
        cm_complex,
        class_names,
        f"Karmaşıklık Matrisi — Beton/Toprak Test Seti ({best_model_name}, Doğruluk: %{best_complex_acc*100:.2f})",
        "Oranges",
        RESULTS_DIR / "confusion_matrix_complex.png",
    )

    rf_fitted: RandomForestClassifier = fitted_baselines["Random Forest (300)"]
    top_15_features = plot_feature_importance_colored(
        rf_fitted, feature_cols, RESULTS_DIR / "feature_importance.png"
    )

    # 11) Metrik Raporu (results/metrics_report.txt + summary_metrics.json)
    rep_plain = classification_report(y_test_plain, best_y_plain, target_names=class_names, digits=4)
    rep_complex = classification_report(y_test_complex, best_y_complex, target_names=class_names, digits=4)

    per_class_stats = []
    for cls_idx, cls_name in enumerate(class_names):
        cls_mask = y_test_complex == cls_idx
        cls_total = int(cls_mask.sum())
        cls_correct = int((best_y_complex[cls_mask] == y_test_complex[cls_mask]).sum())
        per_class_stats.append(
            {
                "class": cls_name,
                "support": cls_total,
                "correct": cls_correct,
                "complex_acc": cls_correct / max(cls_total, 1),
                "plain_f1": float(plain_f1_per_cls[cls_idx]),
                "complex_f1": float(complex_f1_per_cls[cls_idx]),
            }
        )

    n_color = len(color_idx)
    n_shape = len(shape_idx)
    n_texture = len(texture_idx)

    report_lines = [
        "========================================================================================",
        "YAPRAK GÖRÜNTÜLERİNDEN BİTKİ TANIMA SİSTEMİ — GELİŞTİRİLMİŞ KLASİK, DERİN+ML & HİBRİT RAPOR",
        "========================================================================================",
        f"Toplam Görsel Sayısı         : {len(all_records)}",
        f"Eğitim Seti (%80 Orijinal)   : {len(train_records)} -> Fotometrik Artırma ile {len(train_aug_items)} örnek (+{AUG_VARIANTS_PER_TRAIN}x)",
        f"Test Seti (%20 Dokunulmamış) : {len(test_records)} (Düz + Beton/Toprak ikiz değerlendirme)",
        f"Karmaşık Test Dağılımı       : Beton={int(concrete_mask.sum())}, Toprak={int(soil_mask.sum())}",
        f"Sınıf Sayısı                 : {len(class_names)} ({', '.join(class_names)})",
        f"Klasik Öznitelik Sayısı      : {len(feature_cols)} (Renk: {n_color}, Şekil: {n_shape}, Doku: {n_texture})",
        f"Derin Öznitelik Boyutu       : {'1280 (MobileNetV2, L2-normalize)' if use_deep else 'Devre Dışı'}",
        f"Önerilen Ana Model           : {best_model_name} (Ağırlıklar: Klasik={HYBRID_CLASSICAL_WEIGHT:.2f}, Derin={HYBRID_DEEP_WEIGHT:.2f})",
        f"Ana Model Düz Test Doğruluğu : %{best_plain_acc*100:.2f}",
        f"Ana Model Beton/Toprak Doğr. : %{best_complex_acc*100:.2f} (Beton: %{concrete_acc*100:.2f} | Toprak: %{soil_acc*100:.2f})",
        "",
        "----------------------------------------------------------------------------------------",
        "1. MODEL KARŞILAŞTIRMASI (Sızıntısız 5-Fold CV | Düz Zemin Test | Beton/Toprak Test)",
        "----------------------------------------------------------------------------------------",
        f"{'Model':<32} | {'5-Fold CV':<16} | {'Düz Test':<9} | {'Düz F1':<8} | {'Beton/Topr.':<11} | {'Karm. F1':<8}",
        "-" * 98,
    ]
    for r in model_results:
        cv_str = f"%{float(r['cv_mean'])*100:.2f} ± {float(r['cv_std'])*100:.2f}"
        report_lines.append(
            f"{str(r['model']):<32} | {cv_str:<16} | %{float(r['plain_test_acc'])*100:<8.2f} | "
            f"%{float(r['plain_macro_f1'])*100:<7.2f} | %{float(r['complex_test_acc'])*100:<10.2f} | "
            f"%{float(r['complex_macro_f1'])*100:<7.2f}"
        )

    report_lines.extend(
        [
            "",
            "----------------------------------------------------------------------------------------",
            "2. ABLASYON ANALİZİ (Sızıntısız 5-Fold CV | Düz Zemin Test | Beton/Toprak Test)",
            "----------------------------------------------------------------------------------------",
            f"{'Öznitelik / Yöntem Grubu':<38} | {'5-Fold CV':<16} | {'Düz Test':<9} | {'Beton/Toprak':<12}",
            "-" * 86,
        ]
    )
    for r in ablation_results:
        cv_str = f"%{float(r['cv_mean'])*100:.2f} ± {float(r['cv_std'])*100:.2f}"
        report_lines.append(
            f"{str(r['report_label']):<38} | {cv_str:<16} | %{float(r['plain_test_acc'])*100:<8.2f} | "
            f"%{float(r['complex_test_acc'])*100:<11.2f}"
        )

    report_lines.extend(
        [
            "",
            "----------------------------------------------------------------------------------------",
            f"3. SINIF BAZLI PERFORMANS RAPORU — DÜZ ZEMİN TEST SETİ ({best_model_name})",
            "----------------------------------------------------------------------------------------",
            rep_plain,
            "----------------------------------------------------------------------------------------",
            f"4. SINIF BAZLI PERFORMANS RAPORU — BETON/TOPRAK TEST SETİ ({best_model_name})",
            "----------------------------------------------------------------------------------------",
            rep_complex,
            "----------------------------------------------------------------------------------------",
            "5. RANDOM FOREST EN ÖNEMLİ İLK 15 GELİŞTİRİLMİŞ KLASİK ÖZNİTELİK",
            "----------------------------------------------------------------------------------------",
        ]
    )
    for rank, (fname, imp) in enumerate(top_15_features, start=1):
        report_lines.append(f"  {rank:2d}. {fname:<30s} : {imp:.4f}")

    (RESULTS_DIR / "metrics_report.txt").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"[OK] Kaydedildi: {RESULTS_DIR / 'metrics_report.txt'}")

    summary_json = {
        "total_samples": len(all_records),
        "train_samples_orig": len(train_records),
        "train_samples_augmented": len(train_aug_items),
        "test_samples": len(test_records),
        "concrete_samples": int(concrete_mask.sum()),
        "soil_samples": int(soil_mask.sum()),
        "concrete_acc": concrete_acc,
        "soil_acc": soil_acc,
        "best_model": best_model_name,
        "hybrid_weights": {"classical": HYBRID_CLASSICAL_WEIGHT, "deep": HYBRID_DEEP_WEIGHT},
        "classes": class_names,
        "n_classical_features": len(feature_cols),
        "deep_enabled": use_deep,
        "model_results": [
            {k: v for k, v in r.items() if k != "short_name"} for r in model_results
        ],
        "ablation_results": [
            {k: v for k, v in r.items() if k != "plot_label"} for r in ablation_results
        ],
        "per_class_stats": per_class_stats,
        "top_15_features": [{"feature": f, "importance": v} for f, v in top_15_features],
    }
    (RESULTS_DIR / "summary_metrics.json").write_text(
        json.dumps(summary_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("[OK] Tüm eğitim, değerlendirme ve grafik üretimi başarıyla tamamlandı!")


if __name__ == "__main__":
    main()
