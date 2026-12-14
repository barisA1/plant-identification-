"""Tek bir yaprak görseli üzerinde segmentasyon ve Klasik/Derin/Hibrit bitki türü tahmini."""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from advanced_segmentation import segment_leaf_auto
from deep_features import extract_deep_features, is_torch_available
from feature_extraction import extract_all_features
import model_utils  # noqa: F401 — joblib pickle sınıfları için gerekli
from utils import PROJECT_ROOT, imread_unicode, resize_max

MODELS_DIR = PROJECT_ROOT / "models"
LOW_CONFIDENCE_THRESHOLD = 0.35
LOW_CONFIDENCE_WARNING = (
    "Uyarı: Düşük güven — bu yaprak eğitimdeki 10 tür dışında olabilir"
)


def load_artifacts(method: str = "hybrid"):
    """Seçilen yönteme uygun eğitilmiş modeli, etiket kodlayıcıyı ve klasik sütun listesini yükler."""
    method_norm = method.strip().lower()
    if method_norm not in {"hybrid", "classical", "deep"}:
        raise ValueError(
            f"Geçersiz tahmin yöntemi: {method}. ('hybrid', 'classical', 'deep')"
        )

    le_path = MODELS_DIR / "label_encoder.pkl"
    cols_path = MODELS_DIR / "feature_columns.json"
    if not le_path.exists() or not cols_path.exists():
        raise FileNotFoundError(
            "Model dosyaları bulunamadı. Önce 'venv\\Scripts\\python src/train.py' çalıştırın."
        )

    le = joblib.load(le_path)
    feature_cols: List[str] = json.loads(cols_path.read_text(encoding="utf-8"))

    if method_norm == "classical":
        model_path = MODELS_DIR / "classical_model.pkl"
        if not model_path.exists():
            model_path = MODELS_DIR / "best_model.pkl"
        model = joblib.load(model_path)
        return model, le, feature_cols, "classical"

    if method_norm == "deep":
        if not is_torch_available():
            raise RuntimeError(
                "PyTorch/TorchVision kurulu değil; '--method deep' kullanılamaz. '--method classical' deneyin."
            )
        model_path = MODELS_DIR / "deep_ml_model.pkl"
        if not model_path.exists():
            raise FileNotFoundError(f"Derin+ML modeli bulunamadı: {model_path}")
        model = joblib.load(model_path)
        return model, le, feature_cols, "deep"

    # Varsayılan: hybrid
    hybrid_path = MODELS_DIR / "best_model.pkl"
    if not hybrid_path.exists():
        raise FileNotFoundError(f"Hibrit model bulunamadı: {hybrid_path}")
    model = joblib.load(hybrid_path)

    if isinstance(model, model_utils.HybridLeafClassifier):
        if not is_torch_available():
            print(
                "[WARN] PyTorch erişilemediği için hibrit modelin klasik alt modeline düşülüyor."
            )
            return model.classical_model, le, feature_cols, "classical"
        return model, le, feature_cols, "hybrid"

    return model, le, feature_cols, "classical"


def select_roi_interactive(bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """OpenCV selectROI penceresi ile kullanıcının yaprak etrafına kutu çizmesini sağlar."""
    resized = resize_max(bgr, max_dim=450)
    window_title = "Yaprak ROI Secimi (ENTER/SPACE: Onayla, C: Iptal)"
    roi = cv2.selectROI(window_title, resized, showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()

    x, y, w, h = [int(v) for v in roi]
    if w > 0 and h > 0:
        return (x, y, w, h)
    return None


def predict_image(
    image_path: Path,
    mode: str = "auto",
    method: str = "hybrid",
    roi: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[str, float]], str, str, bool]:
    """Görseli segmente eder, kanonik öznitelikleri çıkarır ve Top-3 tahmini döndürür."""
    model, le, feature_cols, used_method = load_artifacts(method=method)
    bgr = imread_unicode(image_path, cv2.IMREAD_COLOR)

    orig_resized, segmented, mask, _contour, used_mode = segment_leaf_auto(
        bgr, mode=mode, roi=roi
    )

    if used_method == "classical":
        feat_dict = extract_all_features(segmented, mask)
        x_cls = np.array([[feat_dict[c] for c in feature_cols]], dtype=np.float64)
        probs = model.predict_proba(x_cls)[0]
    elif used_method == "deep":
        x_deep = extract_deep_features(segmented, mask).reshape(1, -1).astype(np.float64)
        probs = model.predict_proba(x_deep)[0]
    else:
        feat_dict = extract_all_features(segmented, mask)
        x_cls = np.array([[feat_dict[c] for c in feature_cols]], dtype=np.float64)
        x_deep = extract_deep_features(segmented, mask).reshape(1, -1).astype(np.float64)
        probs = model.predict_proba_split(x_cls, x_deep)[0]

    top_indices = np.argsort(probs)[::-1][:3]
    top_preds = [
        (str(le.inverse_transform([idx])[0]), float(probs[idx]))
        for idx in top_indices
    ]
    low_confidence = top_preds[0][1] < LOW_CONFIDENCE_THRESHOLD
    return orig_resized, mask, segmented, top_preds, used_mode, used_method, low_confidence


def save_prediction_figure(
    image_path: Path,
    orig_bgr: np.ndarray,
    mask: np.ndarray,
    seg_bgr: np.ndarray,
    top_preds: List[Tuple[str, float]],
    used_mode: str,
    used_method: str,
    low_confidence: bool,
    save_path: Path,
) -> None:
    """Orijinal | Maske | Segmente Yaprak + Top-3 Tahmin görselini temiz beyaz arka planla kaydeder."""
    orig_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)
    seg_rgb = cv2.cvtColor(seg_bgr, cv2.COLOR_BGR2RGB)
    mode_label = (
        "plain — Otsu/Lab" if used_mode == "plain" else "complex — GrabCut"
    )
    method_labels = {
        "hybrid": "Hibrit (Klasik + MobileNetV2)",
        "classical": "Geliştirilmiş Klasik Ensemble",
        "deep": "Derin Öznitelik (MobileNetV2 + ML)",
    }
    method_display = method_labels.get(used_method, used_method)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.8), dpi=200, facecolor="white")
    for ax in axes:
        ax.set_facecolor("white")

    axes[0].imshow(orig_rgb)
    axes[0].set_title(
        f"Orijinal\n({image_path.name})", fontsize=11, fontweight="bold"
    )
    axes[0].axis("off")

    axes[1].imshow(mask, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title(
        f"Maske\n(Mod: {mode_label})", fontsize=11, fontweight="bold"
    )
    axes[1].axis("off")

    axes[2].imshow(seg_rgb)
    best_cls, best_prob = top_preds[0]
    pred_lines = [
        f"{i + 1}. {cls.replace('_', ' ').title()}: %{prob * 100:.2f}"
        for i, (cls, prob) in enumerate(top_preds)
    ]
    title_color = "#B7410E" if low_confidence else "#1B4F72"
    axes[2].set_title(
        f"Segmente Yaprak + Tahmin\nEn Olası: {best_cls.replace('_', ' ').title()} (%{best_prob * 100:.1f})",
        fontsize=11,
        fontweight="bold",
        color=title_color,
    )
    axes[2].axis("off")

    box_text = "\n".join(pred_lines)
    if low_confidence:
        box_text += f"\n\n{LOW_CONFIDENCE_WARNING}"

    box_face = "#FDEDEC" if low_confidence else "#EBF5FB"
    box_edge = "#C0392B" if low_confidence else "#2980B9"
    axes[2].text(
        0.5,
        -0.06,
        box_text,
        transform=axes[2].transAxes,
        ha="center",
        va="top",
        fontsize=9.5,
        fontweight="bold",
        color="#7B241C" if low_confidence else "#154360",
        bbox=dict(
            boxstyle="round,pad=0.5",
            facecolor=box_face,
            edgecolor=box_edge,
            linewidth=1.3,
        ),
    )

    fig.suptitle(
        f"Bitki Türü Tahmin Sonucu — Yöntem: {method_display} | Segmentasyon: {used_mode}",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Tahmin görseli kaydedildi: {save_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tek bir yaprak görselinden (düz veya karmaşık arka plan) bitki türünü tahmin eder."
    )
    parser.add_argument(
        "image_path", type=str, help="Tahmin edilecek yaprak görselinin yolu"
    )
    parser.add_argument(
        "--method",
        type=str,
        choices=["hybrid", "classical", "deep"],
        default="hybrid",
        help="Sınıflandırma yöntemi: hybrid (varsayılan), classical veya deep",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["auto", "plain", "complex"],
        default="auto",
        help="Segmentasyon modu: auto (varsayılan), plain (Otsu/Lab) veya complex (GrabCut)",
    )
    parser.add_argument(
        "--roi",
        action="store_true",
        help="OpenCV penceresi açarak kullanıcıdan yaprak etrafında ROI kutusu seçmesini ister",
    )
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Tahmin görselinin kaydedileceği PNG yolu (ör. results/real_photo_test_yaprak3.png)",
    )
    args = parser.parse_args()

    img_path = Path(args.image_path)
    roi_box: Optional[Tuple[int, int, int, int]] = None
    if args.roi:
        bgr_preview = imread_unicode(img_path, cv2.IMREAD_COLOR)
        roi_box = select_roi_interactive(bgr_preview)
        if roi_box is None:
            print("[WARN] ROI seçimi iptal edildi; otomatik segmentasyon kullanılacak.")
        else:
            print(f"[INFO] Seçilen ROI kutusu (450px ölçeğinde): {roi_box}")

    (
        orig_bgr,
        mask,
        seg_bgr,
        top_preds,
        used_mode,
        used_method,
        low_confidence,
    ) = predict_image(
        img_path, mode=args.mode, method=args.method, roi=roi_box
    )

    print("\n====================================================")
    print(f"Görsel            : {img_path}")
    print(f"Yöntem            : {used_method}")
    print(f"Segmentasyon Modu : {used_mode}")
    print("En Olası 3 Bitki Sınıfı:")
    for rank, (cls_name, prob) in enumerate(top_preds, start=1):
        print(f"  {rank}. {cls_name:<24s} -> %{prob * 100:6.2f}")
    if low_confidence:
        print(f"  [!] {LOW_CONFIDENCE_WARNING}")
    print("====================================================\n")

    if args.save:
        save_prediction_figure(
            img_path,
            orig_bgr,
            mask,
            seg_bgr,
            top_preds,
            used_mode,
            used_method,
            low_confidence,
            Path(args.save),
        )


if __name__ == "__main__":
    main()
