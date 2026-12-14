"""Ön eğitimli MobileNetV2 tabanlı L2-normalize derin yaprak öznitelik çıkarıcı."""

import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from feature_extraction import canonicalize_leaf, normalize_leaf_illumination
from utils import PROJECT_ROOT

TORCH_CACHE_DIR = PROJECT_ROOT / "models" / "torch_cache"
DEEP_INPUT_SIZE = 224
DEEP_EMBED_DIM = 1280

# ImageNet kanal normalizasyon sabitleri (RGB)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

# Siyah + nötr gri arka plan varyasyonları (arka plan geçiş kontrastına dayanıklılık)
CANONICAL_BG_COLORS: Tuple[Tuple[int, int, int], ...] = (
    (0, 0, 0),
    (185, 185, 185),
)

_MODEL_CACHE = None


def is_torch_available() -> bool:
    """PyTorch ve TorchVision paketlerinin kurulu olup olmadığını döndürür."""
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
        return True
    except ImportError:
        return False


def _get_mobilenet_backbone():
    """MobileNetV2 öznitelik çıkarıcısını (sınıflandırma başlığı olmadan) tek seferde yükler."""
    global _MODEL_CACHE
    if _MODEL_CACHE is not None:
        return _MODEL_CACHE

    import torch
    import torch.nn as nn
    from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

    TORCH_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str(TORCH_CACHE_DIR))

    base = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
    # Sınıflandırma başlığını çıkar: features + global average pooling -> 1280 boyutlu vektör
    backbone = nn.Sequential(
        base.features,
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(1),
    )
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)

    _MODEL_CACHE = backbone
    return _MODEL_CACHE


def _bgr_to_normalized_chw(bgr_224: np.ndarray) -> np.ndarray:
    """224x224 BGR görüntüyü ImageNet normalize edilmiş (3, 224, 224) float32 tensöre çevirir."""
    rgb = cv2.cvtColor(bgr_224, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    chw = np.transpose(rgb, (2, 0, 1))
    return (chw - IMAGENET_MEAN) / IMAGENET_STD


def _prepare_canonical_views(
    segmented_bgr: np.ndarray,
    mask: np.ndarray,
    dual_bg: bool = True,
) -> List[np.ndarray]:
    """Segmente yapraktan siyah ve nötr gri arka planlı kanonik 224x224 görünümler üretir."""
    # Önce siyah tuval üzerinde kanonik kırp + hafif aydınlatma normalizasyonu uygula
    canon_bgr, canon_mask = canonicalize_leaf(
        segmented_bgr, mask, size=DEEP_INPUT_SIZE, pad_ratio=0.08, bg_color=(0, 0, 0)
    )
    norm_bgr = normalize_leaf_illumination(canon_bgr, canon_mask)
    fg_bool = canon_mask > 0

    bg_list = CANONICAL_BG_COLORS if dual_bg else (CANONICAL_BG_COLORS[0],)
    views: List[np.ndarray] = []
    for bg_col in bg_list:
        canvas = np.full((DEEP_INPUT_SIZE, DEEP_INPUT_SIZE, 3), bg_col, dtype=np.uint8)
        canvas[fg_bool] = norm_bgr[fg_bool]
        views.append(_bgr_to_normalized_chw(canvas))
    return views


def _l2_normalize(vec: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(vec, axis=axis, keepdims=True)
    return vec / np.maximum(norms, eps)


def extract_deep_features(
    segmented_bgr: np.ndarray,
    mask: np.ndarray,
    dual_bg: bool = True,
) -> np.ndarray:
    """Tek bir segmente yaprak görselinden L2-normalize 1280 boyutlu MobileNetV2 özniteliği çıkarır."""
    import torch

    backbone = _get_mobilenet_backbone()
    views = _prepare_canonical_views(segmented_bgr, mask, dual_bg=dual_bg)
    batch_np = np.stack(views, axis=0)
    batch_t = torch.from_numpy(batch_np)

    with torch.no_grad():
        feats = backbone(batch_t).cpu().numpy().astype(np.float32)

    feats = _l2_normalize(feats, axis=1)
    merged = np.mean(feats, axis=0)
    merged = _l2_normalize(merged, axis=0)
    return merged.astype(np.float32)


def extract_deep_features_batch(
    items: Sequence[Tuple[np.ndarray, np.ndarray]],
    batch_size: int = 32,
    dual_bg: bool = True,
) -> np.ndarray:
    """Çoklu (segmented_bgr, mask) çifti için toplu (batch) L2-normalize derin öznitelik çıkarır."""
    import torch

    if not items:
        return np.zeros((0, DEEP_EMBED_DIM), dtype=np.float32)

    backbone = _get_mobilenet_backbone()
    n_views = len(CANONICAL_BG_COLORS) if dual_bg else 1

    all_views: List[np.ndarray] = []
    for seg_bgr, msk in items:
        all_views.extend(_prepare_canonical_views(seg_bgr, msk, dual_bg=dual_bg))

    n_total = len(all_views)
    out_chunks: List[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, n_total, batch_size):
            chunk = np.stack(all_views[start : start + batch_size], axis=0)
            t = torch.from_numpy(chunk)
            f = backbone(t).cpu().numpy().astype(np.float32)
            out_chunks.append(f)

    all_feats = np.vstack(out_chunks)
    all_feats = _l2_normalize(all_feats, axis=1)
    grouped = all_feats.reshape(len(items), n_views, DEEP_EMBED_DIM)
    merged = np.mean(grouped, axis=1)
    merged = _l2_normalize(merged, axis=1)
    return merged.astype(np.float32)


def warmup_backbone() -> Optional[int]:
    """MobileNetV2 ağırlıklarını proje içi models/torch_cache klasörüne indirir/doğrular."""
    backbone = _get_mobilenet_backbone()
    import torch

    with torch.no_grad():
        dummy = torch.zeros((1, 3, DEEP_INPUT_SIZE, DEEP_INPUT_SIZE), dtype=torch.float32)
        out = backbone(dummy)
    return int(out.shape[1])


if __name__ == "__main__":
    dim = warmup_backbone()
    print(f"[OK] MobileNetV2 derin öznitelik çıkarıcı hazır (boyut={dim}, önbellek={TORCH_CACHE_DIR})")
