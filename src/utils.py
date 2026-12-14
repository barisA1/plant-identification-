"""Yardımcı görüntü işleme ve Unicode dosya I/O fonksiyonları."""

from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Union

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def imread_unicode(
    path: Union[str, Path], flags: int = cv2.IMREAD_COLOR
) -> np.ndarray:
    """Türkçe veya Unicode karakter içeren yollardan güvenli görüntü okur."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Görüntü dosyası bulunamadı: {file_path}")

    data = np.fromfile(str(file_path), dtype=np.uint8)
    if data.size == 0:
        raise ValueError(f"Görüntü dosyası boş: {file_path}")

    img = cv2.imdecode(data, flags)
    if img is None:
        raise ValueError(f"Görüntü çözümlenemedi (bozuk veya desteklenmeyen format): {file_path}")
    return img


def imwrite_unicode(
    path: Union[str, Path],
    img: np.ndarray,
    params: Optional[Sequence[int]] = None,
) -> bool:
    """Türkçe veya Unicode karakter içeren yollara güvenli görüntü yazar."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    ext = file_path.suffix if file_path.suffix else ".png"
    encode_params = list(params) if params is not None else []
    success, encoded = cv2.imencode(ext, img, encode_params)
    if not success:
        raise IOError(f"Görüntü kodlanamadı ({ext}): {file_path}")

    encoded.tofile(str(file_path))
    return True


def resize_max(img: np.ndarray, max_dim: int = 450) -> np.ndarray:
    """En-boy oranını koruyarak görüntünün en uzun kenarını en fazla max_dim yapar."""
    if img is None or img.size == 0:
        raise ValueError("Geçersiz (boş) görüntü.")

    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return img.copy()

    scale = max_dim / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def list_images(
    directory: Union[str, Path], recursive: bool = False
) -> List[Path]:
    """Belirtilen klasördeki desteklenen görüntü dosyalarını sıralı döndürür."""
    base = Path(directory)
    if not base.exists():
        return []

    iterator: Iterable[Path] = base.rglob("*") if recursive else base.iterdir()
    files = [
        p
        for p in iterator
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(files)
