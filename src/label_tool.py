"""Ham yaprak görsellerini klavye tuşlarıyla manuel etiketleme aracı.

Kullanım:
    venv\\Scripts\\python src/label_tool.py

Tuşlar:
    1-9, 0 : İlgili bitki sınıfına etiketle ve data/02_labeled/<sinif>/ altına kopyala
    s      : Mevcut görseli atla
    z      : Son etiketleme/atlama işlemini geri al
    q / ESC: Çıkış
"""

import csv
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

# Proje kök dizinini import yoluna ekle
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from utils import PROJECT_ROOT, imread_unicode, list_images, resize_max

RAW_DIR = PROJECT_ROOT / "data" / "01_raw_unlabeled"
LABELED_DIR = PROJECT_ROOT / "data" / "02_labeled"
LABELS_CSV = PROJECT_ROOT / "data" / "labels.csv"

DEFAULT_CLASSES = [
    "pubescent_bamboo",
    "chinese_horse_chestnut",
    "chinese_redbud",
    "true_indigo",
    "japanese_maple",
    "castor_aralia",
    "goldenrain_tree",
    "ginkgo",
    "tangerine",
    "southern_magnolia",
]


def discover_classes() -> List[str]:
    """data/02_labeled altındaki sınıf klasörlerini veya varsayılan sınıfları döndürür."""
    if LABELED_DIR.exists():
        existing = sorted([p.name for p in LABELED_DIR.iterdir() if p.is_dir()])
        if existing:
            return existing[:10]
    return DEFAULT_CLASSES[:10]


def load_labels_csv() -> List[Tuple[str, str]]:
    """Mevcut data/labels.csv kayıtlarını okur."""
    if not LABELS_CSV.exists():
        return []
    rows: List[Tuple[str, str]] = []
    with LABELS_CSV.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fname = row.get("filename", "").strip()
            lbl = row.get("label", "").strip()
            if fname and lbl:
                rows.append((fname, lbl))
    return rows


def save_labels_csv(rows: List[Tuple[str, str]]) -> None:
    """Etiket kayıtlarını data/labels.csv dosyasına yazar."""
    LABELS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with LABELS_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "label"])
        writer.writerows(rows)


def build_key_map(classes: List[str]) -> Dict[int, str]:
    """İlk 10 sınıf için 1-9 ve 0 tuş eşlemesini oluşturur."""
    keys = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"]
    return {ord(keys[i]): cls for i, cls in enumerate(classes[:10])}


def render_canvas(
    img: np.ndarray,
    filename: str,
    idx: int,
    total: int,
    classes: List[str],
    status_msg: str = "",
) -> np.ndarray:
    """Görüntü ve sağ tarafta sınıf/kısayol menüsünü birleştirir."""
    disp = resize_max(img, max_dim=600)
    h, w = disp.shape[:2]
    panel_w = 360
    canvas_h = max(h, 480)
    canvas = np.full((canvas_h, w + panel_w, 3), 30, dtype=np.uint8)
    canvas[:h, :w] = disp

    x0 = w + 15
    y = 30
    cv2.putText(
        canvas,
        f"Gorsel {idx + 1}/{total}",
        (x0, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )
    y += 26
    cv2.putText(
        canvas,
        filename[:32],
        (x0, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (180, 220, 255),
        1,
    )
    y += 32

    keys = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"]
    for i, cls in enumerate(classes[:10]):
        cv2.putText(
            canvas,
            f"[{keys[i]}] {cls}",
            (x0, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (180, 255, 180),
            1,
        )
        y += 26

    y += 14
    controls = [
        "[s] Atla (Skip)",
        "[z] Geri Al (Undo)",
        "[q] Cikis (Quit)",
    ]
    for ctrl in controls:
        cv2.putText(
            canvas,
            ctrl,
            (x0, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (120, 210, 255),
            1,
        )
        y += 26

    if status_msg:
        cv2.putText(
            canvas,
            status_msg[:36],
            (x0, canvas_h - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 220, 255),
            1,
        )

    return canvas


def main() -> None:
    classes = discover_classes()
    key_map = build_key_map(classes)
    images = list_images(RAW_DIR, recursive=False)

    if not images:
        print(f"Etiketlenecek görsel bulunamadı: {RAW_DIR}")
        return

    rows = load_labels_csv()
    already_labeled = {fname for fname, _ in rows}
    pending = [p for p in images if p.name not in already_labeled]

    if not pending:
        print("Tüm görseller zaten etiketlenmiş görünüyor.")
        return

    history: List[Dict[str, object]] = []
    idx = 0
    status_msg = ""
    window_name = "Bitki Yaprak Etiketleyici"

    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    try:
        while 0 <= idx < len(pending):
            img_path = pending[idx]
            img = imread_unicode(img_path)
            canvas = render_canvas(
                img, img_path.name, idx, len(pending), classes, status_msg
            )
            cv2.imshow(window_name, canvas)
            key = cv2.waitKey(0) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                print("Kullanıcı çıkış yaptı.")
                break

            if key in (ord("s"), ord("S")):
                history.append({"action": "skip", "idx": idx})
                status_msg = f"Atlandi: {img_path.name}"
                idx += 1
                continue

            if key in (ord("z"), ord("Z")):
                if not history:
                    status_msg = "Geri alinacak islem yok."
                    continue
                last = history.pop()
                if last["action"] == "label":
                    dst_path = Path(str(last["dst"]))
                    if dst_path.exists():
                        dst_path.unlink()
                    row_entry = (str(last["filename"]), str(last["label"]))
                    if row_entry in rows:
                        rows.remove(row_entry)
                        save_labels_csv(rows)
                idx = int(last["idx"])
                status_msg = "Son islem geri alindi."
                continue

            if key in key_map:
                label = key_map[key]
                dst_dir = LABELED_DIR / label
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst_path = dst_dir / img_path.name
                shutil.copy2(img_path, dst_path)

                rows.append((img_path.name, label))
                save_labels_csv(rows)
                history.append(
                    {
                        "action": "label",
                        "idx": idx,
                        "filename": img_path.name,
                        "label": label,
                        "dst": str(dst_path),
                    }
                )
                status_msg = f"Etiketlendi -> {label}"
                idx += 1
            else:
                status_msg = "Gecersiz tus."
    finally:
        cv2.destroyAllWindows()

    print(f"Etiketleme tamamlandı. Toplam CSV kaydı: {len(rows)}")


if __name__ == "__main__":
    main()
