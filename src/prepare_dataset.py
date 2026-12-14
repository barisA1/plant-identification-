"""Flavia Leaf Dataset indirme, 10 sınıf seçimi ve veri klasörlerini hazırlama scripti."""

import csv
import random
import re
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from utils import IMAGE_EXTENSIONS, PROJECT_ROOT, imread_unicode, imwrite_unicode

RAW_UNLABELED_DIR = PROJECT_ROOT / "data" / "01_raw_unlabeled"
LABELED_DIR = PROJECT_ROOT / "data" / "02_labeled"
LABELS_CSV = PROJECT_ROOT / "data" / "labels.csv"
RESULTS_DIR = PROJECT_ROOT / "results"

# Resmi Flavia Leaf Dataset (Wu et al., 2007) numara aralıklarından
# birbirinden belirgin yaprak şekillerine sahip 10 bitki türü:
FLAVIA_10_CLASSES: List[Tuple[str, int, int]] = [
    ("pubescent_bamboo", 1001, 1059),      # İnce uzun mızrak (bambu)
    ("chinese_redbud", 1123, 1194),        # Kalp şekilli (kordat)
    ("japanese_maple", 1268, 1323),        # Derin parçalı yıldız (Japon akçaağacı)
    ("castor_aralia", 1386, 1437),         # Geniş loblu testere kenarlı
    ("deodar", 2347, 2423),                # İğne yaprak demeti (sedir)
    ("ginkgo", 2424, 2485),                # Yelpaze şekilli (ginkgo)
    ("oleander", 2547, 2612),              # Uzun şeritsi/mızraksı (zakkum)
    ("trident_maple", 3282, 3334),         # Üç loblu akçaağaç
    ("southern_magnolia", 3390, 3446),     # Geniş oval parlak (manolya)
    ("chinese_tulip_tree", 3511, 3563),    # Lale/eyer şekilli loblu yaprak
]

CANDIDATE_DATASETS = [
    "gauravneupane/flavia-dataset",
    "ayushspai/flavia-leaves-dataset",
    "saurabhshahane/flavia-leaf-dataset",
    "csafrit2/plant-leaves-for-image-classification",
]


def download_dataset() -> Path:
    """kagglehub ile Flavia veri setini (veya erişilemezse alternatifi) indirir."""
    import kagglehub

    last_err: Optional[Exception] = None
    for slug in CANDIDATE_DATASETS:
        try:
            print(f"[INFO] Kaggle veri seti indiriliyor: {slug}")
            path_str = kagglehub.dataset_download(slug)
            dl_path = Path(path_str)
            if dl_path.exists():
                print(f"[OK] İndirildi: {dl_path}")
                return dl_path
        except Exception as exc:
            print(f"[WARN] {slug} indirilemedi: {exc}")
            last_err = exc

    raise RuntimeError(f"Hiçbir aday veri seti indirilemedi. Son hata: {last_err}")


def find_all_images(root: Path) -> List[Path]:
    """İndirilen dizin altındaki tüm görsel dosyalarını döndürür."""
    return sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def map_flavia_id_to_class(img_path: Path) -> Optional[str]:
    """Dosya adındaki sayısal ID'yi resmi Flavia 10 sınıfına eşler."""
    match = re.search(r"(\d{4})", img_path.stem)
    if not match:
        return None
    img_id = int(match.group(1))
    for cls_name, start_id, end_id in FLAVIA_10_CLASSES:
        if start_id <= img_id <= end_id:
            return cls_name
    return None


def collect_by_subfolders(all_images: List[Path]) -> Dict[str, List[Path]]:
    """Görsellerin ebeveyn klasörlerine göre gruplar."""
    groups: Dict[str, List[Path]] = {}
    for p in all_images:
        parent_name = p.parent.name.strip()
        groups.setdefault(parent_name, []).append(p)
    return groups


def sanitize_class_name(name: str) -> str:
    """Klasör adını temiz küçük harf ASCII/altçizgi formatına çevirir."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
    return cleaned or "unknown_class"


def select_10_classes(download_root: Path) -> Dict[str, List[Path]]:
    """İndirilen yapıyı inceleyip 10 bitki sınıfı ve görsel listesini döndürür."""
    all_images = find_all_images(download_root)
    if not all_images:
        raise RuntimeError(f"İndirilen klasörde hiç görsel bulunamadı: {download_root}")

    print(f"[INFO] İndirilen toplam görsel sayısı: {len(all_images)}")

    # 1) Önce sınıf klasörlerine ayrılmış mı kontrol et
    folder_groups = collect_by_subfolders(all_images)
    valid_class_dirs = {
        k: v for k, v in folder_groups.items() if len(v) >= 20
    }

    # Önce Flavia numara aralıklarını dene: eğer klasörler sınıf bazlı değilse (ör. tek "Leaves" klasörü)
    # veya klasör sayısı < 10 ise numaralı eşlemeyi kullan.
    flavia_mapped: Dict[str, List[Path]] = {}
    for img_path in all_images:
        cls_name = map_flavia_id_to_class(img_path)
        if cls_name is not None:
            flavia_mapped.setdefault(cls_name, []).append(img_path)

    if len(valid_class_dirs) >= 10:
        print(f"[INFO] {len(valid_class_dirs)} sınıf klasörü bulundu. 10 belirgin sınıf seçiliyor...")
        # Eğer klasör adları sayısal/Flavia isimleri ise veya doğrudan isimliyse çeşitlilik için sıralı/tercihli seç
        preferred_keywords = [
            "bamboo", "redbud", "maple", "ginkgo", "deodar",
            "oleander", "magnolia", "tulip", "aralia", "poplar",
            "mango", "lemon", "basil", "guava", "jamun", "chinar", "alstonia", "arjun", "bael", "jatropha",
        ]
        sorted_dirs = sorted(valid_class_dirs.keys())
        chosen_keys: List[str] = []

        for kw in preferred_keywords:
            for k in sorted_dirs:
                if kw in k.lower() and k not in chosen_keys:
                    chosen_keys.append(k)
                    break
            if len(chosen_keys) == 10:
                break

        # Eksik kalırsa en dengeli örnek sayısına sahip diğer klasörlerden tamamla
        if len(chosen_keys) < 10:
            remaining = [k for k in sorted_dirs if k not in chosen_keys]
            # Eşit aralıklı örnekleme ile 10'a tamamla
            step = max(1, len(remaining) // max(1, (10 - len(chosen_keys))))
            for k in remaining[::step]:
                if len(chosen_keys) == 10:
                    break
                chosen_keys.append(k)
            for k in remaining:
                if len(chosen_keys) == 10:
                    break
                if k not in chosen_keys:
                    chosen_keys.append(k)

        selected: Dict[str, List[Path]] = {}
        for k in chosen_keys[:10]:
            selected[sanitize_class_name(k)] = sorted(valid_class_dirs[k])
        return selected

    if len(flavia_mapped) == 10 and all(len(v) >= 20 for v in flavia_mapped.values()):
        print("[INFO] Tek klasör/numaralı Flavia yapısı tespit edildi. Resmi Flavia ID aralıkları kullanılıyor.")
        return {cls_name: sorted(flavia_mapped[cls_name]) for cls_name, _, _ in FLAVIA_10_CLASSES}

    raise RuntimeError(
        f"Veri seti yapısı 10 sınıfa eşlenemedi. Bulunan klasörler: {list(folder_groups.keys())[:15]}, "
        f"Flavia ID eşleşen sınıf sayısı: {len(flavia_mapped)}"
    )


def clear_directory_contents(directory: Path) -> None:
    """Hedef klasör içindeki eski dosyaları temizler."""
    if directory.exists():
        for item in directory.iterdir():
            if item.is_dir():
                shutil.rmtree(item)
            else:
                item.unlink()
    directory.mkdir(parents=True, exist_ok=True)


def plot_class_distribution(class_counts: Dict[str, int], save_path: Path) -> None:
    """Sınıf başına görsel sayılarını gösteren çubuk grafiği kaydeder."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    labels = list(class_counts.keys())
    counts = [class_counts[k] for k in labels]

    fig, ax = plt.subplots(figsize=(11, 6), dpi=200)
    palette = sns.color_palette("viridis", n_colors=len(labels))
    bars = ax.barh(labels, counts, color=palette, edgecolor="black", linewidth=0.6)

    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_width() + 0.8,
            bar.get_y() + bar.get_height() / 2.0,
            str(count),
            va="center",
            ha="left",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_xlabel("Görsel Sayısı", fontsize=11, fontweight="bold")
    ax.set_ylabel("Bitki Sınıfı", fontsize=11, fontweight="bold")
    ax.set_title(
        f"Seçilen 10 Bitki Sınıfının Veri Dağılımı (Toplam: {sum(counts)} Görsel)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlim(0, max(counts) * 1.15)
    ax.invert_yaxis()
    plt.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Sınıf dağılım grafiği kaydedildi: {save_path}")


def main() -> None:
    random.seed(42)
    download_root = download_dataset()
    selected = select_10_classes(download_root)

    clear_directory_contents(LABELED_DIR)
    clear_directory_contents(RAW_UNLABELED_DIR)

    csv_rows: List[Tuple[str, str]] = []
    class_counts: Dict[str, int] = {}

    for cls_name, img_paths in selected.items():
        cls_dir = LABELED_DIR / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)

        valid_copied: List[Path] = []
        for idx, src_path in enumerate(img_paths):
            # Görüntünün okunabilirliğini Unicode güvenli fonksiyonla doğrula
            try:
                img = imread_unicode(src_path)
            except Exception as exc:
                print(f"[WARN] Bozuk görsel atlandı ({src_path}): {exc}")
                continue

            ext = src_path.suffix.lower()
            if ext not in {".jpg", ".jpeg", ".png"}:
                ext = ".jpg"
                dst_name = f"{cls_name}_{idx + 1:04d}{ext}"
                dst_path = cls_dir / dst_name
                imwrite_unicode(dst_path, img)
            else:
                dst_name = f"{cls_name}_{src_path.stem}{ext}"
                dst_path = cls_dir / dst_name
                shutil.copy2(src_path, dst_path)

            valid_copied.append(dst_path)
            csv_rows.append((f"{cls_name}/{dst_name}", cls_name))

        class_counts[cls_name] = len(valid_copied)

        # Ham veri örneği olarak her sınıftan 5 görseli data/01_raw_unlabeled/ içine kopyala
        sample_count = min(5, len(valid_copied))
        sample_files = random.sample(valid_copied, sample_count)
        for sample_path in sample_files:
            shutil.copy2(sample_path, RAW_UNLABELED_DIR / sample_path.name)

    LABELS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with LABELS_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "label"])
        writer.writerows(csv_rows)

    print(f"[OK] data/labels.csv oluşturuldu ({len(csv_rows)} kayıt).")
    print("[INFO] Sınıf başına görsel sayıları:")
    for cls_name, cnt in class_counts.items():
        print(f"  - {cls_name:22s}: {cnt}")

    plot_class_distribution(class_counts, RESULTS_DIR / "class_distribution.png")


if __name__ == "__main__":
    main()
