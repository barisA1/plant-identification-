# AGENTS.md — Proje Kuralları ve Çalıştırma Rehberi

## Proje Özeti
**Yaprak Görüntülerinden Renk, Şekil ve Doku Örüntülerine Dayalı Bitki Tanıma Sistemi**
Klasik görüntü işleme (OpenCV, scikit-image) ve klasik makine öğrenmesi (scikit-learn) yöntemleriyle yaprak görüntülerinden bitki türü tanıma hattı.

## Kesin Teknik Kurallar
1. **Derin öğrenme kullanılmaz:** TensorFlow, PyTorch vb. kütüphaneler kurulmaz ve kullanılmaz. Yalnızca klasik görüntü işleme ve klasik ML yöntemleri kullanılır.
2. **Başsız (Headless) grafik üretimi:** Otomatik çalıştırılan tüm analiz/eğitim scriptlerinde `matplotlib.use("Agg")` kullanılır; `plt.show()` veya `cv2.imshow()` çağrılmaz. Çıktılar `results/` klasörüne PNG olarak kaydedilir. (Yalnızca manuel etiketleme için tasarlanan `src/label_tool.py` OpenCV penceresi açar.)
3. **Unicode (Türkçe karakter) dosya yolu güvenliği:** Tüm görüntü okuma/yazma işlemleri `src/utils.py` içindeki `imread_unicode` (`np.fromfile` + `cv2.imdecode`) ve `imwrite_unicode` (`cv2.imencode` + `.tofile`) üzerinden yapılır.
4. **Sanal ortam zorunluluğu:** Tüm komutlar yerel `venv` üzerinden çalıştırılır (`venv\Scripts\python` veya `venv/bin/python`).

## Klasör Yapısı
- `data/01_raw_unlabeled/` — Ham etiketlenmemiş örnek görseller
- `data/02_labeled/` — Sınıf klasörlerine ayrılmış etiketli ham görseller
- `data/03_masks/` — İkili (binary) yaprak maskeleri
- `data/04_segmented/` — Arka planı temizlenmiş renkli yaprak görselleri
- `models/` — Eğitilmiş en iyi model (`best_model.pkl`) ve etiket kodlayıcı (`label_encoder.pkl`)
- `results/` — Öznitelik tablosu (`features.csv`), metrik raporu (`metrics_report.txt`) ve tüm grafikler
- `src/` — Tüm Python kaynak kodları

## Çalıştırma Komutları (Windows PowerShell)
```powershell
# 1. Veri setini indir ve hazırla
venv\Scripts\python src/prepare_dataset.py

# 2. Eşikleme yöntemlerini karşılaştır
venv\Scripts\python src/threshold_lab.py

# 3. Tüm veri setine segmentasyon uygula
venv\Scripts\python src/apply_threshold.py

# 4. Renk, şekil ve doku özniteliklerini çıkar (56 öznitelik)
venv\Scripts\python src/feature_extraction.py

# 5. Modelleri eğit, ablasyon çalışmasını çalıştır ve raporları üret
venv\Scripts\python src/train.py

# 6. Tek bir görsel üzerinde tahmin yap
venv\Scripts\python src/predict.py <gorsel_yolu> --save results/sample_prediction.png

# (İsteğe bağlı / Manuel) Yeni ham görselleri klavye ile etiketle
venv\Scripts\python src/label_tool.py
```
