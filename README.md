# Yaprak Görüntülerinden Renk, Şekil ve Doku Örüntülerine Dayalı Bitki Tanıma Sistemi

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-G%C3%B6r%C3%BCnt%C3%BC%20%C4%B0%C5%9Fleme-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Klasik%20ML-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![PyTorch](https://img.shields.io/badge/MobileNetV2-Hibrit%20%C3%96znitelik-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)

Yaprak görüntülerinden **renk, şekil ve doku** örüntülerini klasik görüntü işleme (**OpenCV**, **scikit-image**), öznitelik mühendisliği (**81 kanonik öznitelik**) ve **hibrit makine öğrenmesi** (**Düzenlileştirilmiş Klasik Ensemble + MobileNetV2 + CappedPCA**) yaklaşımlarıyla birleştirerek **10 farklı bitki türünü** yüksek doğrulukla tanıyan uçtan uca bitki tanıma sistemi.

### Öne Çıkan Yetenekler

- **Çift Modlu Otomatik Segmentasyon:** Hem düz/laboratuvar zeminlerinde (**CIE Lab `a`-kanalı + Otsu**) hem de gerçekçi dış mekan **beton ve toprak** gibi karmaşık zeminlerde (**Excess Green + HSV yeşil maske + GrabCut + morfolojik filtreleme**) otomatik arka plan ayrıştırma ve isteğe bağlı etkileşimli `--roi` desteği.
- **Işık ve Ölçekten Bağımsız Kanonik Öznitelik Mühendisliği (81 Öznitelik):** `256×256` kanonik tuval, sönümlenmiş Gray World beyaz dengesi, CIE Lab `L`-kanalı CLAHE, dairesel Hue/Lab renk öznitelikleri, Fourier tanımlayıcıları, radyal kontur profili, dışbükeylik kusurları, maskeli GLCM ve çok ölçekli Uniform LBP.
- **Sızıntısız Eğitim & Fotometrik/Geometrik Artırma:** Dosya yolu düzeyinde %80/%20 katmanlı ayrım; yalnızca eğitim setine uygulanan **+4×** fotometrik, geometrik (döndürme, çevirme, perspektif eğimi) ve sentetik karmaşık zemin artırması (**604 → 3.020** eğitim örneği).
- **Yüksek Genelleme Performansı:** Dokunulmamış test setinde **Hibrit Model** ile hem **Düz Zemin** (**%99.34** doğruluk, **%99.50** Macro F1) hem de **Beton/Toprak Karmaşık Zemin** (**%99.34** doğruluk, **%99.51** Macro F1; Beton **%98.72**, Toprak **%100.00**) koşullarında tutarlı başarı.
- **Şeffaf Overfitting Analizi ve Düzenlileştirme:** 4 bileşenli Pandas tabanlı overfitting olasılığı skorlaması ve budama/PCA/kalibrasyon düzenlileştirmesi ile ezberleme riskinin sistem genelinde düşürülmesi (Hibrit Model: **%29.75 → %15.81**).
- **Unicode Dosya Yolu Güvenliği & Başsız (Headless) Raporlama:** Windows Türkçe karakterli dosya yollarında güvenli okuma/yazma (`imread_unicode` / `imwrite_unicode`) ve `Agg` arka ucu ile 250 DPI akademik grafik üretimi.

---

## 1. Proje Klasör Mimarisi

```text
bitki-tanima-sistemi/
├── AGENTS.md                        # Proje kuralları ve çalıştırma rehberi
├── README.md                        # Proje dokümantasyonu ve deneysel rapor
├── requirements.txt                 # Python bağımlılıkları
├── .gitignore                       # venv/, data/, models/ hariç; results/ takip edilir
├── src/
│   ├── utils.py                     # Unicode güvenli görsel I/O, yeniden boyutlandırma yardımcıları
│   ├── prepare_dataset.py           # Flavia veri setini indirme ve 10 sınıfı hazırlama
│   ├── expand_dataset_leafsnap.py   # Birebir botanik tür eşleşmeli Leafsnap genişletme (+148 görsel)
│   ├── label_tool.py                # Ham görseller için klavye tabanlı manuel etiketleme aracı
│   ├── threshold_lab.py             # Eşikleme yöntemleri (Global, Otsu, Adaptive, Lab-Otsu) kıyaslama
│   ├── apply_threshold.py           # Düz zemin segmentasyonu ve maske üretimi
│   ├── advanced_segmentation.py     # Otomatik zemin tespiti ve ExG + HSV + GrabCut segmentasyonu
│   ├── background_generator.py      # Sentetik beton ve toprak zemin + gerçekçi gölge üreteci
│   ├── feature_extraction.py        # Kanonik 81 klasik öznitelik (Renk: 21, Şekil: 35, Doku: 25)
│   ├── deep_features.py             # Çift arka planlı MobileNetV2 (1280-D L2-normalize) çıkarıcı
│   ├── model_utils.py               # ZScoreClipper, CappedPCA, Klasik/Derin/Hibrit modeller ve artırma
│   ├── evaluate_all.py              # Uçtan uca eğitim, 5-Fold CV, ablasyon ve 250 DPI grafik üretimi
│   ├── train.py                     # Ana eğitim giriş noktası (evaluate_all.py sarmalayıcısı)
│   ├── overfitting_analysis.py      # Pandas tabanlı 4 bileşenli overfitting analizi (öncesi/sonrası)
│   └── predict.py                   # Tek görsel üzerinde tahmin (hybrid / classical / deep, ROI)
├── data/                            # (Git dışı) Ham, etiketli, maskeli ve test verileri
│   ├── 01_raw_unlabeled/            # Etiketlenmemiş ham yaprak görselleri
│   ├── 02_labeled/                  # 10 bitki sınıfı klasörü (toplam 755 gerçek görsel)
│   ├── 03_masks/                    # İkili (binary) yaprak maskeleri
│   ├── 04_segmented/                # Arka planı temizlenmiş yaprak görselleri
│   └── 05_complex_test/             # Sentetik beton (78) ve toprak (73) test görselleri
├── models/                          # (Git dışı) Eğitilmiş modeller (best_model.pkl, classical_model.pkl vb.)
└── results/                         # (GitHub'da takip edilir) Tüm metrik raporları ve 250 DPI grafikler
    ├── metrics_report.txt           # Ayrıntılı metrik, ablasyon ve sınıf bazlı rapor
    ├── summary_metrics.json         # Makine tarafından okunabilir özet metrikler
    ├── overfitting_report_before.csv# Düzenlileştirme öncesi overfitting analizi tablosu
    ├── overfitting_report.csv       # Düzenlileştirme sonrası overfitting analizi tablosu
    ├── features.csv                 # Çıkarılan 81 klasik öznitelik tablosu
    ├── complex_test_features.csv    # Karmaşık zemin test öznitelikleri
    ├── *.png                        # Akademik analiz, karmaşıklık matrisi ve karşılaştırma grafikleri
    └── complex_examples/            # 10 bitki sınıfının her biri için Beton & Toprak örnek panelleri
```

---

## 2. Veri Seti ve Ön İşleme / Segmentasyon

### 2.1. Seçilen 10 Bitki Türü ve Veri Dağılımı

Veri seti, belirgin morfolojik çeşitlilik sunan **10 bitki türü** için **Flavia Leaf Dataset** (*Wu et al., 2007*; **607 görsel**) ile birebir aynı botanik türe sahip **Leafsnap** (*Kumar et al., 2012*; **148 gerçek lab/field görseli**) örneklerinin birleştirilmesiyle oluşturulmuştur (toplam **755** gerçek görsel). Leafsnap genişletmesinde (`src/expand_dataset_leafsnap.py`) yalnızca birebir botanik tür eşleşmeleri (*Acer palmatum*, *Ginkgo biloba*, *Magnolia grandiflora*, *Cedrus deodara*) alınmış; fiziksel örnek başına tek lab karesi ve 64-bit dHash yakın-kopya filtresi uygulanmıştır.

Dosya yolu düzeyinde katmanlı **%80 Eğitim (604)** / **%20 Test (151)** ayrımı yapılmıştır (`stratify=y, random_state=42`). Eğitim setindeki 604 orijinal örneğe yalnızca eğitim aşamasında **+4× artırma** (3 fotometrik/geometrik varyasyon + 1 sentetik karmaşık zemin varyasyonu) uygulanarak **3.020** eğitim örneği elde edilmiştir. Dokunulmamış **151** test yaprağı ise hem düz zeminde hem de **78 beton** + **73 toprak** karmaşık zemin üzerinde ikiz olarak değerlendirilmiştir.

| # | Bitki Sınıfı | Yaprak Morfolojisi / Botanik Tür | Flavia | Leafsnap | Eğitim (%80) | Test (%20) | Toplam |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | `castor_aralia` | Geniş loblu, testere kenarlı | 52 | 0 | 42 | 10 | 52 |
| 2 | `chinese_redbud` | Kalp şekilli (kordat) | 72 | 0 | 58 | 14 | 72 |
| 3 | `chinese_tulip_tree` | Lale/eyer şekilli loblu | 53 | 0 | 42 | 11 | 53 |
| 4 | `deodar` | İnce iğne yaprak (*Cedrus deodara*) | 77 | 22 | 79 | 20 | 99 |
| 5 | `ginkgo` | Yelpaze şekilli (*Ginkgo biloba*) | 62 | 43 | 84 | 21 | 105 |
| 6 | `japanese_maple` | Derin parçalı yıldız loblu (*Acer palmatum*) | 56 | 45 | 81 | 20 | 101 |
| 7 | `oleander` | Uzun şeritsi/mızraksı | 66 | 0 | 53 | 13 | 66 |
| 8 | `pubescent_bamboo` | İnce uzun mızraksı | 59 | 0 | 47 | 12 | 59 |
| 9 | `southern_magnolia` | Geniş oval parlak yaprak (*Magnolia grandiflora*) | 57 | 38 | 76 | 19 | 95 |
| 10 | `trident_maple` | Üç loblu akçaağaç | 53 | 0 | 42 | 11 | 53 |
| | **Toplam** | **10 Bitki Türü** | **607** | **148** | **604** *(Artırılmış: 3.020)* | **151** *(Beton: 78, Toprak: 73)* | **755** |

![Sınıf Dağılımı](results/class_distribution.png)

### 2.2. Çift Modlu Segmentasyon Hattı

Sistem, giriş görüntüsünün 4 kenar şeridindeki (%5 kenar kalınlığı) ortalama renk kanalı standart sapmasını hesaplayarak (`std_threshold = 18.0`, `is_plain_background`) arka plan tipini otomatik olarak tespit eder (`src/advanced_segmentation.py`):

1. **Düz Zemin Modu (`plain` — `src/apply_threshold.py`):**
   - En uzun kenar `450 px` olacak şekilde ölçekleme (`resize_max(450)`) ve `5×5` Gaussian Blur.
   - **CIE Lab `a`-kanalı (yeşil–kırmızı ekseni) + Otsu eşiklemesi** ile parlaklık/gölge değişimlerinden bağımsız yaprak ayrıştırma.
   - Morfolojik kapama (`MORPH_CLOSE`) / açma (`MORPH_OPEN`) ve en büyük dış konturun seçilmesi.
2. **Karmaşık Zemin Modu (`complex` — `src/advanced_segmentation.py`):**
   - `resize_max(450)` ve kenar taşmasını önleyen hafif `3×3` Gaussian Blur.
   - **Excess Green indeksi** ($\text{ExG} = 2G - R - B > 15$) ile **HSV yeşil renk aralığı** ($H \in [22, 95], S \in [30, 255], V \in [25, 255]$) birleştirilerek ön plan adayları (`GC_PR_FGD`) belirlenir; merkezdeki güçlü ExG çekirdeği kesin ön plan (`GC_FGD`), dış kenar şeridi (%4) ise kesin arka plan (`GC_BGD`) olarak atanır.
   - 5 iterasyonlu **GrabCut** (`GC_INIT_WITH_MASK`; kullanıcı `--roi` seçerse doğrudan `GC_INIT_WITH_RECT`).
   - Elips çekirdekli morfolojik kapama (`5×5`) ve açma (`3×3`), ardından **alan × görüntü merkezine yakınlık** skoru en yüksek konturun ana yaprak olarak seçilmesi ve arka plan renk sızıntısını önlemek için 1 px kenar daraltma.

![Segmentasyon Karşılaştırması](results/threshold_comparison.png)

![Düz ve Karmaşık Zemin Segmentasyon Izgarası](results/segmentation_grid.png)

---

## 3. Öznitelik Çıkarımı ve Modelleme Mimarisi

Segmente edilen her yaprak, kamera yakınlaştırması ve çözünürlük farklarını gidermek için önce kendi sınırlayıcı kutusundan kırpılarak en-boy oranı korunmuş şekilde **`256×256` kanonik tuvale** ortalanır (`pad_ratio = 0.08`). Ardından maske içi piksellere sönümlenmiş **Gray World beyaz dengesi** ve **CIE Lab `L`-kanalı CLAHE** (`clipLimit = 1.8`, `8×8`) + parlaklık hizalama uygulanır (`src/feature_extraction.py`).

### 3.1. Klasik Öznitelik Seti — Toplam 81 Öznitelik

| Öznitelik Grubu | Adet | Çıkarılan Bileşenler |
|---|---:|---|
| **Renk (HSV + CIE Lab `a/b`)** | **21** | Dairesel Hue ortalaması & standart sapması (2), Saturation ortalama/std & Value iç kontrast std (3), CIE Lab `a` ve `b` ortalama/std (4), yaprak tonlarına odaklı 6 kutulu L1-normalize Hue histogramı `[0, 28, 42, 54, 68, 95, 180]` (6), 6 kutulu L1-normalize Saturation histogramı (6) |
| **Şekil (Işıktan %100 Bağımsız)** | **35** | Morfolojik oranlar: `minAreaRect` en-boy oranı (`aspect_ratio`), dairesellik (`circularity`), doluluk (`solidity`), kaplama oranı (`extent`) (4); 7 logaritmik **Hu Momenti** (7); 128 noktalı eşit yay uzunluklu konturdan ölçek/döndürme/yönelim bağımsız **Fourier Tanımlayıcıları** (16 harmonik genlik); **Radyal Kontur Profili** (`std`, `min/max`, çarpıklık, Gauss yumuşatmalı baskın tepe/lob sayısı) (4); **Dışbükeylik Kusurları** (sayı, max/ortalama/toplam normalize derinlik) (4) |
| **Doku (GLCM + Çok Ölçekli LBP)** | **25** | Yalnızca maske içi piksel çiftlerinden hesaplanan 32 seviyeli, 8 yön/mesafe ($d \in \{1, 2\}$, $0^\circ/45^\circ/90^\circ/135^\circ$) simetrik **GLCM (Haralick)**: `contrast`, `dissimilarity`, `homogeneity`, `energy`, `correlation` (5); aşındırılmış iç maske üzerinde çok ölçekli **Uniform LBP** ($P=8, R=1$ için 10 kutu ve $P=8, R=2$ için 10 kutu) (20) |

### 3.2. Hibrit Modelleme ve Düzenlileştirme Mimarisi (`src/model_utils.py`, `src/deep_features.py`)

Model aşırı öğrenmesini (overfitting) önlemek ve gerçek dünya ışık/arka plan değişimlerine dayanıklılık kazanmak için iki tamamlayıcı kol birleştirilmiştir:

1. **Geliştirilmiş Klasik Ensemble (81 Öznitelik — Soft Voting):**
   - `SVM (RBF, Clipped)` (`ağırlık = 1.2`): `StandardScaler` → `ZScoreClipper(±5.0)` → 5-fold sigmoid `CalibratedClassifierCV(SVC(C=1.5, kernel="rbf"))`
   - `Random Forest (300)` (`ağırlık = 1.0`): `max_depth=10`, `min_samples_leaf=3`, `min_samples_split=6`, `max_samples=0.75`, `ccp_alpha=0.001`
   - `Extra Trees (300)` (`ağırlık = 1.1`): `bootstrap=True`, `max_depth=10`, `min_samples_leaf=3`, `min_samples_split=6`, `max_samples=0.75`, `ccp_alpha=0.001`
   - `Logistic Regression` (`ağırlık = 1.0`): `StandardScaler` → `ZScoreClipper(±5.0)` → `LogisticRegression(C=0.25)`
2. **Derin+ML Kolu (MobileNetV2 + CappedPCA — Soft Voting):**
   - Aydınlatması normalize edilmiş `224×224` kanonik yaprak hem **siyah `(0,0,0)`** hem **nötr gri `(185,185,185)`** arka planlara yerleştirilerek dondurulmuş (eğitilmemiş) ön eğitimli **MobileNetV2** omurgasından geçirilir; iki görünümün L2-normalize **1.280** boyutlu gömme vektörleri ortalanıp yeniden L2-normalize edilir.
   - Yüksek boyutlu $p > n$ ezberlemesini önlemek için `StandardScaler` → `ZScoreClipper(±5.0)` → **`CappedPCA(variance_ratio=0.95, max_components=64)`** uygulanır.
   - İndirgenmiş vektör üzerinde düzenlileştirilmiş `LogisticRegression(C=0.15)` (`ağırlık = 0.6`) ve kalibreli `LinearSVC(C=0.10)` (`ağırlık = 0.4`) birleştirilir.
3. **Hibrit Sınıflandırıcı (`HybridLeafClassifier`):**
   - Klasik Ensemble (`0.45`) ve Derin+ML (`0.55`) sınıf olasılıklarının ağırlıklı birleşimiyle son karar üretilir. En yüksek olasılık `%35` eşiğinin altında kaldığında tahmin aşamasında düşük güven uyarısı verilir.

---

## 4. Deneysel Sonuçlar

Tüm deneysel sonuçlar `results/metrics_report.txt`, `results/summary_metrics.json`, `results/overfitting_report_before.csv` ve `results/overfitting_report.csv` dosyalarındaki gerçek çıktılara dayanmaktadır.

### 4.1. Model Karşılaştırma Tablosu

5-Fold Stratified CV yalnızca 604 eğitim örneği içinde sızıntısız olarak (her fold'da fotometrik/karmaşık zemin artırması yalnızca o fold'un eğitim kısmına uygulanarak) hesaplanmıştır.

| Model | 5-Fold CV | Düz Zemin Test | Düz Macro F1 | Beton/Toprak Test | Karmaşık Macro F1 |
|---|---:|---:|---:|---:|---:|
| SVM (RBF, Clipped) | %99.67 ± 0.41 | %98.68 | %98.99 | %96.69 | %97.49 |
| Random Forest (300) | %99.34 ± 0.62 | %98.68 | %98.38 | %97.35 | %97.72 |
| Extra Trees (300) | %99.17 ± 0.52 | **%100.00** | **%100.00** | %98.01 | %98.54 |
| Logistic Regression | %99.50 ± 0.41 | %98.01 | %98.17 | %96.03 | %96.67 |
| Geliştirilmiş Klasik Ensemble | %99.67 ± 0.41 | %98.68 | %98.99 | %96.69 | %97.49 |
| Derin+ML (MobileNetV2) | %99.17 ± 0.74 | %99.34 | %99.18 | %98.68 | %98.69 |
| **Hibrit Model (Klasik + Derin)** *(Ana Model)* | **%100.00 ± 0.00** | **%99.34** | **%99.50** | **%99.34** | **%99.51** |

> **Karmaşık Zemin Alt Kırılımı (Hibrit Model):** Beton zemin testinde **%98.72** (77/78), Toprak zemin testinde **%100.00** (73/73), toplamda **%99.34** (150/151) doğruluk elde edilmiştir.

![Model Karşılaştırması](results/model_comparison.png)

### 4.2. Ablasyon Çalışması Tablosu

Her öznitelik grubunun (Renk, Şekil, Doku) ve hibrit bileşenlerin sistem başarısına ayrı ayrı katkısı incelenmiştir:

| Öznitelik / Yöntem Grubu | Öznitelik Sayısı | 5-Fold CV | Düz Zemin Test | Beton/Toprak Test |
|---|---:|---:|---:|---:|
| Sadece Renk (HSV + Lab `a/b`) | 21 | %91.06 ± 1.71 | %92.72 | %86.75 |
| Sadece Şekil (Morfoloji + Hu + Fourier + Radyal + Kusur) | 35 | %98.68 ± 0.99 | **%99.34** | %97.35 |
| Sadece Doku (Maskeli GLCM + Çok Ölçekli LBP) | 25 | %92.88 ± 2.49 | %92.05 | %92.72 |
| Klasik Tam Sistem (Renk + Şekil + Doku) | 81 | %99.67 ± 0.41 | %98.68 | %96.69 |
| Derin+ML (MobileNetV2) | 1.280 *(PCA ≤ 64)* | %99.17 ± 0.74 | %99.34 | %98.68 |
| **Hibrit Model (Klasik + MobileNetV2)** | **1.361** | **%100.00 ± 0.00** | **%99.34** | **%99.34** |

> **Temel Bulgu:** Işıktan tamamen bağımsız **35 şekil özniteliği**, tek başına düz zeminde **%99.34**, beton/toprak zeminde **%97.35** doğruluk sağlayarak en baskın klasik bilgi kaynağıdır. Renk ve doku öznitelikleriyle birleştirilen klasik ensemble üzerine MobileNetV2 kolunun eklenmesi, özellikle karmaşık arka planlarda doğruluğu **%99.34** seviyesine taşımaktadır.

![Ablasyon Çalışması](results/ablation_study.png)

### 4.3. Sınıf Bazlı Performans ve Karmaşıklık Matrisleri (Hibrit Model)

| Bitki Sınıfı | Test Örneği | Düz Zemin F1 | Beton/Toprak F1 | Beton/Toprak Doğru/Toplam |
|---|---:|---:|---:|---:|
| `castor_aralia` | 10 | %100.00 | %100.00 | 10 / 10 |
| `chinese_redbud` | 14 | %100.00 | %100.00 | 14 / 14 |
| `chinese_tulip_tree` | 11 | %100.00 | %100.00 | 11 / 11 |
| `deodar` | 20 | %100.00 | %97.56 | 20 / 20 |
| `ginkgo` | 21 | %97.67 | %97.56 | 20 / 21 |
| `japanese_maple` | 20 | %100.00 | %100.00 | 20 / 20 |
| `oleander` | 13 | %100.00 | %100.00 | 13 / 13 |
| `pubescent_bamboo` | 12 | %100.00 | %100.00 | 12 / 12 |
| `southern_magnolia` | 19 | %97.30 | %100.00 | 19 / 19 |
| `trident_maple` | 11 | %100.00 | %100.00 | 11 / 11 |
| **Makro Ortalama / Toplam** | **151** | **%99.50** | **%99.51** | **150 / 151 (%99.34)** |

![Sınıf Bazlı F1 Karşılaştırması](results/per_class_comparison.png)

| Düz Zemin Karmaşıklık Matrisi | Beton / Toprak Karmaşıklık Matrisi |
| :---: | :---: |
| ![Düz Zemin Karmaşıklık Matrisi](results/confusion_matrix_plain.png) | ![Beton/Toprak Karmaşıklık Matrisi](results/confusion_matrix_complex.png) |

### 4.4. En Önemli Klasik Öznitelikler (Random Forest)

Random Forest önem sıralamasına göre ilk 15 özniteliğin tamamı **şekil** grubundan gelmektedir (`shape_hu_1`: `0.0679`, `shape_radial_std`: `0.0641`, `shape_fd_8`: `0.0622`, `shape_defect_depth_sum`: `0.0605`, `shape_aspect_ratio`: `0.0591`, `shape_hu_0`: `0.0572`, `shape_circularity`: `0.0570`, `shape_solidity`: `0.0518`...).

![En Önemli Öznitelikler](results/feature_importance.png)

### 4.5. Overfitting Analizi ve Düzenlileştirme (Öncesi vs. Sonrası)

`src/overfitting_analysis.py` betiği, 604 eğitim / 151 test ayrımı üzerinde 4 bağımsız sinyalden oluşan (Doğruluk Boşluğu `%30`, Log-Loss Şişmesi `%35`, Gürültü/Dağılım Kırılganlığı `%20`, Eğitim Ezberleme Sinyali `%15`) **0–100 Overfitting Olasılığı (%)** skorunu hesaplamaktadır. Budamasız ağaçların budanması (`max_depth=10`, `min_samples_leaf=3`, `ccp_alpha=0.001`), `C` katsayılarının sıkılaştırılması, `CalibratedClassifierCV` olasılık kalibrasyonu ve `CappedPCA(max_k=64)` boyut indirgemesi öncesi/sonrası gerçek sonuçları aşağıdadır (`results/overfitting_report_before.csv` vs. `results/overfitting_report.csv`):

| Model | Train Acc (Ö→S) | Düz Test Acc (Ö→S) | Karm. Test Acc (Ö→S) | Train Log-Loss (Ö→S) | Karm. Log-Loss (Ö→S) | Overfitting Olasılığı (Ö→S) | Risk Seviyesi (Ö→S) |
|---|---:|---:|---:|---:|---:|---:|---|
| SVM (RBF, Clipped) | %100.00 → %100.00 | %98.68 → %98.68 | %96.69 → %96.69 | 0.0908 → 0.1020 | 0.1665 → 0.1885 | %28.66 → %29.11 | Düşük → Düşük |
| Random Forest (300) | %100.00 → %100.00 | %100.00 → %100.00 | %98.01 → %98.01 | 0.0383 → 0.0966 | 0.1630 → 0.2080 | %53.51 → **%40.61** | Orta → Orta |
| Extra Trees (300) | %100.00 → %100.00 | %100.00 → %100.00 | %98.01 → %97.35 | 0.0000 → 0.1789 | 0.1663 → 0.2790 | %65.74 → **%35.59** | Yüksek → **Orta** |
| Logistic Regression | %100.00 → %100.00 | %98.68 → %98.68 | %97.35 → %96.69 | 0.0095 → 0.0383 | 0.1829 → 0.1676 | %52.30 → **%40.61** | Orta → Orta |
| Klasik Ensemble (81) | %100.00 → %100.00 | %99.34 → %98.68 | %97.35 → %96.69 | 0.0355 → 0.1017 | 0.1438 → 0.1898 | %45.18 → **%32.31** | Orta → Orta |
| Ablasyon: Sadece Renk (21) | %99.67 → %93.05 | %96.69 → %91.39 | %88.08 → %85.43 | 0.1297 → 0.4038 | 0.4614 → 0.6050 | %83.79 → **%67.51** | Yüksek → Yüksek |
| Ablasyon: Sadece Şekil (35) | %100.00 → %99.50 | %99.34 → %99.34 | %97.35 → %97.35 | 0.0486 → 0.1495 | 0.1764 → 0.2461 | %50.06 → **%35.28** | Orta → Orta |
| Ablasyon: Sadece Doku (25) | %100.00 → %95.03 | %96.69 → %94.70 | %92.72 → %90.73 | 0.1188 → 0.3925 | 0.3721 → 0.5108 | %82.58 → **%49.06** | Yüksek → **Orta** |
| Derin+ML (MobileNetV2) | %100.00 → %100.00 | %100.00 → %100.00 | %99.34 → %99.34 | 0.0428 → 0.0714 | 0.0772 → 0.1017 | %17.20 → **%11.52** | Düşük → Düşük |
| **Hibrit Model (Ana Model)** | **%100.00 → %100.00** | **%100.00 → %100.00** | **%99.34 → %98.68** | **0.0394 → 0.0842** | **0.0955 → 0.1294** | **%29.75 → %15.81** | **Düşük → Düşük** |

> Düzenlileştirme sonrasında tüm modellerde ezberleme bileşeni (`comp_memorize_pct`) **`%0.0`** düzeyine çekilmiş; Extra Trees'te **-30.15 puan**, Sadece Doku'da **-33.52 puan**, Klasik Ensemble'da **-12.88 puan** ve Ana Hibrit Model'de **-13.94 puan** overfitting riski düşüşü sağlanmıştır.

![Overfitting Öncesi vs Sonrası](results/overfitting_before_after.png)

![Düzenlileştirme Sonrası Overfitting Gösterge Paneli](results/overfitting_probability.png)

---

## 5. Karmaşık Arka Plan (Beton & Toprak) Test Örnekleri

Aşağıdaki özet panelde 10 bitki sınıfının tamamı için sentetik beton/toprak zemin üzerindeki otomatik **ExG + HSV + GrabCut** segmentasyonu, elde edilen ikili maske ve Hibrit Model tahmin sonuçları yer almaktadır:

![Tüm Sınıflar Karmaşık Zemin Özeti](results/all_classes_complex_summary.png)

### Sınıf Bazlı Detaylı Beton & Toprak Test Panelleri (`results/complex_examples/`)

Her bağlantı, ilgili bitki türünün üstte **Beton**, altta **Toprak** zemin üzerindeki 2×4 segmentasyon ve Top-3 olasılık panelini açar:

| # | Bitki Sınıfı | Beton & Toprak Test Görseli |
|---:|---|---|
| 1 | `castor_aralia` | [castor_aralia_beton_toprak.png](results/complex_examples/castor_aralia_beton_toprak.png) |
| 2 | `chinese_redbud` | [chinese_redbud_beton_toprak.png](results/complex_examples/chinese_redbud_beton_toprak.png) |
| 3 | `chinese_tulip_tree` | [chinese_tulip_tree_beton_toprak.png](results/complex_examples/chinese_tulip_tree_beton_toprak.png) |
| 4 | `deodar` | [deodar_beton_toprak.png](results/complex_examples/deodar_beton_toprak.png) |
| 5 | `ginkgo` | [ginkgo_beton_toprak.png](results/complex_examples/ginkgo_beton_toprak.png) |
| 6 | `japanese_maple` | [japanese_maple_beton_toprak.png](results/complex_examples/japanese_maple_beton_toprak.png) |
| 7 | `oleander` | [oleander_beton_toprak.png](results/complex_examples/oleander_beton_toprak.png) |
| 8 | `pubescent_bamboo` | [pubescent_bamboo_beton_toprak.png](results/complex_examples/pubescent_bamboo_beton_toprak.png) |
| 9 | `southern_magnolia` | [southern_magnolia_beton_toprak.png](results/complex_examples/southern_magnolia_beton_toprak.png) |
| 10 | `trident_maple` | [trident_maple_beton_toprak.png](results/complex_examples/trident_maple_beton_toprak.png) |

---

## 6. Kurulum ve Kullanım Komutları

### 6.1. Ortam Kurulumu (Windows PowerShell)

```powershell
# 1. Sanal ortamı oluştur
python -m venv venv

# 2. Gerekli paketleri kur
venv\Scripts\python -m pip install --upgrade pip
venv\Scripts\python -m pip install -r requirements.txt
```

### 6.2. Tek Görsel Üzerinde Tahmin (`src/predict.py`)

`src/predict.py` betiği sınıflandırma yöntemi (`--method hybrid|classical|deep`), segmentasyon modu (`--mode auto|plain|complex`), etkileşimli dikdörtgen seçimi (`--roi`) ve görsel rapor kaydı (`--save`) argümanlarını destekler:

```powershell
# Varsayılan Hibrit model + Otomatik arka plan tespiti + sonucu kaydetme
venv\Scripts\python src/predict.py ornek_yaprak.jpg --method hybrid --mode auto --save results/sample_prediction.png

# Yalnızca klasik öznitelik (81 öznitelik) topluluğu ile tahmin
venv\Scripts\python src/predict.py ornek_yaprak.jpg --method classical --mode auto --save results/pred_classical.png

# Karmaşık zemin (beton/toprak) için zorunlu GrabCut modu
venv\Scripts\python src/predict.py beton_yaprak.jpg --method hybrid --mode complex --save results/pred_complex.png

# Zorlu arka planlarda fare ile yaprak etrafına ROI kutusu çizerek tahmin
venv\Scripts\python src/predict.py dis_mekan_yaprak.jpg --method hybrid --roi --save results/pred_roi.png
```

### 6.3. Veri Hazırlama, Eğitim ve Analiz Scriptlerini Yeniden Çalıştırma

```powershell
# 1. Flavia veri setini indir ve 10 sınıfı hazırla
venv\Scripts\python src/prepare_dataset.py

# 2. (İsteğe bağlı) Leafsnap veri setinden birebir botanik tür eşleşmeli örnekleri ekle
venv\Scripts\python src/expand_dataset_leafsnap.py --max-lab 30 --max-field 20

# 3. Eşikleme yöntemlerini kıyasla ve tüm veri setine düz zemin segmentasyonu uygula
venv\Scripts\python src/threshold_lab.py
venv\Scripts\python src/apply_threshold.py

# 4. 81 klasik özniteliği çıkar (results/features.csv)
venv\Scripts\python src/feature_extraction.py

# 5. Tüm modelleri eğit, ablasyon çalışmasını çalıştır ve 250 DPI rapor/grafikleri üret
venv\Scripts\python src/train.py
# (veya doğrudan: venv\Scripts\python src/evaluate_all.py)

# 6. Pandas tabanlı overfitting analizi (öncesi, sonrası ve karşılaştırma grafikleri)
venv\Scripts\python src/overfitting_analysis.py --stage both

# 7. (İsteğe bağlı / Etkileşimli) Yeni ham görselleri klavye ile manuel etiketle
venv\Scripts\python src/label_tool.py
```

---

## 7. Rapor Çıktıları Özeti

- [results/metrics_report.txt](results/metrics_report.txt) — Model karşılaştırma, ablasyon, sınıf bazlı F1 ve ilk 15 öznitelik raporu
- [results/summary_metrics.json](results/summary_metrics.json) — Tüm deneysel metriklerin JSON özeti
- [results/overfitting_report_before.csv](results/overfitting_report_before.csv) & [results/overfitting_report.csv](results/overfitting_report.csv) — Düzenlileştirme öncesi/sonrası overfitting olasılık tabloları
- [results/overfitting_probability_before.png](results/overfitting_probability_before.png) & [results/overfitting_probability.png](results/overfitting_probability.png) — Overfitting analiz panelleri
