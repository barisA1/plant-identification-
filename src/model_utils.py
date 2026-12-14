"""Fotometrik veri artırma, güvenli ölçekleyici ve Klasik/Derin/Hibrit model yardımcıları."""

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC


class ZScoreClipper(BaseEstimator, TransformerMixin):
    """Ölçeklenmiş z-skorlarını [-clip_val, clip_val] aralığına kırparak RBF çökmesini önler."""

    def __init__(self, clip_val: float = 5.0) -> None:
        self.clip_val = float(clip_val)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=np.float64)
        return np.clip(arr, -self.clip_val, self.clip_val)


class CappedPCA(BaseEstimator, TransformerMixin):
    """Yüksek boyutlu derin özniteliklerde p > n ezberlemesini önleyen tavanlı PCA.

    En fazla `max_components` (varsayılan 64) bileşen içinde `variance_ratio` (varsayılan %95)
    açıklanan varyansa ulaşılan en küçük bileşen sayısını seçer.
    """

    def __init__(
        self,
        variance_ratio: float = 0.95,
        max_components: int = 64,
        random_state: int = 42,
    ) -> None:
        self.variance_ratio = float(variance_ratio)
        self.max_components = int(max_components)
        self.random_state = int(random_state)

    def fit(self, X, y=None):
        X_arr = np.asarray(X, dtype=np.float64)
        n_samples, n_features = X_arr.shape
        max_k = max(1, min(self.max_components, n_samples - 1, n_features))
        pca_cand = PCA(
            n_components=max_k,
            svd_solver="randomized",
            random_state=self.random_state,
        )
        pca_cand.fit(X_arr)
        cum_var = np.cumsum(pca_cand.explained_variance_ratio_)
        reached = int(np.searchsorted(cum_var, self.variance_ratio) + 1)
        k_opt = max(1, min(max_k, reached))
        if k_opt < max_k:
            self.pca_ = PCA(
                n_components=k_opt,
                svd_solver="randomized",
                random_state=self.random_state,
            )
            self.pca_.fit(X_arr)
        else:
            self.pca_ = pca_cand
        self.n_components_ = int(self.pca_.n_components_)
        return self

    def transform(self, X):
        return self.pca_.transform(np.asarray(X, dtype=np.float64))


class HybridLeafClassifier(BaseEstimator, ClassifierMixin):
    """Geliştirilmiş Klasik Ensemble ile Derin+ML olasılıklarını ağırlıklı birleştiren hibrit model."""

    def __init__(
        self,
        classical_model: Optional[BaseEstimator] = None,
        deep_model: Optional[BaseEstimator] = None,
        classical_weight: float = 0.45,
        deep_weight: float = 0.55,
        n_classical: int = 81,
    ) -> None:
        self.classical_model = classical_model
        self.deep_model = deep_model
        self.classical_weight = float(classical_weight)
        self.deep_weight = float(deep_weight)
        self.n_classical = int(n_classical)

    def fit_from_fitted(
        self,
        fitted_classical: BaseEstimator,
        fitted_deep: BaseEstimator,
        classes: np.ndarray,
        n_classical: int,
    ) -> "HybridLeafClassifier":
        """Halihazırda eğitilmiş klasik ve derin modelleri hibrit sarmalayıcıya bağlar."""
        self.classical_model = fitted_classical
        self.deep_model = fitted_deep
        self.classes_ = np.asarray(classes)
        self.n_classical = int(n_classical)
        return self

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=np.float64)
        X_cls = X_arr[:, : self.n_classical]
        X_deep = X_arr[:, self.n_classical :]

        self.classical_model_ = (
            clone(self.classical_model)
            if self.classical_model is not None
            else build_classical_ensemble()
        )
        self.deep_model_ = (
            clone(self.deep_model)
            if self.deep_model is not None
            else build_deep_ml_model()
        )
        self.classical_model_.fit(X_cls, y)
        self.deep_model_.fit(X_deep, y)
        self.classical_model = self.classical_model_
        self.deep_model = self.deep_model_
        self.classes_ = np.unique(y)
        return self

    def predict_proba_split(
        self, X_classical: np.ndarray, X_deep: np.ndarray
    ) -> np.ndarray:
        """Ayrı verilmiş klasik ve derin öznitelik matrislerinden ağırlıklı hibrit olasılık döndürür."""
        p_cls = self.classical_model.predict_proba(np.asarray(X_classical, dtype=np.float64))
        p_deep = self.deep_model.predict_proba(np.asarray(X_deep, dtype=np.float64))
        w_sum = self.classical_weight + self.deep_weight
        probs = (self.classical_weight * p_cls + self.deep_weight * p_deep) / max(w_sum, 1e-8)
        row_sums = np.sum(probs, axis=1, keepdims=True)
        return probs / np.maximum(row_sums, 1e-8)

    def predict_proba(self, X) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        return self.predict_proba_split(
            X_arr[:, : self.n_classical], X_arr[:, self.n_classical :]
        )

    def predict(self, X) -> np.ndarray:
        probs = self.predict_proba(X)
        idx = np.argmax(probs, axis=1)
        if hasattr(self, "classes_"):
            return self.classes_[idx]
        return idx


def build_classical_baselines() -> Dict[str, BaseEstimator]:
    """Kıyaslama için düzenlileştirilmiş (overfitting önleyici) tekil klasik sınıflandırıcılar."""
    return {
        "SVM (RBF, Clipped)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clip", ZScoreClipper(5.0)),
                (
                    "clf",
                    CalibratedClassifierCV(
                        SVC(kernel="rbf", C=1.5, gamma="scale", random_state=42),
                        cv=5,
                        method="sigmoid",
                        ensemble=False,
                    ),
                ),
            ]
        ),
        "Random Forest (300)": RandomForestClassifier(
            n_estimators=300,
            max_features="sqrt",
            max_depth=10,
            min_samples_leaf=3,
            min_samples_split=6,
            max_samples=0.75,
            ccp_alpha=0.001,
            random_state=42,
            n_jobs=-1,
        ),
        "Extra Trees (300)": ExtraTreesClassifier(
            n_estimators=300,
            max_features="sqrt",
            bootstrap=True,
            max_samples=0.75,
            max_depth=10,
            min_samples_leaf=3,
            min_samples_split=6,
            ccp_alpha=0.001,
            random_state=42,
            n_jobs=-1,
        ),
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clip", ZScoreClipper(5.0)),
                ("clf", LogisticRegression(C=0.25, max_iter=2000, random_state=42)),
            ]
        ),
    }


def build_classical_ensemble() -> VotingClassifier:
    """Düzenlileştirilmiş Klasik Ensemble: SVM + Random Forest + Extra Trees + Logistic Regression (Soft Voting)."""
    return VotingClassifier(
        estimators=[
            (
                "svm",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("clip", ZScoreClipper(5.0)),
                        (
                            "clf",
                            CalibratedClassifierCV(
                                SVC(kernel="rbf", C=1.5, gamma="scale", random_state=42),
                                cv=5,
                                method="sigmoid",
                                ensemble=False,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=300,
                    max_features="sqrt",
                    max_depth=10,
                    min_samples_leaf=3,
                    min_samples_split=6,
                    max_samples=0.75,
                    ccp_alpha=0.001,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
            (
                "et",
                ExtraTreesClassifier(
                    n_estimators=300,
                    max_features="sqrt",
                    bootstrap=True,
                    max_samples=0.75,
                    max_depth=10,
                    min_samples_leaf=3,
                    min_samples_split=6,
                    ccp_alpha=0.001,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
            (
                "lr",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("clip", ZScoreClipper(5.0)),
                        ("clf", LogisticRegression(C=0.25, max_iter=2000, random_state=42)),
                    ]
                ),
            ),
        ],
        voting="soft",
        weights=[1.2, 1.0, 1.1, 1.0],
    )


def build_deep_ml_model() -> VotingClassifier:
    """Derin Öznitelik (MobileNetV2) + PCA Boyut İndirgeme + Düzenlileştirilmiş Lineer ML."""
    return VotingClassifier(
        estimators=[
            (
                "logreg",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("clip", ZScoreClipper(5.0)),
                        ("pca", CappedPCA(variance_ratio=0.95, max_components=64, random_state=42)),
                        ("clf", LogisticRegression(C=0.15, max_iter=2000, random_state=42)),
                    ]
                ),
            ),
            (
                "linsvc",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("clip", ZScoreClipper(5.0)),
                        ("pca", CappedPCA(variance_ratio=0.95, max_components=64, random_state=42)),
                        (
                            "clf",
                            CalibratedClassifierCV(
                                LinearSVC(C=0.10, max_iter=3000, random_state=42),
                                cv=5,
                                method="sigmoid",
                            ),
                        ),
                    ]
                ),
            ),
        ],
        voting="soft",
        weights=[0.6, 0.4],
    )


def _rotate_image_and_mask(
    bgr: np.ndarray, mask: np.ndarray, angle_deg: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Görüntüyü ve maskeyi kırpma olmadan verilen açıyla döndürür."""
    h, w = bgr.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    m = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    cos_a = abs(m[0, 0])
    sin_a = abs(m[0, 1])
    new_w = int(np.ceil(h * sin_a + w * cos_a))
    new_h = int(np.ceil(h * cos_a + w * sin_a))
    m[0, 2] += (new_w / 2.0) - cx
    m[1, 2] += (new_h / 2.0) - cy

    rot_bgr = cv2.warpAffine(
        bgr, m, (new_w, new_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)
    )
    rot_mask = cv2.warpAffine(
        mask, m, (new_w, new_h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )
    rot_mask = ((rot_mask > 127).astype(np.uint8)) * 255
    rot_bgr = cv2.bitwise_and(rot_bgr, rot_bgr, mask=rot_mask)
    return rot_bgr, rot_mask


def _perspective_tilt_image_and_mask(
    bgr: np.ndarray, mask: np.ndarray, rng: np.random.Generator, strength: float = 0.11
) -> Tuple[np.ndarray, np.ndarray]:
    """Kamera eğim açısını simüle eden kırpmasız hafif perspektif bozulması uygular."""
    h, w = bgr.shape[:2]
    pad = max(12, int(round(max(h, w) * 0.14)))
    bgr_p = cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    msk_p = cv2.copyMakeBorder(mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    ph, pw = bgr_p.shape[:2]

    src = np.array(
        [[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]],
        dtype=np.float32,
    )
    dx = pw * strength
    dy = ph * strength
    dst = src + np.array(
        [
            [rng.uniform(0.0, dx), rng.uniform(0.0, dy)],
            [-rng.uniform(0.0, dx), rng.uniform(0.0, dy)],
            [-rng.uniform(0.0, dx), -rng.uniform(0.0, dy)],
            [rng.uniform(0.0, dx), -rng.uniform(0.0, dy)],
        ],
        dtype=np.float32,
    )
    mat = cv2.getPerspectiveTransform(src, dst)
    w_bgr = cv2.warpPerspective(
        bgr_p, mat, (pw, ph), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)
    )
    w_msk = cv2.warpPerspective(
        msk_p, mat, (pw, ph), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )
    w_msk = ((w_msk > 127).astype(np.uint8)) * 255
    if int(np.count_nonzero(w_msk)) < 50:
        return bgr, mask
    w_bgr = cv2.bitwise_and(w_bgr, w_bgr, mask=w_msk)
    return w_bgr, w_msk


def augment_leaf_sample(
    segmented_bgr: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
    n_variants: int = 3,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Yalnızca eğitim seti için gerçekçi fotometrik ve geometrik kamera varyasyonları üretir.

    Varyasyonlar:
    - Serbest/90° döndürme + ayna çevirme + kamera perspektif/eğim bozulması
    - Parlaklık, kontrast ve gamma kayması (güneş/gölge kamera pozlaması)
    - Hue/Saturation kayması (dış mekan gün ışığı yeşil tonu kayması)
    - Hafif beyaz dengesi / renk sıcaklığı sapması
    - Hafif Gaussian bulanıklık ve sensör gürültüsü
    """
    variants: List[Tuple[np.ndarray, np.ndarray]] = []
    mask_u8 = ((mask > 127).astype(np.uint8)) * 255

    for v_idx in range(n_variants):
        aug_bgr = segmented_bgr.copy()
        aug_mask = mask_u8.copy()

        # 1) Geometrik döndürme + rastgele çevirme + perspektif/kamera eğimi
        if v_idx == 0:
            # 90/180/270 derece + küçük açısal sapma
            base_ang = float(rng.choice([90.0, 180.0, 270.0]))
            angle = base_ang + float(rng.uniform(-18.0, 18.0))
        else:
            angle = float(rng.uniform(-180.0, 180.0))

        aug_bgr, aug_mask = _rotate_image_and_mask(aug_bgr, aug_mask, angle)

        if rng.random() < 0.5:
            aug_bgr = cv2.flip(aug_bgr, 1)
            aug_mask = cv2.flip(aug_mask, 1)

        if rng.random() < 0.65:
            aug_bgr, aug_mask = _perspective_tilt_image_and_mask(
                aug_bgr, aug_mask, rng=rng, strength=float(rng.uniform(0.05, 0.12))
            )

        fg = aug_mask > 0
        if not np.any(fg):
            variants.append((segmented_bgr.copy(), mask_u8.copy()))
            continue

        # 2) HSV ton (Hue) ve doygunluk (Saturation) kayması (gerçek fotoğraf gün ışığı aralığı)
        hsv = cv2.cvtColor(aug_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        delta_h = float(rng.uniform(-15.0, 9.0))
        scale_s = float(rng.uniform(0.55, 1.35))
        hsv[:, :, 0][fg] = np.mod(hsv[:, :, 0][fg] + delta_h, 180.0)
        hsv[:, :, 1][fg] = np.clip(hsv[:, :, 1][fg] * scale_s, 0.0, 255.0)
        aug_bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        # 3) Parlaklık, kontrast, gamma ve hafif renk sıcaklığı sapması
        img_f = aug_bgr.astype(np.float32) / 255.0
        gamma = float(rng.uniform(0.65, 1.55))
        img_f[fg] = np.power(np.clip(img_f[fg], 1e-4, 1.0), gamma)

        alpha_c = float(rng.uniform(0.75, 1.28))
        beta_b = float(rng.uniform(-0.12, 0.10))
        img_f[fg] = np.clip(img_f[fg] * alpha_c + beta_b, 0.0, 1.0)

        # Hafif kanal kazancı (sıcak/soğuk beyaz dengesi)
        gains = rng.uniform(0.90, 1.12, size=(3,)).astype(np.float32)
        img_f[fg] = np.clip(img_f[fg] * gains, 0.0, 1.0)

        aug_bgr = (img_f * 255.0).astype(np.uint8)

        # 4) Hafif Gaussian bulanıklık (kamera odak / sıkıştırma etkisi)
        if rng.random() < 0.65:
            ksize = int(rng.choice([3, 5]))
            sigma = float(rng.uniform(0.4, 1.25))
            # Siyah kenar sızıntısını önlemek için önce bulanıklaştırıp sonra maske uygula
            blurred = cv2.GaussianBlur(aug_bgr, (ksize, ksize), sigma)
            # İç çekirdekte yumuşatılmış, sınırda temiz piksel
            inner = cv2.erode(aug_mask, np.ones((3, 3), np.uint8), iterations=1) > 0
            aug_bgr[inner] = blurred[inner]

        # 5) Hafif kamera sensör gürültüsü
        if rng.random() < 0.45:
            noise_std = float(rng.uniform(2.0, 6.5))
            noise = rng.normal(0.0, noise_std, aug_bgr.shape).astype(np.float32)
            noisy = np.clip(aug_bgr.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)
            aug_bgr[fg] = noisy[fg]

        aug_bgr = cv2.bitwise_and(aug_bgr, aug_bgr, mask=aug_mask)
        variants.append((aug_bgr, aug_mask))

    return variants
