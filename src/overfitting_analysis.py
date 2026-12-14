"""Pandas tabanlı kapsamlı overfitting tespiti, olasılık skorlaması ve görselleştirme aracı.

Bu script mevcut sonuçları (results/features.csv, results/complex_test_features.csv,
results/summary_metrics.json) ve eğitilmiş modelleri inceleyerek:
1. Veri sızıntısı / kopya kontrolü yapar.
2. Tüm modeller ve ablasyon grupları için Train, 5-Fold CV Val, Düz Test,
   Beton/Toprak Test ve Gürültülü Stres Testi doğruluk + log-loss metriklerini çıkarır.
3. Pandas DataFrame üzerinde şeffaf, çok bileşenli bir 'Overfitting Olasılığı (%)' skoru hesaplar.
4. Başsız (Agg) 250 DPI akademik grafikleri results/ klasörüne kaydeder.
"""

import argparse
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

import cv2
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from advanced_segmentation import segment_leaf_auto
from apply_threshold import load_saved_segmentation_method, segment_leaf
from deep_features import extract_deep_features_batch, is_torch_available
import model_utils
from utils import PROJECT_ROOT, imread_unicode

RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"
LABELED_DIR = PROJECT_ROOT / "data" / "02_labeled"
COMPLEX_TEST_DIR = PROJECT_ROOT / "data" / "05_complex_test"
DPI = 250


def apply_academic_style() -> None:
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
            "axes.titlesize": 12.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.labelweight": "bold",
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CCCCCC",
        }
    )


def _force_single_thread(est):
    if hasattr(est, "n_jobs"):
        est.n_jobs = 1
    if hasattr(est, "estimators") and est.estimators is not None:
        for _, sub in est.estimators:
            _force_single_thread(sub)
    if hasattr(est, "estimators_") and est.estimators_ is not None:
        for sub in est.estimators_:
            _force_single_thread(sub)
    return est


def _safe_log_loss(y_true: np.ndarray, probs: np.ndarray, n_classes: int = 10) -> float:
    clipped = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    clipped /= clipped.sum(axis=1, keepdims=True)
    return float(log_loss(y_true, clipped, labels=np.arange(n_classes)))


def compute_overfitting_probability_df(df: pd.DataFrame) -> pd.DataFrame:
    """Pandas vektörel işlemleriyle her model için 0-100 arası Overfitting Olasılığı hesaplar.

    4 bağımsız overfitting sinyali birleştirilir:
      1) S_acc_gap  (%30): Train - CV_Val ve Train - Complex_Test doğruluk farkı + CV standart sapması
      2) S_ll_infl  (%35): Log-loss farkı (Val/Complex - Train) ve log-loss şişme oranı (ezberleme sinyali)
      3) S_fragil   (%20): Dağılım kayması / gürültü stres testinde doğruluk düşüşü ve log-loss sıçraması
      4) S_memorize (%15): Eğitim setinde sıfıra yakın log-loss (aşırı özgüven / budamasız yaprak ezberi)
    """
    out = df.copy()

    out["acc_gap_cv"] = np.maximum(0.0, out["train_acc"] - out["cv_val_acc"])
    out["acc_gap_plain"] = np.maximum(0.0, out["train_acc"] - out["plain_test_acc"])
    out["acc_gap_complex"] = np.maximum(0.0, out["train_acc"] - out["complex_test_acc"])
    out["max_acc_gap"] = out[["acc_gap_cv", "acc_gap_plain", "acc_gap_complex"]].max(axis=1)

    out["ll_gap_cv"] = np.maximum(0.0, out["cv_val_logloss"] - out["train_logloss"])
    out["ll_gap_complex"] = np.maximum(0.0, out["complex_test_logloss"] - out["train_logloss"])
    out["worst_eval_logloss"] = out[["cv_val_logloss", "plain_test_logloss", "complex_test_logloss"]].max(axis=1)
    out["ll_gap_max"] = np.maximum(0.0, out["worst_eval_logloss"] - out["train_logloss"])

    # Oran: train_logloss 0'a çok yakınsa (saf ezber) yüksek şişme oranı verir
    out["ll_ratio"] = out["worst_eval_logloss"] / np.maximum(out["train_logloss"], 5e-4)

    # 1) Doğruluk farkı + CV istikrarsızlığı bileşeni [0, 1]
    s_acc_gap = np.clip((out["max_acc_gap"] / 0.08) + (out["cv_std"] / 0.06) * 0.35, 0.0, 1.0)

    # 2) Olasılıksal ezberleme (Log-Loss farkı + log-ölçekli oran) bileşeni [0, 1]
    ll_gap_norm = np.clip(out["ll_gap_max"] / 0.14, 0.0, 1.0)
    ll_ratio_norm = np.clip(np.log1p(np.maximum(0.0, out["ll_ratio"] - 1.0)) / np.log1p(12.0), 0.0, 1.0)
    s_ll_infl = np.clip(0.55 * ll_gap_norm + 0.45 * ll_ratio_norm, 0.0, 1.0)

    # 3) Gürültü / dağılım kayması kırılganlığı bileşeni [0, 1]
    noisy_acc_drop = np.maximum(0.0, out["plain_test_acc"] - out["noisy_test_acc"])
    noisy_ll_jump = np.maximum(0.0, out["noisy_test_logloss"] - out["plain_test_logloss"])
    s_fragil = np.clip((noisy_acc_drop / 0.10) * 0.55 + (noisy_ll_jump / 0.45) * 0.45, 0.0, 1.0)

    # 4) Aşırı özgüven / eğitim seti ezberleme kapasite sinyali [0, 1]
    # Train LL < 0.015 ve Test LL > 2*Train LL ise saf ezberleme (memorization) puanı yükselir
    overconf = np.clip((0.025 - out["train_logloss"]) / 0.025, 0.0, 1.0)
    mem_confirm = np.clip((out["ll_ratio"] - 1.3) / 3.0, 0.0, 1.0)
    tree_unpruned_pen = out["unpruned_flag"].astype(float) * 0.45
    high_dim_pen = np.clip((out["p_over_n"] - 0.5) / 2.5, 0.0, 0.35)
    s_memorize = np.clip(0.65 * (overconf * mem_confirm) + tree_unpruned_pen + high_dim_pen, 0.0, 1.0)

    out["comp_acc_gap_pct"] = s_acc_gap * 30.0
    out["comp_ll_infl_pct"] = s_ll_infl * 35.0
    out["comp_fragil_pct"] = s_fragil * 20.0
    out["comp_memorize_pct"] = s_memorize * 15.0

    out["overfit_probability_pct"] = np.clip(
        out["comp_acc_gap_pct"]
        + out["comp_ll_infl_pct"]
        + out["comp_fragil_pct"]
        + out["comp_memorize_pct"],
        0.0,
        100.0,
    )

    out["risk_level"] = pd.cut(
        out["overfit_probability_pct"],
        bins=[-0.1, 30.0, 60.0, 100.1],
        labels=["Düşük", "Orta", "Yüksek"],
    ).astype(str)

    return out


def compute_learning_curve_df(
    estimator_template,
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_classes: int = 10,
) -> pd.DataFrame:
    """5-Fold Stratified CV üzerinden eğitim veri oranına göre Train vs Val öğrenme eğrisi üretir."""
    fractions = [0.20, 0.35, 0.50, 0.65, 0.80, 1.00]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rng = np.random.default_rng(42)

    rows: List[Dict[str, float]] = []
    for frac in fractions:
        tr_accs, val_accs, tr_lls, val_lls = [], [], [], []
        n_eff = 0
        for tr_idx, val_idx in skf.split(X_train, y_train):
            if frac < 0.999:
                # Her sınıftan orantılı alt örnekleme (katmanlı)
                sub_indices: List[int] = []
                for cls_k in np.unique(y_train[tr_idx]):
                    cls_pos = tr_idx[y_train[tr_idx] == cls_k]
                    k_take = max(2, int(round(len(cls_pos) * frac)))
                    chosen = rng.choice(cls_pos, size=min(k_take, len(cls_pos)), replace=False)
                    sub_indices.extend(chosen.tolist())
                tr_use = np.array(sub_indices, dtype=int)
            else:
                tr_use = tr_idx
            n_eff = len(tr_use)

            m = _force_single_thread(clone(estimator_template))
            m.fit(X_train[tr_use], y_train[tr_use])
            p_tr = m.predict_proba(X_train[tr_use])
            p_val = m.predict_proba(X_train[val_idx])

            tr_accs.append(float(accuracy_score(y_train[tr_use], p_tr.argmax(1))))
            val_accs.append(float(accuracy_score(y_train[val_idx], p_val.argmax(1))))
            tr_lls.append(_safe_log_loss(y_train[tr_use], p_tr, n_classes=n_classes))
            val_lls.append(_safe_log_loss(y_train[val_idx], p_val, n_classes=n_classes))

        rows.append(
            {
                "train_fraction": frac,
                "train_samples": n_eff,
                "train_acc_mean": float(np.mean(tr_accs)),
                "val_acc_mean": float(np.mean(val_accs)),
                "train_ll_mean": float(np.mean(tr_lls)),
                "val_ll_mean": float(np.mean(val_lls)),
                "val_ll_std": float(np.std(val_lls)),
            }
        )
    return pd.DataFrame(rows)


def _is_unpruned_tree_model(est) -> bool:
    if hasattr(est, "max_depth") and hasattr(est, "min_samples_leaf"):
        return (est.max_depth is None) and (est.min_samples_leaf <= 1)
    if hasattr(est, "estimators"):
        return any(_is_unpruned_tree_model(sub) for _, sub in est.estimators)
    if hasattr(est, "estimators_"):
        return any(_is_unpruned_tree_model(sub) for sub in est.estimators_)
    return False


def _effective_feature_dim(est, raw_dim: int) -> int:
    """Eğitilmiş model veya Pipeline içinde PCA varsa indirgenmiş etkin öznitelik boyutunu döndürür."""
    if hasattr(est, "named_steps") and "pca" in est.named_steps:
        pca_step = est.named_steps["pca"]
        if hasattr(pca_step, "n_components_"):
            return int(pca_step.n_components_)
    if hasattr(est, "estimators_") and est.estimators_ is not None:
        dims = [_effective_feature_dim(sub, raw_dim) for sub in est.estimators_]
        return max(dims) if dims else raw_dim
    return int(raw_dim)


def _extract_deep_matrices(
    df_train: pd.DataFrame, df_test_plain: pd.DataFrame, df_test_complex: pd.DataFrame
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    if not is_torch_available():
        return None
    import hashlib
    import tempfile

    sig_src = "|".join(
        list(df_train["filename"].astype(str))
        + ["::"]
        + list(df_test_plain["filename"].astype(str))
        + ["::"]
        + list(df_test_complex["filename"].astype(str))
    )
    sig_hash = hashlib.sha256(sig_src.encode("utf-8")).hexdigest()[:16]
    cache_path = Path(tempfile.gettempdir()) / f"bitki_tanima_deep_eval_cache_{sig_hash}.npz"
    if cache_path.exists():
        data = np.load(cache_path)
        if (
            data["X_tr"].shape[0] == len(df_train)
            and data["X_tp"].shape[0] == len(df_test_plain)
            and data["X_tc"].shape[0] == len(df_test_complex)
        ):
            return data["X_tr"], data["X_tp"], data["X_tc"]

    seg_method = load_saved_segmentation_method(default="lab_a_otsu")

    def seg_plain(fnames: pd.Series):
        pairs = []
        for fn in fnames:
            bgr = imread_unicode(LABELED_DIR / str(fn), cv2.IMREAD_COLOR)
            _, msk, seg = segment_leaf(bgr, method=seg_method, max_dim=450)
            pairs.append((seg, msk))
        return pairs

    def seg_complex(fnames: pd.Series):
        pairs = []
        for fn in fnames:
            bgr = imread_unicode(COMPLEX_TEST_DIR / str(fn), cv2.IMREAD_COLOR)
            _, seg, msk, _, _ = segment_leaf_auto(bgr, mode="complex")
            pairs.append((seg, msk))
        return pairs

    print("[INFO] Derin öznitelik matrisleri çıkarılıyor (cache oluşturuluyor)...")
    X_d_tr = extract_deep_features_batch(seg_plain(df_train["filename"]), batch_size=64, dual_bg=True).astype(np.float64)
    X_d_tp = extract_deep_features_batch(seg_plain(df_test_plain["filename"]), batch_size=64, dual_bg=True).astype(np.float64)
    X_d_tc = extract_deep_features_batch(seg_complex(df_test_complex["filename"]), batch_size=64, dual_bg=True).astype(np.float64)
    np.savez_compressed(cache_path, X_tr=X_d_tr, X_tp=X_d_tp, X_tc=X_d_tc)
    return X_d_tr, X_d_tp, X_d_tc


def _build_legacy_classical_baselines() -> Dict[str, object]:
    """Düzeltme öncesi (budamasız / zayıf düzenlileştirmeli) klasik referans modeller."""
    return {
        "SVM (RBF, Clipped)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clip", model_utils.ZScoreClipper(5.0)),
                ("clf", SVC(kernel="rbf", C=5.0, gamma="scale", probability=True, random_state=42)),
            ]
        ),
        "Random Forest (300)": RandomForestClassifier(
            n_estimators=300, max_features="sqrt", random_state=42, n_jobs=1
        ),
        "Extra Trees (300)": ExtraTreesClassifier(
            n_estimators=300, max_features="sqrt", random_state=42, n_jobs=1
        ),
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clip", model_utils.ZScoreClipper(5.0)),
                ("clf", LogisticRegression(C=1.5, max_iter=2000, random_state=42)),
            ]
        ),
    }


def _build_legacy_classical_ensemble() -> VotingClassifier:
    """Düzeltme öncesi budamasız Klasik Ensemble."""
    return VotingClassifier(
        estimators=[
            (
                "svm",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("clip", model_utils.ZScoreClipper(5.0)),
                        ("clf", SVC(kernel="rbf", C=5.0, gamma="scale", probability=True, random_state=42)),
                    ]
                ),
            ),
            ("rf", RandomForestClassifier(n_estimators=300, max_features="sqrt", random_state=42, n_jobs=1)),
            ("et", ExtraTreesClassifier(n_estimators=300, max_features="sqrt", random_state=42, n_jobs=1)),
            (
                "lr",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("clip", model_utils.ZScoreClipper(5.0)),
                        ("clf", LogisticRegression(C=1.5, max_iter=2000, random_state=42)),
                    ]
                ),
            ),
        ],
        voting="soft",
        weights=[1.2, 1.0, 1.1, 1.0],
    )


def _build_legacy_deep_ml_model() -> VotingClassifier:
    """Düzeltme öncesi yüksek C değerine sahip Derin+ML modeli."""
    return VotingClassifier(
        estimators=[
            (
                "logreg",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("clip", model_utils.ZScoreClipper(5.0)),
                        ("clf", LogisticRegression(C=1.0, max_iter=2000, random_state=42)),
                    ]
                ),
            ),
            (
                "linsvc",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("clip", model_utils.ZScoreClipper(5.0)),
                        (
                            "clf",
                            CalibratedClassifierCV(
                                LinearSVC(C=0.35, max_iter=3000, random_state=42),
                                cv=3,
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


def evaluate_all_models_overfitting(
    include_deep: bool = True, use_legacy: bool = False
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Model mimarileri ve öznitelik grupları için tam overfitting analiz DataFrame'i döndürür."""
    df_orig = pd.read_csv(RESULTS_DIR / "features.csv")
    df_comp = pd.read_csv(RESULTS_DIR / "complex_test_features.csv")
    test_files = set(
        x["filename"] for x in json.loads((RESULTS_DIR / "test_split_files.json").read_text(encoding="utf-8"))
    )
    feature_cols: List[str] = json.loads((MODELS_DIR / "feature_columns.json").read_text(encoding="utf-8"))
    le = joblib.load(MODELS_DIR / "label_encoder.pkl")
    n_classes = len(le.classes_)

    df_train = df_orig[~df_orig["filename"].isin(test_files)].reset_index(drop=True)
    df_test_plain = df_orig[df_orig["filename"].isin(test_files)].reset_index(drop=True)

    X_tr = df_train[feature_cols].to_numpy(dtype=np.float64)
    y_tr = le.transform(df_train["label"].to_numpy())
    X_tp = df_test_plain[feature_cols].to_numpy(dtype=np.float64)
    y_tp = le.transform(df_test_plain["label"].to_numpy())
    X_tc = df_comp[feature_cols].to_numpy(dtype=np.float64)
    y_tc = le.transform(df_comp["label"].to_numpy())

    # Gürültülü dağılım kayması stres testi (z-skor uzayında sigma=0.35, 3 tekrar ortalaması)
    feat_std = np.std(X_tr, axis=0) + 1e-8
    rng_noise = np.random.default_rng(123)
    X_tp_noisy_list = [X_tp + rng_noise.normal(0.0, 0.35, X_tp.shape) * feat_std for _ in range(3)]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(skf.split(X_tr, y_tr))

    rows: List[Dict[str, object]] = []

    def eval_tabular(model_name: str, category: str, tpl, col_idx: List[int]) -> None:
        tpl_st = _force_single_thread(clone(tpl))
        unpruned = _is_unpruned_tree_model(tpl_st)
        Xtr_s = X_tr[:, col_idx]
        Xtp_s = X_tp[:, col_idx]
        Xtc_s = X_tc[:, col_idx]

        tr_accs, val_accs, tr_lls, val_lls = [], [], [], []
        for tr_i, val_i in splits:
            m = _force_single_thread(clone(tpl_st))
            m.fit(Xtr_s[tr_i], y_tr[tr_i])
            pt = m.predict_proba(Xtr_s[tr_i])
            pv = m.predict_proba(Xtr_s[val_i])
            tr_accs.append(float(accuracy_score(y_tr[tr_i], pt.argmax(1))))
            val_accs.append(float(accuracy_score(y_tr[val_i], pv.argmax(1))))
            tr_lls.append(_safe_log_loss(y_tr[tr_i], pt, n_classes))
            val_lls.append(_safe_log_loss(y_tr[val_i], pv, n_classes))

        m_full = _force_single_thread(clone(tpl_st))
        m_full.fit(Xtr_s, y_tr)
        p_full_tr = m_full.predict_proba(Xtr_s)
        p_tp = m_full.predict_proba(Xtp_s)
        p_tc = m_full.predict_proba(Xtc_s)

        noisy_accs, noisy_lls = [], []
        for X_n in X_tp_noisy_list:
            pn = m_full.predict_proba(X_n[:, col_idx])
            noisy_accs.append(float(accuracy_score(y_tp, pn.argmax(1))))
            noisy_lls.append(_safe_log_loss(y_tp, pn, n_classes))

        rows.append(
            {
                "model": model_name,
                "category": category,
                "n_features": len(col_idx),
                "p_over_n": len(col_idx) / float(len(X_tr)),
                "unpruned_flag": unpruned,
                "train_acc": float(accuracy_score(y_tr, p_full_tr.argmax(1))),
                "cv_val_acc": float(np.mean(val_accs)),
                "cv_std": float(np.std(val_accs)),
                "plain_test_acc": float(accuracy_score(y_tp, p_tp.argmax(1))),
                "complex_test_acc": float(accuracy_score(y_tc, p_tc.argmax(1))),
                "noisy_test_acc": float(np.mean(noisy_accs)),
                "train_logloss": float(np.mean(tr_lls)),
                "train_full_logloss": _safe_log_loss(y_tr, p_full_tr, n_classes),
                "cv_val_logloss": float(np.mean(val_lls)),
                "plain_test_logloss": _safe_log_loss(y_tp, p_tp, n_classes),
                "complex_test_logloss": _safe_log_loss(y_tc, p_tc, n_classes),
                "noisy_test_logloss": float(np.mean(noisy_lls)),
            }
        )

    all_idx = list(range(len(feature_cols)))
    baselines = (
        _build_legacy_classical_baselines()
        if use_legacy
        else model_utils.build_classical_baselines()
    )
    for name, tpl in baselines.items():
        eval_tabular(name, "Klasik Model", tpl, all_idx)

    cls_ens_tpl = (
        _build_legacy_classical_ensemble()
        if use_legacy
        else model_utils.build_classical_ensemble()
    )
    eval_tabular("Klasik Ensemble (81)", "Ana Model", cls_ens_tpl, all_idx)

    # Ablasyon grupları (Renk / Şekil / Doku)
    color_idx = [i for i, c in enumerate(feature_cols) if c.startswith("color_")]
    shape_idx = [i for i, c in enumerate(feature_cols) if c.startswith("shape_")]
    texture_idx = [i for i, c in enumerate(feature_cols) if c.startswith("texture_")]
    eval_tabular("Ablasyon: Sadece Renk (21)", "Ablasyon", cls_ens_tpl, color_idx)
    eval_tabular("Ablasyon: Sadece Şekil (35)", "Ablasyon", cls_ens_tpl, shape_idx)
    eval_tabular("Ablasyon: Sadece Doku (25)", "Ablasyon", cls_ens_tpl, texture_idx)

    # Derin+ML ve Hibrit modeller
    if include_deep:
        deep_mats = _extract_deep_matrices(df_train, df_test_plain, df_comp)
        if deep_mats is not None:
            X_d_tr, X_d_tp, X_d_tc = deep_mats
            d_std = np.std(X_d_tr, axis=0) + 1e-8
            rng_dn = np.random.default_rng(123)
            X_d_noisy_list = [X_d_tp + rng_dn.normal(0.0, 0.35, X_d_tp.shape) * d_std for _ in range(3)]

            deep_tpl = _force_single_thread(
                _build_legacy_deep_ml_model()
                if use_legacy
                else model_utils.build_deep_ml_model()
            )
            d_tr_accs, d_val_accs, d_tr_lls, d_val_lls = [], [], [], []
            h_tr_accs, h_val_accs, h_tr_lls, h_val_lls = [], [], [], []

            for tr_i, val_i in splits:
                dm = _force_single_thread(clone(deep_tpl)).fit(X_d_tr[tr_i], y_tr[tr_i])
                cm = _force_single_thread(clone(cls_ens_tpl)).fit(X_tr[tr_i], y_tr[tr_i])

                p_dt = dm.predict_proba(X_d_tr[tr_i])
                p_dv = dm.predict_proba(X_d_tr[val_i])
                d_tr_accs.append(float(accuracy_score(y_tr[tr_i], p_dt.argmax(1))))
                d_val_accs.append(float(accuracy_score(y_tr[val_i], p_dv.argmax(1))))
                d_tr_lls.append(_safe_log_loss(y_tr[tr_i], p_dt, n_classes))
                d_val_lls.append(_safe_log_loss(y_tr[val_i], p_dv, n_classes))

                p_ct = cm.predict_proba(X_tr[tr_i])
                p_cv = cm.predict_proba(X_tr[val_i])
                p_ht = 0.45 * p_ct + 0.55 * p_dt
                p_hv = 0.45 * p_cv + 0.55 * p_dv
                h_tr_accs.append(float(accuracy_score(y_tr[tr_i], p_ht.argmax(1))))
                h_val_accs.append(float(accuracy_score(y_tr[val_i], p_hv.argmax(1))))
                h_tr_lls.append(_safe_log_loss(y_tr[tr_i], p_ht, n_classes))
                h_val_lls.append(_safe_log_loss(y_tr[val_i], p_hv, n_classes))

            dm_full = _force_single_thread(clone(deep_tpl)).fit(X_d_tr, y_tr)
            cm_full = _force_single_thread(clone(cls_ens_tpl)).fit(X_tr, y_tr)

            p_d_tr = dm_full.predict_proba(X_d_tr)
            p_d_tp = dm_full.predict_proba(X_d_tp)
            p_d_tc = dm_full.predict_proba(X_d_tc)
            dn_accs, dn_lls = [], []
            for X_dn in X_d_noisy_list:
                pdn = dm_full.predict_proba(X_dn)
                dn_accs.append(float(accuracy_score(y_tp, pdn.argmax(1))))
                dn_lls.append(_safe_log_loss(y_tp, pdn, n_classes))

            eff_deep_dim = _effective_feature_dim(dm_full, int(X_d_tr.shape[1]))
            rows.append(
                {
                    "model": "Derin+ML (MobileNetV2)",
                    "category": "Ana Model",
                    "n_features": eff_deep_dim,
                    "p_over_n": eff_deep_dim / float(len(X_d_tr)),
                    "unpruned_flag": False,
                    "train_acc": float(accuracy_score(y_tr, p_d_tr.argmax(1))),
                    "cv_val_acc": float(np.mean(d_val_accs)),
                    "cv_std": float(np.std(d_val_accs)),
                    "plain_test_acc": float(accuracy_score(y_tp, p_d_tp.argmax(1))),
                    "complex_test_acc": float(accuracy_score(y_tc, p_d_tc.argmax(1))),
                    "noisy_test_acc": float(np.mean(dn_accs)),
                    "train_logloss": float(np.mean(d_tr_lls)),
                    "train_full_logloss": _safe_log_loss(y_tr, p_d_tr, n_classes),
                    "cv_val_logloss": float(np.mean(d_val_lls)),
                    "plain_test_logloss": _safe_log_loss(y_tp, p_d_tp, n_classes),
                    "complex_test_logloss": _safe_log_loss(y_tc, p_d_tc, n_classes),
                    "noisy_test_logloss": float(np.mean(dn_lls)),
                }
            )

            p_c_tr = cm_full.predict_proba(X_tr)
            p_c_tp = cm_full.predict_proba(X_tp)
            p_c_tc = cm_full.predict_proba(X_tc)
            p_h_tr = 0.45 * p_c_tr + 0.55 * p_d_tr
            p_h_tp = 0.45 * p_c_tp + 0.55 * p_d_tp
            p_h_tc = 0.45 * p_c_tc + 0.55 * p_d_tc
            hn_accs, hn_lls = [], []
            for X_cn, X_dn in zip(X_tp_noisy_list, X_d_noisy_list):
                phn = 0.45 * cm_full.predict_proba(X_cn) + 0.55 * dm_full.predict_proba(X_dn)
                hn_accs.append(float(accuracy_score(y_tp, phn.argmax(1))))
                hn_lls.append(_safe_log_loss(y_tp, phn, n_classes))

            rows.append(
                {
                    "model": "Hibrit Model (Ana Model)",
                    "category": "Ana Model",
                    "n_features": len(feature_cols) + eff_deep_dim,
                    "p_over_n": (len(feature_cols) + eff_deep_dim) / float(len(X_tr)),
                    "unpruned_flag": _is_unpruned_tree_model(cls_ens_tpl),
                    "train_acc": float(accuracy_score(y_tr, p_h_tr.argmax(1))),
                    "cv_val_acc": float(np.mean(h_val_accs)),
                    "cv_std": float(np.std(h_val_accs)),
                    "plain_test_acc": float(accuracy_score(y_tp, p_h_tp.argmax(1))),
                    "complex_test_acc": float(accuracy_score(y_tc, p_h_tc.argmax(1))),
                    "noisy_test_acc": float(np.mean(hn_accs)),
                    "train_logloss": float(np.mean(h_tr_lls)),
                    "train_full_logloss": _safe_log_loss(y_tr, p_h_tr, n_classes),
                    "cv_val_logloss": float(np.mean(h_val_lls)),
                    "plain_test_logloss": _safe_log_loss(y_tp, p_h_tp, n_classes),
                    "complex_test_logloss": _safe_log_loss(y_tc, p_h_tc, n_classes),
                    "noisy_test_logloss": float(np.mean(hn_lls)),
                }
            )

    df_raw = pd.DataFrame(rows)
    df_scored = compute_overfitting_probability_df(df_raw)
    df_lc = compute_learning_curve_df(cls_ens_tpl, X_tr, y_tr, n_classes=n_classes)
    return df_scored, df_lc


def plot_overfitting_dashboard(
    df: pd.DataFrame,
    df_lc: pd.DataFrame,
    title_suffix: str,
    save_path: Path,
) -> None:
    """4 panelli Pandas Overfitting Olasılığı ve Genelleme Analiz Grafiği (250 DPI)."""
    apply_academic_style()
    df_sorted = df.sort_values("overfit_probability_pct", ascending=True).reset_index(drop=True)

    fig, axes = plt.subplots(2, 2, figsize=(17.5, 11.8), dpi=DPI, facecolor="white")
    ax1, ax2 = axes[0, 0], axes[0, 1]
    ax3, ax4 = axes[1, 0], axes[1, 1]

    # --- Panel 1: Overfitting Olasılığı (%) ---
    colors = [
        "#C0392B" if v >= 60.0 else ("#E67E22" if v >= 30.0 else "#27AE60")
        for v in df_sorted["overfit_probability_pct"]
    ]
    y_pos = np.arange(len(df_sorted))
    bars = ax1.barh(
        y_pos,
        df_sorted["overfit_probability_pct"],
        height=0.66,
        color=colors,
        edgecolor="#222222",
        linewidth=0.75,
    )
    ax1.axvline(30.0, color="#27AE60", linestyle="--", linewidth=1.2, alpha=0.85, label="Düşük Risk Sınırı (%30)")
    ax1.axvline(60.0, color="#C0392B", linestyle="--", linewidth=1.2, alpha=0.85, label="Yüksek Risk Sınırı (%60)")
    for bar, val, rlbl in zip(bars, df_sorted["overfit_probability_pct"], df_sorted["risk_level"]):
        ax1.text(
            val + 1.2,
            bar.get_y() + bar.get_height() / 2.0,
            f"%{val:.1f} ({rlbl})",
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold",
            color="#222222",
        )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(df_sorted["model"], fontweight="bold", fontsize=8.8)
    ax1.set_xlim(0, 115)
    ax1.set_xlabel("Overfitting Olasılığı / Risk Skoru (%)")
    ax1.set_title("A) Model Bazlı Overfitting Olasılığı (%)", pad=10)
    ax1.legend(loc="lower right", fontsize=8.5)
    ax1.grid(axis="x", alpha=0.3)
    ax1.grid(axis="y", visible=False)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # --- Panel 2: Train vs CV Val vs Complex Test Log-Loss (Ezberleme Açığı) ---
    x_ll = np.arange(len(df_sorted))
    w = 0.27
    ax2.bar(x_ll - w, df_sorted["train_logloss"], w, label="Eğitim (Train) Log-Loss", color="#2E86AB", edgecolor="#1B4F72", linewidth=0.6)
    ax2.bar(x_ll, df_sorted["cv_val_logloss"], w, label="5-Fold CV Val Log-Loss", color="#F39C12", edgecolor="#9A6300", linewidth=0.6)
    ax2.bar(x_ll + w, df_sorted["complex_test_logloss"], w, label="Beton/Toprak Test Log-Loss", color="#C0392B", edgecolor="#7B241C", linewidth=0.6)
    ax2.set_xticks(x_ll)
    ax2.set_xticklabels(df_sorted["model"], rotation=32, ha="right", fontsize=8.0, fontweight="bold")
    ax2.set_ylabel("Log-Loss (Düşük = Daha İyi)")
    ax2.set_title("B) Olasılıksal Ezberleme Analizi: Train vs CV vs Test Log-Loss", pad=10)
    ax2.legend(loc="upper left", fontsize=8.5)
    ax2.grid(axis="y", alpha=0.3)
    ax2.grid(axis="x", visible=False)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # --- Panel 3: Overfitting Risk Bileşen Dağılımı (Stacked Bar - Pandas) ---
    c1 = df_sorted["comp_acc_gap_pct"].to_numpy()
    c2 = df_sorted["comp_ll_infl_pct"].to_numpy()
    c3 = df_sorted["comp_fragil_pct"].to_numpy()
    c4 = df_sorted["comp_memorize_pct"].to_numpy()

    ax3.barh(y_pos, c1, height=0.64, label="Doğruluk Farkı (%30 maks)", color="#2980B9")
    ax3.barh(y_pos, c2, left=c1, height=0.64, label="Log-Loss Şişmesi (%35 maks)", color="#E67E22")
    ax3.barh(y_pos, c3, left=c1 + c2, height=0.64, label="Gürültü Kırılganlığı (%20 maks)", color="#8E44AD")
    ax3.barh(y_pos, c4, left=c1 + c2 + c3, height=0.64, label="Aşırı Özgüven/Budamasız Ağaç (%15 maks)", color="#C0392B")
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(df_sorted["model"], fontweight="bold", fontsize=8.8)
    ax3.set_xlim(0, 105)
    ax3.set_xlabel("Bileşen Katkısı (Puan / %)")
    ax3.set_title("C) Overfitting Riskini Oluşturan Alt Bileşenler", pad=10)
    ax3.legend(loc="lower right", fontsize=8.0)
    ax3.grid(axis="x", alpha=0.3)
    ax3.grid(axis="y", visible=False)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    # --- Panel 4: Öğrenme Eğrisi (Train vs CV Val Log-Loss & Accuracy) ---
    ax4_r = ax4.twinx()
    l1 = ax4.plot(
        df_lc["train_samples"],
        df_lc["train_ll_mean"],
        marker="o",
        linewidth=2.2,
        color="#2E86AB",
        label="Eğitim Log-Loss",
    )
    l2 = ax4.plot(
        df_lc["train_samples"],
        df_lc["val_ll_mean"],
        marker="s",
        linewidth=2.2,
        color="#C0392B",
        label="5-Fold CV Val Log-Loss",
    )
    ax4.fill_between(
        df_lc["train_samples"],
        df_lc["train_ll_mean"],
        df_lc["val_ll_mean"],
        color="#E74C3C",
        alpha=0.14,
        label="Genelleme Kayıp Açığı",
    )
    l3 = ax4_r.plot(
        df_lc["train_samples"],
        df_lc["val_acc_mean"] * 100.0,
        marker="^",
        linestyle="--",
        linewidth=1.8,
        color="#27AE60",
        label="5-Fold CV Doğruluk (%)",
    )
    ax4.set_xlabel("Eğitim Örnek Sayısı")
    ax4.set_ylabel("Log-Loss", color="#222222")
    ax4_r.set_ylabel("Doğruluk (%)", color="#1E8449")
    ax4_r.set_ylim(90, 101.5)
    ax4.set_title("D) Klasik Ensemble Öğrenme Eğrisi (Train vs Val Kayıp Açığı)", pad=10)

    handles1, labels1 = ax4.get_legend_handles_labels()
    handles2, labels2 = ax4_r.get_legend_handles_labels()
    ax4.legend(handles1 + handles2, labels1 + labels2, loc="center right", fontsize=8.2)
    ax4.grid(True, alpha=0.3)
    ax4.spines["top"].set_visible(False)
    ax4_r.spines["top"].set_visible(False)

    fig.suptitle(
        f"Pandas Tabanlı Overfitting Olasılığı ve Genelleme Tanı Paneli — {title_suffix}",
        fontsize=14.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.965])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Grafik kaydedildi: {save_path}")


def plot_before_after_comparison(
    df_before: pd.DataFrame, df_after: pd.DataFrame, save_path: Path
) -> None:
    """Öncesi vs Sonrası Overfitting Olasılığı ve Log-Loss Açığı Karşılaştırma Grafiği."""
    apply_academic_style()
    merged = pd.merge(
        df_before[["model", "overfit_probability_pct", "ll_gap_max", "noisy_test_acc", "complex_test_acc"]],
        df_after[["model", "overfit_probability_pct", "ll_gap_max", "noisy_test_acc", "complex_test_acc"]],
        on="model",
        suffixes=("_before", "_after"),
    )
    merged = merged.sort_values("overfit_probability_pct_before", ascending=True).reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.8), dpi=DPI, facecolor="white")
    y = np.arange(len(merged))
    h = 0.36

    # Sol panel: Overfitting Olasılığı Öncesi vs Sonrası
    ax = axes[0]
    b1 = ax.barh(y - h / 2, merged["overfit_probability_pct_before"], h, color="#E74C3C", edgecolor="#7B241C", label="Düzeltme Öncesi (%)")
    b2 = ax.barh(y + h / 2, merged["overfit_probability_pct_after"], h, color="#27AE60", edgecolor="#145A32", label="Düzeltme Sonrası (%)")
    ax.axvline(30.0, color="#27AE60", linestyle="--", linewidth=1.1, alpha=0.8)
    ax.axvline(60.0, color="#C0392B", linestyle="--", linewidth=1.1, alpha=0.8)
    for bar in b1:
        w_val = bar.get_width()
        ax.text(w_val + 1.0, bar.get_y() + bar.get_height() / 2.0, f"%{w_val:.1f}", va="center", ha="left", fontsize=8.0, color="#7B241C", fontweight="bold")
    for bar in b2:
        w_val = bar.get_width()
        ax.text(w_val + 1.0, bar.get_y() + bar.get_height() / 2.0, f"%{w_val:.1f}", va="center", ha="left", fontsize=8.0, color="#145A32", fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(merged["model"], fontweight="bold", fontsize=9.0)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Overfitting Olasılığı (%) — Düşük Daha İyi")
    ax.set_title("A) Overfitting Olasılığı: Düzeltme Öncesi vs Sonrası", pad=10)
    ax.legend(loc="lower right", fontsize=9.0)
    ax.grid(axis="x", alpha=0.3)
    ax.grid(axis="y", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Sağ panel: Gürültülü Stres Testi Doğruluğu & Log-Loss Açığı
    ax2 = axes[1]
    b3 = ax2.barh(y - h / 2, merged["ll_gap_max_before"], h, color="#E67E22", edgecolor="#935116", label="Öncesi Maks Log-Loss Açığı")
    b4 = ax2.barh(y + h / 2, merged["ll_gap_max_after"], h, color="#2E86AB", edgecolor="#1B4F72", label="Sonrası Maks Log-Loss Açığı")
    for bar in b3:
        w_val = bar.get_width()
        ax2.text(w_val + 0.004, bar.get_y() + bar.get_height() / 2.0, f"{w_val:.3f}", va="center", ha="left", fontsize=8.0, color="#935116", fontweight="bold")
    for bar in b4:
        w_val = bar.get_width()
        ax2.text(w_val + 0.004, bar.get_y() + bar.get_height() / 2.0, f"{w_val:.3f}", va="center", ha="left", fontsize=8.0, color="#1B4F72", fontweight="bold")

    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(merged))
    ax2.set_xlim(0, max(merged["ll_gap_max_before"].max(), merged["ll_gap_max_after"].max()) * 1.24)
    ax2.set_xlabel("En Kötü Değerlendirme − Eğitim Log-Loss Açığı (Düşük Daha İyi)")
    ax2.set_title("B) Train-Test Log-Loss Açığı: Düzeltme Öncesi vs Sonrası", pad=10)
    ax2.legend(loc="lower right", fontsize=9.0)
    ax2.grid(axis="x", alpha=0.3)
    ax2.grid(axis="y", visible=False)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "Overfitting Düzeltme Etkisi: Düzenlileştirme ve Ağaç Budama Öncesi vs. Sonrası",
        fontsize=14.0,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    fig.savefig(save_path, dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Karşılaştırma grafiği kaydedildi: {save_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pandas tabanlı overfitting olasılık analizi.")
    parser.add_argument(
        "--stage",
        choices=["before", "after", "both"],
        default="after",
        help="Analiz aşaması: before (düzeltme öncesi), after (düzeltme sonrası), both (ikisi + kıyas)",
    )
    parser.add_argument(
        "--no-deep",
        action="store_true",
        help="Derin+ML ve Hibrit değerlendirmeyi atla (yalnızca klasik modeller)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="results/ klasörüne dosya yazmadan yalnızca Pandas tablolarını konsola yazdır",
    )
    args = parser.parse_args()

    cols_show = [
        "model",
        "train_acc",
        "cv_val_acc",
        "plain_test_acc",
        "complex_test_acc",
        "train_logloss",
        "cv_val_logloss",
        "complex_test_logloss",
        "overfit_probability_pct",
        "risk_level",
    ]

    df_before_mem: Optional[pd.DataFrame] = None
    if args.stage in ("before", "both"):
        df_before_mem, df_lc_before = evaluate_all_models_overfitting(
            include_deep=not args.no_deep, use_legacy=True
        )
        if not args.dry_run:
            df_before_mem.to_csv(RESULTS_DIR / "overfitting_report_before.csv", index=False, encoding="utf-8")
            plot_overfitting_dashboard(
                df_before_mem,
                df_lc_before,
                title_suffix="Düzeltme Öncesi (Budamasız / Zayıf Düzenlileştirme)",
                save_path=RESULTS_DIR / "overfitting_probability_before.png",
            )
        print("\n================ PANDAS OVERFITTING RAPORU (ÖNCESİ) ================")
        print(df_before_mem[cols_show].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        print("====================================================================\n")

    if args.stage in ("after", "both"):
        df_after, df_lc_after = evaluate_all_models_overfitting(
            include_deep=not args.no_deep, use_legacy=False
        )
        if not args.dry_run:
            df_after.to_csv(RESULTS_DIR / "overfitting_report.csv", index=False, encoding="utf-8")
            plot_overfitting_dashboard(
                df_after,
                df_lc_after,
                title_suffix="Düzeltme Sonrası (Düzenlileştirilmiş Modeller)",
                save_path=RESULTS_DIR / "overfitting_probability.png",
            )
        print("\n================ PANDAS OVERFITTING RAPORU (SONRASI) ================")
        print(df_after[cols_show].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        print("=====================================================================\n")

        before_csv = RESULTS_DIR / "overfitting_report_before.csv"
        df_b = df_before_mem if df_before_mem is not None else (pd.read_csv(before_csv) if before_csv.exists() else None)
        if df_b is not None:
            if not args.dry_run:
                plot_before_after_comparison(
                    df_b, df_after, RESULTS_DIR / "overfitting_before_after.png"
                )
            comp = pd.merge(
                df_b[["model", "train_acc", "complex_test_acc", "train_logloss", "complex_test_logloss", "overfit_probability_pct"]],
                df_after[["model", "train_acc", "complex_test_acc", "train_logloss", "complex_test_logloss", "overfit_probability_pct"]],
                on="model",
                suffixes=("_once", "_sonra"),
            )
            comp["overfit_degisim_puan"] = comp["overfit_probability_pct_sonra"] - comp["overfit_probability_pct_once"]
            print("\n================ ÖNCESİ vs SONRASI ÖZET TABLO ================")
            print(comp.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
            print("==============================================================\n")

    sys.stdout.flush()


if __name__ == "__main__":
    main()
