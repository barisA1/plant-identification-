"""Gerçekçi beton/asfalt ve toprak arka planları üreten ve yaprak birleştiren modül."""

import cv2
import numpy as np


def _multi_scale_noise(h: int, w: int, rng: np.random.Generator, scales_weights) -> np.ndarray:
    """Çok ölçekli yumuşatılmış gürültü haritası üretir ([-1, 1] aralığına yakın)."""
    acc = np.zeros((h, w), dtype=np.float32)
    total_w = 0.0
    for ksize, weight in scales_weights:
        raw = rng.normal(0.0, 1.0, (h, w)).astype(np.float32)
        if ksize > 1:
            k = ksize if ksize % 2 == 1 else ksize + 1
            raw = cv2.GaussianBlur(raw, (k, k), 0)
            std = float(np.std(raw)) + 1e-6
            raw = raw / std
        acc += raw * float(weight)
        total_w += float(weight)
    return acc / max(total_w, 1e-6)


def _lighting_gradient(h: int, w: int, rng: np.random.Generator, strength: float = 18.0) -> np.ndarray:
    """Dış mekan düzensiz aydınlatma gradyanı üretir."""
    angle = float(rng.uniform(0.0, 2.0 * np.pi))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx = (xx / max(w - 1, 1)) - 0.5
    yy = (yy / max(h - 1, 1)) - 0.5
    grad = xx * np.cos(angle) + yy * np.sin(angle)
    # Hafif radyal vinyet / güneş lekesi
    cx = float(rng.uniform(-0.25, 0.25))
    cy = float(rng.uniform(-0.25, 0.25))
    radial = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / 0.35) - 0.5
    return (grad * strength + radial * (strength * 0.65)).astype(np.float32)


def generate_concrete_bg(h: int, w: int, seed: int = 0) -> np.ndarray:
    """Çok ölçekli gri gürültü, ince çatlak/çukur benekleri ve aydınlatma gradyanlı beton dokusu."""
    rng = np.random.default_rng(seed)

    # Temel beton/asfalt gri tonu (hafif soğuk veya sıcak mineral tonuyla)
    base_lum = float(rng.uniform(118.0, 158.0))
    tint_b = float(rng.uniform(-5.0, 6.0))
    tint_g = float(rng.uniform(-3.0, 4.0))
    tint_r = float(rng.uniform(-4.0, 5.0))

    # Çok ölçekli yüzey pürüzlülüğü
    macro = _multi_scale_noise(
        h, w, rng, [(45, 0.45), (17, 0.30), (7, 0.15), (1, 0.10)]
    )
    fine_grain = rng.normal(0.0, 7.5, (h, w)).astype(np.float32)
    illum = _lighting_gradient(h, w, rng, strength=float(rng.uniform(12.0, 24.0)))

    lum = base_lum + macro * 18.0 + fine_grain + illum

    bg = np.zeros((h, w, 3), dtype=np.float32)
    bg[:, :, 0] = lum + tint_b + rng.normal(0.0, 2.0, (h, w))
    bg[:, :, 1] = lum + tint_g + rng.normal(0.0, 2.0, (h, w))
    bg[:, :, 2] = lum + tint_r + rng.normal(0.0, 2.0, (h, w))

    # Küçük koyu çukurlar ve açık agrega (kum/taş) benekleri
    n_specks = max(80, int((h * w) / 420))
    for _ in range(n_specks):
        sx = int(rng.integers(0, w))
        sy = int(rng.integers(0, h))
        rad = int(rng.integers(1, 4))
        delta = float(rng.choice([-1.0, 1.0]) * rng.uniform(18.0, 42.0))
        color = np.clip(bg[sy, sx] + delta, 25, 235)
        cv2.circle(bg, (sx, sy), rad, color.tolist(), -1, lineType=cv2.LINE_AA)

    # 1-3 adet ince kılcal beton çatlağı
    n_cracks = int(rng.integers(1, 4))
    for _ in range(n_cracks):
        cx = float(rng.integers(0, w))
        cy = float(rng.integers(0, h))
        angle = float(rng.uniform(0, 2.0 * np.pi))
        steps = int(rng.integers(18, 45))
        pts = [(int(cx), int(cy))]
        for _ in range(steps):
            angle += float(rng.normal(0.0, 0.35))
            step_len = float(rng.uniform(4.0, 10.0))
            cx = float(np.clip(cx + np.cos(angle) * step_len, 0, w - 1))
            cy = float(np.clip(cy + np.sin(angle) * step_len, 0, h - 1))
            pts.append((int(cx), int(cy)))
        pts_arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
        crack_val = float(max(30.0, base_lum - rng.uniform(35.0, 58.0)))
        cv2.polylines(
            bg,
            [pts_arr],
            isClosed=False,
            color=(crack_val, crack_val + 1.0, crack_val + 2.0),
            thickness=1,
            lineType=cv2.LINE_AA,
        )

    bg = cv2.GaussianBlur(bg, (3, 3), 0.5)
    return np.clip(bg, 0, 255).astype(np.uint8)


def generate_soil_bg(h: int, w: int, seed: int = 0) -> np.ndarray:
    """Kahverengi toprak tonları, çakıl/taş tanecikleri ve organik dokulu gerçekçi zemin."""
    rng = np.random.default_rng(seed)

    # Toprak temel BGR tonları (kahverengi / nemli toprak: R > G > B)
    base_r = float(rng.uniform(92.0, 128.0))
    base_g = float(rng.uniform(68.0, 96.0))
    base_b = float(rng.uniform(48.0, 72.0))

    clumps = _multi_scale_noise(
        h, w, rng, [(37, 0.40), (15, 0.30), (7, 0.20), (3, 0.10)]
    )
    grain = rng.normal(0.0, 10.5, (h, w)).astype(np.float32)
    illum = _lighting_gradient(h, w, rng, strength=float(rng.uniform(14.0, 26.0)))

    bg = np.zeros((h, w, 3), dtype=np.float32)
    bg[:, :, 0] = base_b + clumps * 17.0 + grain * 0.75 + illum * 0.75
    bg[:, :, 1] = base_g + clumps * 21.0 + grain * 0.90 + illum * 0.90
    bg[:, :, 2] = base_r + clumps * 25.0 + grain * 1.05 + illum * 1.05

    # Küçük taş / çakıl tanecikleri (açık gri-bej ve koyu humus parçacıkları)
    n_pebbles = max(120, int((h * w) / 280))
    for _ in range(n_pebbles):
        px = int(rng.integers(0, w))
        py = int(rng.integers(0, h))
        ax1 = int(rng.integers(1, 5))
        ax2 = int(rng.integers(1, 4))
        rot = float(rng.uniform(0, 180))
        if rng.random() < 0.45:
            # Açık taş / kum taneciği
            tone = float(rng.uniform(125.0, 175.0))
            col = (tone * 0.88, tone * 0.94, tone)
        else:
            # Koyu organik toprak topağı
            dark = float(rng.uniform(28.0, 58.0))
            col = (dark * 0.72, dark * 0.86, dark * 1.10)
        cv2.ellipse(bg, (px, py), (ax1, ax2), rot, 0, 360, col, -1, lineType=cv2.LINE_AA)

    # İnce kuru dal / organik lif çizgileri
    n_fibers = int(rng.integers(8, 20))
    for _ in range(n_fibers):
        x1 = int(rng.integers(0, w))
        y1 = int(rng.integers(0, h))
        length = float(rng.uniform(8.0, 28.0))
        ang = float(rng.uniform(0.0, 2.0 * np.pi))
        x2 = int(np.clip(x1 + np.cos(ang) * length, 0, w - 1))
        y2 = int(np.clip(y1 + np.sin(ang) * length, 0, h - 1))
        fib_col = (
            float(rng.uniform(45.0, 80.0)),
            float(rng.uniform(62.0, 102.0)),
            float(rng.uniform(85.0, 132.0)),
        )
        cv2.line(bg, (x1, y1), (x2, y2), fib_col, 1, lineType=cv2.LINE_AA)

    bg = cv2.GaussianBlur(bg, (3, 3), 0.6)
    return np.clip(bg, 0, 255).astype(np.uint8)


def composite_leaf_on_bg(
    leaf_bgr: np.ndarray,
    leaf_mask: np.ndarray,
    bg_type: str = "concrete",
    seed: int = 0,
) -> np.ndarray:
    """Yaprağı yumuşak maske, gerçekçi gölge ve hafif dış mekan ışık varyasyonuyla zemine yerleştirir."""
    rng = np.random.default_rng(seed)
    h, w = leaf_bgr.shape[:2]

    if bg_type.strip().lower() == "soil":
        bg = generate_soil_bg(h, w, seed=seed)
    else:
        bg = generate_concrete_bg(h, w, seed=seed)

    # Maskeyi ikili [0, 1] formuna getir
    mask_bin = (leaf_mask > 127).astype(np.float32)

    # 1) Yaprağın altına kaydırılmış yumuşak koyu gölge (drop shadow)
    shift_x = int(rng.integers(5, 11))
    shift_y = int(rng.integers(6, 12))
    m_shift = np.float32([[1.0, 0.0, shift_x], [0.0, 1.0, shift_y]])
    shadow_mask = cv2.warpAffine(
        mask_bin,
        m_shift,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    shadow_soft = cv2.GaussianBlur(shadow_mask, (17, 17), 5.5)
    shadow_strength = float(rng.uniform(0.32, 0.45))

    bg_float = bg.astype(np.float32)
    bg_shadowed = bg_float * (1.0 - shadow_soft[:, :, None] * shadow_strength)

    # 2) Yaprak üzerinde hafif dış mekan parlaklık/kontrast varyasyonu
    alpha_contrast = float(rng.uniform(0.94, 1.06))
    beta_bright = float(rng.uniform(-6.0, 6.0))
    leaf_lit = np.clip(leaf_bgr.astype(np.float32) * alpha_contrast + beta_bright, 0.0, 255.0)

    # 3) Yaprak maskesini hafif Gaussian feathering ile yumuşat ve birleştir
    alpha_mask = cv2.GaussianBlur(mask_bin, (3, 3), 0.75)
    # Yaprak çekirdeğini tam opak tut, yalnızca 1-2 px sınırda yumuşak geçiş sağla
    core = cv2.erode((mask_bin * 255).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
    alpha_mask[core] = 1.0
    alpha_3 = alpha_mask[:, :, None]

    composite = leaf_lit * alpha_3 + bg_shadowed * (1.0 - alpha_3)
    return np.clip(composite, 0, 255).astype(np.uint8)
