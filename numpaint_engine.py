"""
NumPaint — раскраска по номерам.
Пайплайн: 0) подготовка изображения; 1) квантование; 2) упрощение границ;
3) отслеживание границ; 4) сегментация границ (связные области); 5) расстановка меток.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple, Any

import numpy as np
import cv2

try:
    from skimage import segmentation as sk_seg
    from skimage.morphology import skeletonize as _skel_skeletonize
    _HAS_SKIMAGE = True
except ImportError:
    sk_seg = None
    _skel_skeletonize = None
    _HAS_SKIMAGE = False

LABELS = "1234567890ABCDEFGHIJKLMNOPQRSTUVWXYZ"
MAX_SIZE = 2000  # рабочее разрешение для квантования (больше = детальнее, как в эталоне)
MIN_WORKING_SIZE = 600  # минимальная сторона для качественной обработки; меньшие изображения апскейлятся

# A4 в пикселях при 300 DPI (печать высокого качества)
A4_MM = (210.0, 297.0)
A4_DPI = 300
A4_WIDTH_PX = int(A4_MM[0] * A4_DPI / 25.4)
A4_HEIGHT_PX = int(A4_MM[1] * A4_DPI / 25.4)

# Пайплайн: подготовка → квантование → очистка карты зон → векторизация границ → сегментация границ → расстановка меток
PIPELINE_STEPS = [
    "Подготовка изображения",
    "Квантование изображения",
    "Очистка карты зон",
    "Векторизация границ",
    "Сегментация границ",
    "Расстановка меток",
]


# --- Этап 0: Подготовка изображения ---


@dataclass
class ImageQualityAssessment:
    """Результат анализа качества изображения перед обработкой."""
    sharpness: float          # дисперсия Лапласиана (чем выше — тем чётче)
    width: int
    height: int
    total_pixels: int
    min_side: int
    max_side: int
    needs_upscale: bool       # True если изображение слишком мелкое
    needs_sharpen: bool       # True если размыто
    needs_denoise: bool       # True если заметный шум
    noise_estimate: float     # оценка уровня шума (0..1)


def _assess_image_quality(img: np.ndarray) -> ImageQualityAssessment:
    """
    Попиксельный анализ качества исходного изображения.
    Оценивает резкость (sharpness), разрешение, шум.
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_f = gray.astype(np.float64)

    # 1) Резкость — дисперсия Лапласиана (классический focus measure)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    sharpness = float(np.var(laplacian))

    # 2) Разрешение
    min_side = min(w, h)
    max_side = max(w, h)
    total_pixels = w * h

    # 3) Оценка шума: дисперсия в локально «плоских» областях (низкий градиент)
    gx = cv2.Sobel(gray_f, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    flat_mask = grad_mag < np.percentile(grad_mag, 70)
    if np.any(flat_mask):
        flat_pixels = gray_f[flat_mask]
        local_var = np.var(flat_pixels)
        # нормализуем: типичный шум даёт var ~ 50-200 в 8-bit
        noise_estimate = min(1.0, local_var / 200.0)
    else:
        noise_estimate = 0.0

    needs_upscale = min_side < MIN_WORKING_SIZE and max_side < MAX_SIZE
    # пороги резкости: < 150 — сильно размыто, 150-400 — средне, > 400 — норма
    needs_sharpen = sharpness < 300
    # шум: если в плоских областях высокая вариация — есть шум
    needs_denoise = noise_estimate > 0.35

    return ImageQualityAssessment(
        sharpness=sharpness,
        width=w,
        height=h,
        total_pixels=total_pixels,
        min_side=min_side,
        max_side=max_side,
        needs_upscale=needs_upscale,
        needs_sharpen=needs_sharpen,
        needs_denoise=needs_denoise,
        noise_estimate=noise_estimate,
    )


def _resize_keep_aspect(
    img: np.ndarray,
    max_side: int,
    *,
    upscale_small: bool = True,
    min_target_side: int = MIN_WORKING_SIZE,
) -> np.ndarray:
    """Resize с сохранением пропорций. При upscale_small мелкие изображения апскейлятся."""
    h, w = img.shape[:2]
    current_max = max(w, h)
    current_min = min(w, h)

    if current_max > max_side:
        # downscale
        if w >= h:
            new_w = max_side
            new_h = int(round(h * max_side / w))
        else:
            new_h = max_side
            new_w = int(round(w * max_side / h))
        return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    if upscale_small and current_min < min_target_side and current_max < max_side:
        # upscale маленького изображения для лучшей детализации
        scale = min_target_side / current_min
        scale = min(scale, max_side / current_max)
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        new_w = min(new_w, max_side)
        new_h = min(new_h, max_side)
        return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

    return img


def _unsharp_mask(
    img: np.ndarray,
    amount: float = 1.2,
    radius: float = 1.0,
    threshold: int = 0,
) -> np.ndarray:
    """
    Unsharp mask для усиления резкости.
    amount: сила усиления (1.0 = без изменений, 1.5 = умеренно, 2.0 = сильно)
    radius: радиус размытия для маски (пиксели)
    """
    blurred = cv2.GaussianBlur(img, (0, 0), radius)
    diff = img.astype(np.float32) - blurred.astype(np.float32)
    if threshold > 0:
        low_contrast = np.abs(diff) < threshold
        diff[low_contrast] = 0
    sharpened = img.astype(np.float32) + amount * diff
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def _prepare_image(
    image: np.ndarray,
    max_side: int = MAX_SIZE,
    *,
    force_sharpen: Optional[bool] = None,
    force_denoise: Optional[bool] = None,
    quality: Optional[ImageQualityAssessment] = None,
) -> Tuple[np.ndarray, ImageQualityAssessment]:
    """
    Этап 0: Подготовка изображения к обработке.

    Попиксельно анализирует качество, при необходимости:
    - апскейлит мелкие изображения (Lanczos)
    - даунскейлит крупные (INTER_AREA)
    - усиливает резкость (unsharp mask) при размытии
    - убирает шум (bilateral) с сохранением границ
    - лёгкая контрастная коррекция при необходимости

    Возвращает (подготовленное BGR изображение, оценку качества).
    """
    if image.ndim == 2:
        img = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        img = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    else:
        img = image.copy()

    # 1) Анализ на исходном размере (до ресайза), чтобы понять «сырое» качество
    if quality is None:
        quality = _assess_image_quality(img)

    # 2) Ресайз
    img = _resize_keep_aspect(
        img,
        max_side,
        upscale_small=quality.needs_upscale,
        min_target_side=MIN_WORKING_SIZE,
    )

    # 3) Деноising — всегда лёгкий bilateral (edge-preserving), при сильном шуме — дополнительно
    d = 5
    sigma_color = 30 if quality.needs_denoise or (force_denoise is True) else 25
    sigma_space = 35 if quality.needs_denoise or (force_denoise is True) else 25
    img = cv2.bilateralFilter(img, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)

    if (quality.needs_denoise or force_denoise) and quality.noise_estimate > 0.5:
        # при очень сильном шуме — один проход fastNlMeans (медленно, но эффективно)
        try:
            img = cv2.fastNlMeansDenoisingColored(img, None, h=6, hForColorComponents=6, templateWindowSize=7, searchWindowSize=21)
        except cv2.error:
            pass

    # 4) Усиление резкости
    do_sharpen = force_sharpen if force_sharpen is not None else quality.needs_sharpen
    if do_sharpen:
        # адаптивная сила: чем сильнее размыто — тем агрессивнее
        amount = 1.15 + 0.4 * max(0, 1.0 - quality.sharpness / 300.0)
        amount = min(amount, 1.8)
        radius = 1.0 if quality.sharpness > 100 else 1.2
        img = _unsharp_mask(img, amount=amount, radius=radius, threshold=3)

    # 5) Пересчитать оценку после подготовки (для отладки/логов)
    quality_after = _assess_image_quality(img)

    return img, quality_after


def _segment_slic_and_palette(
    bgr: np.ndarray,
    n_segments: int = 600,
    compactness: float = 15.0,
    merge_thresh: float = 28.0,
    max_colors: int = 20,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Сегментация SLIC (цельные зоны) + объединение похожих соседних зон + палитра k-means.
    Возвращает color_index (индекс цвета на пиксель) и palette BGR.
    """
    h, w = bgr.shape[:2]
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb_float = np.asarray(rgb, dtype=np.float64) / 255.0

    labels = sk_seg.slic(rgb_float, n_segments=n_segments, compactness=compactness, sigma=0.5, start_label=1)
    n_slic = int(labels.max())
    if n_slic < 2:
        return _extract_palette_from_image(bgr, max_colors=max_colors, merge_dist=40.0)

    mean_lab = np.zeros((n_slic + 1, 3), dtype=np.float64)
    count = np.zeros(n_slic + 1, dtype=np.int32)
    for y in range(h):
        for x in range(w):
            lid = int(labels[y, x])
            mean_lab[lid] += lab[y, x]
            count[lid] += 1
    for i in range(0, n_slic + 1):
        if count[i] > 0:
            mean_lab[i] /= count[i]

    adj: dict = defaultdict(set)
    for y in range(h - 1):
        for x in range(w - 1):
            a, b = int(labels[y, x]), int(labels[y, x + 1])
            if a != b:
                adj[a].add(b)
                adj[b].add(a)
            a, b = int(labels[y, x]), int(labels[y + 1, x])
            if a != b:
                adj[a].add(b)
                adj[b].add(a)

    parent = list(range(n_slic + 1))

    def find(u: int) -> int:
        if parent[u] != u:
            parent[u] = find(parent[u])
        return parent[u]

    merge_sq = merge_thresh * merge_thresh
    merged = True
    while merged:
        merged = False
        for u in range(0, n_slic + 1):
            ru = find(u)
            if ru != u or count[ru] == 0:
                continue
            cu = mean_lab[ru]
            for v in list(adj[u]):
                rv = find(v)
                if rv == ru or count[rv] == 0:
                    continue
                cv = mean_lab[rv]
                d_sq = np.sum((cu - cv) ** 2)
                if d_sq < merge_sq:
                    total = count[ru] + count[rv]
                    mean_lab[ru] = (mean_lab[ru] * count[ru] + mean_lab[rv] * count[rv]) / total
                    count[ru] = total
                    count[rv] = 0
                    adj[ru] |= adj[rv]
                    parent[rv] = ru
                    merged = True
                    break

    roots = sorted(set(find(i) for i in range(0, n_slic + 1) if count[find(i)] > 0))
    old_to_new = {r: i for i, r in enumerate(roots)}
    merged_labels = np.zeros((h, w), dtype=np.int32)
    for y in range(h):
        for x in range(w):
            r = find(int(labels[y, x]))
            merged_labels[y, x] = old_to_new[r]
    merged_mean_lab = np.array([mean_lab[r] for r in roots], dtype=np.float64)
    n_merged = len(roots)
    if n_merged <= 1:
        return _extract_palette_from_image(bgr, max_colors=max_colors, merge_dist=40.0)

    k = min(max_colors, n_merged)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1e-5)
    _, _, centers = cv2.kmeans(
        merged_mean_lab.astype(np.float32),
        k,
        None,
        criteria,
        3,
        cv2.KMEANS_PP_CENTERS,
    )
    centers = centers.reshape(-1, 3).astype(np.float32)
    # Присвоение по пикселю к ближайшему цвету палитры (как в эталоне — максимально к исходнику)
    lab_flat = lab.reshape(-1, 3).astype(np.float32)
    d = np.sum((lab_flat[:, np.newaxis, :] - centers[np.newaxis, :, :]) ** 2, axis=2)
    color_index = np.argmin(d, axis=1).reshape(h, w).astype(np.uint8)
    palette_bgr = cv2.cvtColor(centers.reshape(1, -1, 3).astype(np.uint8), cv2.COLOR_LAB2BGR)
    palette_bgr = palette_bgr.reshape(-1, 3)
    return palette_bgr, color_index


def _extract_palette_from_image(bgr: np.ndarray, max_colors: int = 24, merge_dist: float = 36.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Шаг 1 — Квантование: палитра по изображению с сохранением детализации.
    merge_dist умеренный (36), чтобы было 10–20 цветов и картинка оставалась узнаваемой.
    """
    h, w = bgr.shape[:2]
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    pixels = lab.reshape(-1, 3).astype(np.float32)
    n_sample = min(35000, pixels.shape[0])
    rng = np.random.default_rng(42)
    idx = rng.choice(pixels.shape[0], n_sample, replace=False)
    sample = pixels[idx]

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 1e-5)
    _, _, centers_lab = cv2.kmeans(
        sample, max_colors, None, criteria, 3, cv2.KMEANS_PP_CENTERS
    )
    centers_lab = centers_lab.astype(np.float64)
    merge_dist_sq = merge_dist * merge_dist
    while True:
        n = len(centers_lab)
        merged = False
        for i in range(n):
            for j in range(i + 1, n):
                d_sq = np.sum((centers_lab[i] - centers_lab[j]) ** 2)
                if d_sq < merge_dist_sq:
                    centers_lab[i] = (centers_lab[i] + centers_lab[j]) / 2
                    centers_lab = np.delete(centers_lab, j, axis=0)
                    merged = True
                    break
            if merged:
                break
        if not merged:
            break
    centers_lab = np.clip(centers_lab.round(), 0, 255).astype(np.uint8)
    if len(centers_lab) < 2:
        centers_lab = np.array([[0, 128, 128], [255, 128, 128]], dtype=np.uint8)
    # палитра в BGR для вывода
    palette_bgr = cv2.cvtColor(centers_lab.reshape(1, -1, 3), cv2.COLOR_LAB2BGR)
    palette_bgr = palette_bgr.reshape(-1, 3)
    color_index = np.zeros((h, w), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            p = lab[y, x].astype(np.float64)
            d = np.sum((centers_lab.astype(np.float64) - p) ** 2, axis=1)
            color_index[y, x] = np.argmin(d)
    return palette_bgr, color_index


# --- Этап 2: Очистка карты зон (без «съедания» деталей) ---


def _build_edge_mask(bgr: np.ndarray, percentile: float = 72.0) -> np.ndarray:
    """
    Маска «граничных» пикселей исходного изображения.
    True = сильный градиент, не трогать. False = плоская область.
    percentile выше → больше пикселей считаются границей → меньше сглаживаем.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    thresh = np.percentile(grad, percentile)
    return grad >= thresh


def _edge_preserving_label_smooth(
    color_index: np.ndarray,
    bgr: np.ndarray,
    grad_percentile: float = 72.0,
) -> np.ndarray:
    """
    Сглаживание карты меток только в плоских областях. На границах исходника не трогаем.
    grad_percentile выше (72) — строже сохраняем границы, меньше сглаживаем.
    """
    edge_mask = _build_edge_mask(bgr, grad_percentile)
    flat = ~edge_mask
    smoothed = cv2.medianBlur(color_index, 3)
    out = np.where(flat, smoothed, color_index)
    return out.astype(np.uint8)


def _remove_isolated_pixels_only(color_index: np.ndarray) -> np.ndarray:
    """
    Удаляет только изолированные пиксели (нет соседа того же цвета в 8-связности).
    Не использует OPEN/erosion — не «съедает» тонкие линии и мелкие детали.
    """
    h, w = color_index.shape
    ci = color_index
    out = ci.copy().astype(np.uint8)
    d8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

    for y in range(1, h - 1):
        for x in range(1, w - 1):
            c = ci[y, x]
            same_count = 0
            neighbor_colors = []
            for dy, dx in d8:
                nc = ci[y + dy, x + dx]
                if nc == c:
                    same_count += 1
                else:
                    neighbor_colors.append(nc)
            if same_count == 0 and neighbor_colors:
                out[y, x] = Counter(neighbor_colors).most_common(1)[0][0]
    return out


def _cleanup_speckles_soft(color_index: np.ndarray, max_speckle_size: int = 2) -> np.ndarray:
    """
    Мягкое удаление «соринок»: объединяем только связные компоненты размера 1–2 пикселя
    одного цвета, у которых все соседи — другой цвет. Тонкие линии не трогаем.
    """
    h, w = color_index.shape
    out = color_index.copy()
    for cid in np.unique(color_index):
        mask = (out == cid).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area > max_speckle_size:
                continue
            comp_mask = (labels == i).astype(np.uint8)
            kernel = np.ones((3, 3), np.uint8)
            dilated = cv2.dilate(comp_mask, kernel)
            border = dilated - cv2.erode(comp_mask, kernel)
            by, bx = np.where(border > 0)
            neighbors = out[by, bx]
            neighbors = neighbors[neighbors != cid]
            if len(neighbors) == 0:
                continue
            new_c = Counter(neighbors.tolist()).most_common(1)[0][0]
            out[comp_mask.astype(bool)] = new_c
    return out


def _get_contours_from_source_image(
    img: np.ndarray,
    content_w: int,
    content_h: int,
    min_contour_area: int = 12,
    full_detail: bool = True,
) -> List[np.ndarray]:
    """
    Этап 1: полная векторная копия исходника. Контуры = границы светлых областей.
    full_detail=True: сохраняем мелкие детали (зубы, блики, когти), минимальное упрощение.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, light = cv2.threshold(gray, 140, 255, cv2.THRESH_BINARY)
    kernel = np.ones((2, 2), np.uint8)
    light = cv2.morphologyEx(light, cv2.MORPH_CLOSE, kernel)
    light = cv2.morphologyEx(light, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(light, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    result: List[np.ndarray] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_contour_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw >= 0.92 * content_w and bh >= 0.92 * content_h:
            continue
        pts = cnt.squeeze()
        if pts.ndim == 1:
            pts = pts.reshape(-1, 2)
        if len(pts) < 3:
            continue
        perim = cv2.arcLength(pts.astype(np.float32), True)
        if full_detail:
            eps = max(0.4, perim * 0.0005)
            n_pts = max(60, min(500, int(perim / 1.6)))
            smooth_val = 2.2
        else:
            eps = max(0.8, perim * 0.002)
            n_pts = max(120, min(400, int(perim / 2)))
            smooth_val = 2.5
        approx = cv2.approxPolyDP(pts.astype(np.float32), eps, True)
        pts = approx.squeeze()
        if pts.ndim == 1:
            pts = pts.reshape(-1, 2)
        if len(pts) < 3:
            continue
        smooth_pts = _smooth_contour(pts, num_points=n_pts, smooth=smooth_val)
        if smooth_pts is not None and len(smooth_pts) >= 2:
            result.append(smooth_pts)
    return result


def _merge_small_regions(
    color_index: np.ndarray,
    min_area: int,
    bgr: Optional[np.ndarray] = None,
    *,
    max_iterations: int = 3,
    preserve_on_strong_edge: bool = True,
) -> np.ndarray:
    """
    Объединяем малые связные области. НЕ объединяем области, лежащие на сильной
    границе исходника (блики, мелкие детали). Меньше итераций — меньше «съедание».
    """
    out = color_index.copy()
    edge_mask = _build_edge_mask(bgr, 62.0) if (bgr is not None and preserve_on_strong_edge) else None
    max_id = int(color_index.max())

    for _ in range(max_iterations):
        changed = False
        for color_id in range(max_id + 1):
            mask = (out == color_id).astype(np.uint8)
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            if num_labels <= 1:
                continue
            for comp_id in range(1, num_labels):
                area = stats[comp_id, cv2.CC_STAT_AREA]
                if area >= min_area:
                    continue
                comp_mask = labels == comp_id
                if edge_mask is not None and np.any(edge_mask & comp_mask):
                    continue
                kernel = np.ones((3, 3), np.uint8)
                dilated = cv2.dilate(comp_mask.astype(np.uint8), kernel)
                border = dilated - cv2.erode(comp_mask.astype(np.uint8), kernel)
                border_y, border_x = np.where(border > 0)
                neighbors = out[border_y, border_x]
                neighbors = neighbors[neighbors != color_id]
                if len(neighbors) == 0:
                    continue
                cnt = Counter(neighbors.tolist())
                new_color = cnt.most_common(1)[0][0]
                out[comp_mask] = new_color
                changed = True
        if not changed:
            break
    return out


def _merge_adjacent_similar_colors(
    color_index: np.ndarray,
    palette: np.ndarray,
    dist_threshold: float = 14.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Объединяем только почти одинаковые соседние цвета (малый порог),
    чтобы не терять детализацию — только убрать дубликаты оттенков.
    """
    h, w = color_index.shape
    pal_f = palette.astype(np.float64)
    n = len(palette)
    # площадь по цветам
    area = np.bincount(color_index.ravel(), minlength=n)
    # пары цветов, которые соседствуют в изображении
    neighbors = set()
    for y in range(h - 1):
        for x in range(w - 1):
            c = int(color_index[y, x])
            for dy, dx in [(0, 1), (1, 0)]:
                ny, nx = y + dy, x + dx
                d = int(color_index[ny, nx])
                if c != d:
                    neighbors.add((min(c, d), max(c, d)))
    # объединяем пары с близким цветом: меньший по площади вливаем в больший
    out_index = color_index.copy()
    out_palette = palette.copy()
    merged_into = {}  # old_id -> new_id
    for (i, j) in sorted(neighbors, key=lambda p: -(area[p[0]] + area[p[1]])):
        ii, jj = i, j
        while ii in merged_into:
            ii = merged_into[ii]
        while jj in merged_into:
            jj = merged_into[jj]
        if ii == jj:
            continue
        d_sq = np.sum((pal_f[ii] - pal_f[jj]) ** 2)
        if d_sq >= dist_threshold * dist_threshold:
            continue
        small, large = (ii, jj) if area[ii] < area[jj] else (jj, ii)
        merged_into[small] = large
        out_index[out_index == small] = large
    # переиндексация: оставшиеся цвета 0,1,2,...
    used = np.unique(out_index)
    old_to_new = {int(u): i for i, u in enumerate(used)}
    new_index = np.zeros_like(out_index)
    new_palette = []
    for old_id in sorted(old_to_new.keys()):
        new_id = old_to_new[old_id]
        new_index[out_index == old_id] = new_id
        new_palette.append(out_palette[old_id])
    return new_index, np.array(new_palette, dtype=np.uint8)


def _smooth_contour(
    pts: np.ndarray,
    num_points: int = 80,
    smooth: float = 0.0,
    closed: bool = True,
) -> Optional[np.ndarray]:
    """Сглаживание контура: передискретизация + усреднение по соседям. closed=False для открытых путей."""
    if pts is None or len(pts) < 2:
        return pts
    pts = np.asarray(pts, dtype=np.float64)
    if pts.ndim == 3:
        pts = pts.squeeze(1)
    if pts.ndim == 1:
        pts = pts.reshape(-1, 2)
    n = len(pts)
    if closed and n >= 2 and np.any(pts[0] != pts[-1]):
        pts = np.vstack([pts, pts[0:1]])
        n = len(pts)
    # длина по рёбрам
    segs = np.diff(pts, axis=0)
    lengths = np.sqrt(np.sum(segs ** 2, axis=1))
    cum = np.concatenate([[0], np.cumsum(lengths)])
    total = cum[-1]
    if total <= 0:
        return pts[:-1].astype(np.float32) if closed else pts.astype(np.float32)
    t = np.linspace(0, total, num_points, endpoint=not closed)
    out = np.zeros((num_points, 2), dtype=np.float64)
    for i in range(num_points):
        s = t[i]
        idx = np.searchsorted(cum, s, side="right") - 1
        idx = min(idx, n - 2)
        frac = (s - cum[idx]) / (lengths[idx] + 1e-9)
        out[i] = (1 - frac) * pts[idx] + frac * pts[idx + 1]
    passes = max(1, int(smooth) + 2) if smooth else 2
    for _ in range(passes):
        out_new = out.copy()
        for i in range(num_points):
            prev_i = (i - 1) % num_points if closed else max(0, i - 1)
            next_i = (i + 1) % num_points if closed else min(num_points - 1, i + 1)
            if prev_i == i or next_i == i:
                continue
            out_new[i] = 0.25 * out[prev_i] + 0.5 * out[i] + 0.25 * out[next_i]
        out = out_new
    return out.astype(np.float32)


def _get_region_contours(label_map: np.ndarray, label_value: int) -> List[np.ndarray]:
    """Контуры одной области (все связные компоненты). CHAIN_APPROX_NONE — без потери точек границы."""
    mask = (label_map == label_value).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return contours


# --- Этап 4: Векторизация границ (edge-centric, без дублирования) ---

def _build_boundary_mask(color_index: np.ndarray) -> np.ndarray:
    """Строит бинарную маску границ: 1 там, где пиксель граничит с пикселем другого цвета."""
    h, w = color_index.shape
    ci = color_index
    mask = np.zeros((h, w), dtype=np.uint8)
    if w > 1:
        diff = ci[:, :-1] != ci[:, 1:]
        mask[:, :-1] = np.maximum(mask[:, :-1], diff.astype(np.uint8))
        mask[:, 1:] = np.maximum(mask[:, 1:], diff.astype(np.uint8))
    if h > 1:
        diff = ci[:-1, :] != ci[1:, :]
        mask[:-1, :] = np.maximum(mask[:-1, :], diff.astype(np.uint8))
        mask[1:, :] = np.maximum(mask[1:, :], diff.astype(np.uint8))
    return mask


def _skeletonize_boundary(mask: np.ndarray) -> np.ndarray:
    """Истончает границу до 1 пикселя (медианная линия)."""
    if _skel_skeletonize is not None:
        skel = _skel_skeletonize(mask.astype(bool))
        return (skel > 0).astype(np.uint8)
    return mask


def _trace_skeleton_chains(skeleton: np.ndarray) -> List[Tuple[List[Tuple[int, int]], bool]]:
    """
    Трассирует скелет в цепочки пикселей. Каждое ребро графа посещается ровно один раз.
    Возвращает список (chain, is_closed), где chain — список (y, x).
    """
    h, w = skeleton.shape
    skel = skeleton.astype(bool)
    d8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

    def neighbors(y: int, x: int) -> List[Tuple[int, int]]:
        return [(y + dy, x + dx) for dy, dx in d8
                if 0 <= y + dy < h and 0 <= x + dx < w and skel[y + dy, x + dx]]

    used_edges: set = set()
    chains: List[Tuple[List[Tuple[int, int]], bool]] = []

    for py in range(h):
        for px in range(w):
            if not skel[py, px]:
                continue
            for ny, nx in neighbors(py, px):
                edge = frozenset([(py, px), (ny, nx)])
                if edge in used_edges:
                    continue
                path = [(py, px), (ny, nx)]
                used_edges.add(edge)
                prev, cur = (py, px), (ny, nx)
                while True:
                    neigs = [n for n in neighbors(cur[0], cur[1]) if n != prev]
                    if not neigs:
                        break
                    if len(neigs) > 1:
                        break
                    nxt = neigs[0]
                    edge = frozenset([cur, nxt])
                    if edge in used_edges:
                        break
                    used_edges.add(edge)
                    path.append(nxt)
                    prev, cur = cur, nxt
                is_closed = len(path) >= 3 and path[0] == path[-1]
                if is_closed:
                    path = path[:-1]
                if len(path) >= 2:
                    chains.append((path, is_closed))
    return chains


def _douglas_peucker(points: np.ndarray, epsilon: float) -> np.ndarray:
    """Упрощение полилинии алгоритмом Рамера — Дугласа — Пекера."""
    n = len(points)
    if n <= 2:
        return points
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(-1, 2)
    d_max = 0
    idx = 0
    end = pts[-1]
    start = pts[0]
    for i in range(1, n - 1):
        v = end - start
        norm = np.sqrt(np.sum(v * v)) + 1e-12
        d = np.abs(np.cross(pts[i] - start, v) / norm)
        if d > d_max:
            d_max = d
            idx = i
    if d_max <= epsilon:
        return np.array([start, end], dtype=np.float64)
    left = _douglas_peucker(pts[: idx + 1], epsilon)
    right = _douglas_peucker(pts[idx:], epsilon)
    return np.vstack([left[:-1], right])


def _smooth_boundary_path(
    chain: List[Tuple[int, int]],
    is_closed: bool,
    num_points: int = 120,
    smooth: float = 2.0,
) -> Optional[np.ndarray]:
    """Сглаживание цепочки границы: передискретизация + усреднение."""
    pts = np.array(chain, dtype=np.float64)
    if len(pts) < 2:
        return None
    if is_closed and len(pts) >= 2 and np.any(pts[0] != pts[-1]):
        pts = np.vstack([pts, pts[0:1]])
    return _smooth_contour(pts, num_points=num_points, smooth=smooth, closed=is_closed)


def _vectorize_boundaries_edge_centric(
    color_index: np.ndarray,
    content_w: int,
    content_h: int,
    *,
    douglas_peucker_eps: float = 0.5,
    smooth_points: int = 120,
    smooth_s: float = 2.0,
    min_path_len: int = 4,
) -> List[Tuple[np.ndarray, bool]]:
    """
    Новая векторизация границ: edge-centric подход.
    Каждая граница между двумя зонами рисуется ровно один раз, без дублирования и наложений.
    Возвращает список (path, is_closed), path — массив точек Nx2 в координатах (x, y).
    """
    if _skel_skeletonize is None:
        return _vectorize_boundaries_fallback(color_index, content_w, content_h)

    boundary_mask = _build_boundary_mask(color_index)
    if boundary_mask.sum() < 4:
        return []
    skeleton = _skeletonize_boundary(boundary_mask)
    raw_chains = _trace_skeleton_chains(skeleton)

    result: List[Tuple[np.ndarray, bool]] = []
    for chain, is_closed in raw_chains:
        if len(chain) < min_path_len:
            continue
        pts = np.array(chain, dtype=np.float64)
        pts_xy = np.column_stack([pts[:, 1], pts[:, 0]])
        simplified = _douglas_peucker(pts_xy, douglas_peucker_eps)
        if len(simplified) < 2:
            continue
        smoothed = _smooth_boundary_path(
            [(p[1], p[0]) for p in simplified],
            is_closed,
            num_points=max(smooth_points, len(simplified) * 2),
            smooth=smooth_s,
        )
        if smoothed is None or len(smoothed) < 2:
            continue
        out_xy = np.column_stack([smoothed[:, 1], smoothed[:, 0]])
        min_x, max_x = float(out_xy[:, 0].min()), float(out_xy[:, 0].max())
        min_y, max_y = float(out_xy[:, 1].min()), float(out_xy[:, 1].max())
        if (max_x - min_x) >= 0.9 * content_w and (max_y - min_y) >= 0.9 * content_h:
            continue
        result.append((out_xy.astype(np.float64), is_closed))
    return result


def _vectorize_boundaries_fallback(
    color_index: np.ndarray,
    content_w: int,
    content_h: int,
) -> List[Tuple[np.ndarray, bool]]:
    """Fallback: старая логика, если skimage недоступен."""
    smoothed = _get_smoothed_contours(color_index, smooth_points=120, smooth_s=2.0)
    paths = _get_unique_boundary_paths(smoothed, content_w, content_h)
    return [(p.astype(np.float64), True) for p in paths]


def _get_unique_boundary_paths(
    smoothed_contours: List[np.ndarray],
    content_w: int,
    content_h: int,
) -> List[np.ndarray]:
    """
    Из контуров зон собирает уникальные рёбра (каждая граница между двумя зонами рисуется один раз).
    Возвращает список путей (каждый путь — массив точек Nx2), без внешней рамки.
    Если не удаётся собрать уникальные пути — возвращает исходные контуры (без дублирования логики).
    """
    def round_pt(p: np.ndarray) -> Tuple[float, float]:
        return (round(float(p[0]), 3), round(float(p[1]), 3))

    edges_seen: set = set()
    edge_data: List[Tuple[Tuple, Tuple, np.ndarray, np.ndarray]] = []
    for pts in smoothed_contours:
        if len(pts) < 2:
            continue
        pts_f = np.asarray(pts, dtype=np.float64)
        min_x, max_x = float(pts_f[:, 0].min()), float(pts_f[:, 0].max())
        min_y, max_y = float(pts_f[:, 1].min()), float(pts_f[:, 1].max())
        if (max_x - min_x) >= 0.9 * content_w and (max_y - min_y) >= 0.9 * content_h:
            continue
        n = len(pts)
        for i in range(n):
            p1 = pts_f[i].copy()
            p2 = pts_f[(i + 1) % n].copy()
            r1, r2 = round_pt(p1), round_pt(p2)
            key = (min(r1, r2), max(r1, r2))
            if key in edges_seen:
                continue
            edges_seen.add(key)
            edge_data.append((r1, r2, p1, p2))

    adj: dict = defaultdict(list)
    for r1, r2, p1, p2 in edge_data:
        adj[r1].append((r2, p1, p2))
        adj[r2].append((r1, p2, p1))

    paths = []
    while adj:
        start = next(iter(adj.keys()))
        path = []
        cur = start
        while True:
            if cur not in adj or not adj[cur]:
                break
            next_r, pt_cur, pt_next = adj[cur].pop()
            if not adj[cur]:
                del adj[cur]
            if not path:
                path.append(pt_cur)
            path.append(pt_next)
            if next_r == start and len(path) > 2:
                break
            for i, (nr, _, _) in enumerate(adj.get(next_r, [])):
                if nr == cur:
                    adj[next_r].pop(i)
                    if not adj[next_r]:
                        del adj[next_r]
                    break
            cur = next_r
        if len(path) >= 2:
            paths.append(np.array(path, dtype=np.float64))
    if not paths:
        return [c for c in smoothed_contours if len(c) >= 2]
    return paths


def _get_smoothed_contours(
    color_index: np.ndarray,
    smooth_points: int = 180,
    smooth_s: float = 0.0,
) -> List[np.ndarray]:
    """
    Отслеживание границ по карте зон (результат этапа «Упрощение границ»).
    Контуры извлекаются из color_index, аппроксимируются и сглаживаются для ровных линий.
    """
    h, w = color_index.shape
    drawn = set()
    result: List[np.ndarray] = []
    for color_id in np.unique(color_index):
        if color_id == 255:
            continue
        contours = _get_region_contours(color_index, int(color_id))
        for cnt in contours:
            if cv2.contourArea(cnt) < 4:
                continue
            pts = cnt.squeeze()
            if pts.ndim == 1:
                pts = pts.reshape(-1, 2)
            key = (color_id, tuple(pts[0].tolist()))
            if key in drawn:
                continue
            drawn.add(key)
            perim = cv2.arcLength(pts.astype(np.float32), True)
            eps = max(0.6, perim * 0.0006)
            approx = cv2.approxPolyDP(pts.astype(np.float32), eps, True)
            pts = approx.squeeze()
            if pts.ndim == 1:
                pts = pts.reshape(-1, 2)
            if len(pts) < 3:
                continue
            n_pts = max(smooth_points, min(500, max(120, int(perim / 1.5))))
            smooth_pts = _smooth_contour(pts, num_points=n_pts, smooth=max(1.5, smooth_s))
            if smooth_pts is None or len(smooth_pts) < 2:
                continue
            result.append(smooth_pts)
    return result


def _draw_smooth_outlines(
    canvas: np.ndarray,
    color_index: np.ndarray,
    line_color: Tuple[int, int, int] = (40, 40, 40),
    line_width: int = 1,
    smooth_points: int = 100,
    smooth_s: float = 0.0,
) -> None:
    """Рисуем сглаженные контуры на растр (для превью)."""
    contours = _get_smoothed_contours(color_index, smooth_points, smooth_s)
    for smooth_pts in contours:
        pts_int = np.array(smooth_pts, dtype=np.int32)
        cv2.polylines(canvas, [pts_int], isClosed=True, color=line_color, thickness=line_width, lineType=cv2.LINE_AA)


def _build_svg(
    content_w: int,
    content_h: int,
    smoothed_contours: List[np.ndarray],
    centroids: List[dict],
    palette: np.ndarray,
    min_area_label: int,
) -> str:
    """
    Строит векторное изображение схемы (SVG) в формате A4.
    Исходные координаты (0..content_w, 0..content_h) отображаются в A4 (210×297 мм)
    с сохранением пропорций, схема центрируется.
    """
    scale = min(210.0 / content_w, 297.0 / content_h)
    draw_w = content_w * scale
    draw_h = content_h * scale
    offset_x = (210.0 - draw_w) / 2.0
    offset_y = (297.0 - draw_h) / 2.0

    def tx(x: float, y: float) -> Tuple[float, float]:
        return (x * scale + offset_x, y * scale + offset_y)

    # outline_paths: List[Tuple[np.ndarray, bool]] — (path Nx2 в (x,y), is_closed)
    path_parts = []
    for item in smoothed_contours:
        pts = item[0] if isinstance(item, tuple) else item
        is_closed = item[1] if isinstance(item, tuple) else True
        if len(pts) < 2:
            continue
        pts_f = np.asarray(pts, dtype=np.float64)
        min_x, max_x = float(pts_f[:, 0].min()), float(pts_f[:, 0].max())
        min_y, max_y = float(pts_f[:, 1].min()), float(pts_f[:, 1].max())
        bw = max_x - min_x
        bh = max_y - min_y
        if bw >= 0.9 * content_w and bh >= 0.9 * content_h:
            continue
        x0, y0 = tx(float(pts_f[0, 0]), float(pts_f[0, 1]))
        parts = [f"M {x0:.2f} {y0:.2f}"]
        for i in range(1, len(pts_f)):
            x, y = tx(float(pts_f[i, 0]), float(pts_f[i, 1]))
            parts.append(f"L {x:.2f} {y:.2f}")
        if is_closed:
            parts.append("Z")
        path_parts.append(" ".join(parts))

    candidates = [c for c in centroids if c["area"] >= min_area_label]
    areas = [c["area"] for c in candidates]
    ref_area = float(np.median(areas)) if areas else 1000.0
    px_to_mm = scale
    margin_mm = 0.15  # зазор между метками
    placed: List[Tuple[float, float, float, float]] = []
    text_parts = []
    for c in sorted(candidates, key=lambda x: (-x["area"], -x.get("dist_to_boundary", 0))):
        label = LABELS[c["color_index"]]
        cx_mm, cy_mm = tx(float(c["x"]), float(c["y"]))
        area = max(1, c["area"])
        font_size = 1.0 + 1.2 * (np.sqrt(area) / (np.sqrt(ref_area) + 1e-6))
        font_size = max(0.85, min(3.2, font_size))
        dist_px = c.get("dist_to_boundary", 10.0)
        dist_mm = dist_px * px_to_mm
        font_size = min(font_size, max(0.55, dist_mm * 0.72))
        compactness = c.get("compactness", 0.5)
        if compactness < 0.15:
            font_size *= 0.65
        elif compactness < 0.25:
            font_size *= 0.82
        n_chars = max(1, len(label))
        w_mm = font_size * n_chars * 0.6
        h_mm = font_size * 1.2
        max_shrink = 12
        while font_size >= 0.5 and max_shrink > 0:
            left = cx_mm - w_mm / 2 - margin_mm
            right = cx_mm + w_mm / 2 + margin_mm
            top = cy_mm - h_mm / 2 - margin_mm
            bottom = cy_mm + h_mm / 2 + margin_mm
            overlap = any(
                not (right < pl[0] or left > pl[1] or bottom < pl[2] or top > pl[3])
                for pl in placed
            )
            if not overlap:
                break
            font_size *= 0.82
            w_mm = font_size * n_chars * 0.6
            h_mm = font_size * 1.2
            max_shrink -= 1
        placed.append((left, right, top, bottom))
        text_parts.append(
            f'<text x="{cx_mm:.2f}" y="{cy_mm:.2f}" text-anchor="middle" '
            f'dominant-baseline="central" font-family="sans-serif" '
            f'font-size="{font_size:.2f}mm" fill="black">{label}</text>'
        )

    paths_svg = "\n  ".join(f'<path d="{d}" fill="none" stroke="black" stroke-width="0.15"/>' for d in path_parts)
    texts_svg = "\n  ".join(text_parts)

    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="210mm" height="297mm" viewBox="0 0 210 297">\n'
        f'  <rect width="210" height="297" fill="white"/>\n'
        f'  <g id="outlines">\n  {paths_svg}\n  </g>\n'
        f'  <g id="labels">\n  {texts_svg}\n  </g>\n'
        "</svg>"
    )


def _preview_quantized(color_index: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """Превью: раскрашенная карта зон (квантование / упрощение)."""
    h, w = color_index.shape
    out = palette[color_index.ravel()].reshape(h, w, 3).astype(np.uint8)
    return out


def _preview_contours(
    content_w: int,
    content_h: int,
    outline_paths: List[Tuple[np.ndarray, bool]],
) -> np.ndarray:
    """Превью: белый холст с чёрными контурами. outline_paths: List[(path, is_closed)]."""
    canvas = np.ones((content_h, content_w, 3), dtype=np.uint8) * 255
    for item in outline_paths:
        pts = item[0] if isinstance(item, tuple) else item
        is_closed = item[1] if isinstance(item, tuple) else True
        if len(pts) < 2:
            continue
        pts_i = np.array(pts, dtype=np.int32)
        cv2.polylines(canvas, [pts_i], isClosed=is_closed, color=(0, 0, 0), thickness=1, lineType=cv2.LINE_AA)
    return canvas


def _preview_segmentation(
    content_w: int,
    content_h: int,
    outline_paths: List[np.ndarray],
    segments: List[dict],
) -> np.ndarray:
    """Превью этапа сегментации границ: контуры + центры сегментов (без подписей)."""
    canvas = _preview_contours(content_w, content_h, outline_paths)
    for s in segments:
        cx, cy = int(s["x"]), int(s["y"])
        cv2.circle(canvas, (cx, cy), 3, (200, 80, 80), -1)
    return canvas


def _preview_with_labels(
    content_w: int,
    content_h: int,
    outline_paths: List[np.ndarray],
    centroids: List[dict],
    palette: np.ndarray,
    min_area_label: int,
) -> np.ndarray:
    """Превью этапа расстановки меток: контуры + номера цветов."""
    canvas = _preview_contours(content_w, content_h, outline_paths)
    areas = [c["area"] for c in centroids if c["area"] >= min_area_label]
    ref_area = float(np.median(areas)) if areas else 1000.0
    font = cv2.FONT_HERSHEY_SIMPLEX
    for c in centroids:
        if c["area"] < min_area_label:
            continue
        label = LABELS[c["color_index"]]
        cx, cy = int(c["x"]), int(c["y"])
        area = max(1, c["area"])
        scale = 0.4 + 0.5 * (np.sqrt(area) / (np.sqrt(ref_area) + 1e-6))
        scale = max(0.3, min(1.2, scale))
        (tw, th), _ = cv2.getTextSize(label, font, scale, 1)
        cx, cy = cx - tw // 2, cy + th // 2
        cv2.putText(canvas, label, (cx, cy), font, scale, (0, 0, 0), 1, cv2.LINE_AA)
    return canvas


def _compute_pole_of_inaccessibility(comp_mask: np.ndarray) -> Tuple[float, float, float]:
    """
    Точка максимальной доступности (полюс недоступности) — центр наибольшей вписанной окружности.
    Идеальна для размещения метки: максимально удалена от границ сегмента.
    Возвращает (x, y, dist_to_boundary).
    """
    comp_uint8 = (comp_mask > 0).astype(np.uint8)
    dist_img = cv2.distanceTransform(comp_uint8, cv2.DIST_L2, 5)
    dist_masked = np.where(comp_uint8, dist_img, 0)
    idx = np.argmax(dist_masked)
    iy, ix = np.unravel_index(idx, comp_mask.shape)
    return float(ix), float(iy), float(dist_masked[iy, ix])


def _segment_boundary_regions(
    color_index: np.ndarray,
    min_area: int = 0,
    *,
    min_compactness: float = 0.04,
    use_visual_center: bool = True,
) -> List[dict]:
    """
    Сегментация: связные компоненты по цвету. Фильтрация артефактов по компактности.
    Позиция метки — полюс недоступности (визуальный центр), а не центроид.
    """
    h, w = color_index.shape
    result = []
    for color_id in np.unique(color_index):
        if color_id == 255:
            continue
        mask = (color_index == color_id).astype(np.uint8)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < min_area:
                continue
            comp_mask = (labels == i).astype(np.uint8)
            contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not contours:
                continue
            perim = cv2.arcLength(contours[0], True)
            compactness = 4 * np.pi * area / (perim * perim + 1e-9)
            if compactness < min_compactness:
                continue
            if use_visual_center:
                vx, vy, dist_to_boundary = _compute_pole_of_inaccessibility(comp_mask)
                cx, cy = vx, vy
            else:
                cx, cy = centroids[i]
                dist_img = cv2.distanceTransform(comp_mask.astype(np.uint8), cv2.DIST_L2, 5)
                ix, iy = int(np.clip(cx, 0, w - 1)), int(np.clip(cy, 0, h - 1))
                dist_to_boundary = float(dist_img[iy, ix]) if comp_mask[iy, ix] else 0.5
            result.append({
                "x": float(cx), "y": float(cy), "color_index": int(color_id), "area": int(area),
                "dist_to_boundary": max(0.5, dist_to_boundary),
                "compactness": float(compactness),
            })
    return result


def _region_centroids(color_index: np.ndarray) -> List[dict]:
    """Центроиды связных областей (обёртка над _segment_boundary_regions без фильтра по площади)."""
    return _segment_boundary_regions(color_index, min_area=0)


def run(
    image: np.ndarray,
    min_region_area: Optional[int] = None,
    max_side: int = MAX_SIZE,
    line_width: int = 1,
    smooth_contour_points: int = 120,
    smooth_s: Optional[float] = None,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    preview_callback: Optional[Callable[[int, str, np.ndarray], None]] = None,
) -> Tuple[str, List[Tuple[str, Tuple[int, int, int]]]]:
    """
    Пайплайн: подготовка изображения → квантование → упрощение границ → отслеживание границ → сегментация границ → расстановка меток.
    preview_callback(step, name, bgr_image) вызывается после каждого шага для превью по этапам.
    """
    def report(step: int, name: str) -> None:
        if progress_callback:
            progress_callback(step, name)

    # ——— 0) Подготовка изображения (анализ качества, ресайз, шумоподавление, резкость) ———
    report(0, PIPELINE_STEPS[0])
    img, _quality = _prepare_image(image, max_side=max_side)
    h, w = img.shape[:2]
    if preview_callback:
        preview_callback(0, PIPELINE_STEPS[0], img.copy())

    # ——— 1) Квантование изображения ———
    report(1, PIPELINE_STEPS[1])
    if _HAS_SKIMAGE:
        n_seg = max(600, min(2000, (h * w) // 1200))
        palette, color_index = _segment_slic_and_palette(
            img,
            n_segments=n_seg,
            compactness=16.0,
            merge_thresh=24.0,
            max_colors=28,
        )
    else:
        palette, color_index = _extract_palette_from_image(img, max_colors=28, merge_dist=30.0)
    if preview_callback:
        preview_callback(1, PIPELINE_STEPS[1], _preview_quantized(color_index, palette))

    # ——— 2) Очистка карты зон: без «съедания» деталей ———
    report(2, PIPELINE_STEPS[2])
    color_index = _edge_preserving_label_smooth(color_index, img, grad_percentile=72.0)
    color_index = _remove_isolated_pixels_only(color_index)
    color_index = _cleanup_speckles_soft(color_index, max_speckle_size=2)
    min_area = min_region_area if min_region_area is not None else max(40, (h * w) // 12000)
    color_index = _merge_small_regions(color_index, min_area=min_area, bgr=img, max_iterations=3)
    color_index, palette = _merge_adjacent_similar_colors(color_index, palette, dist_threshold=20.0)
    if preview_callback:
        preview_callback(2, PIPELINE_STEPS[2], _preview_quantized(color_index, palette))

    # ——— 3) Векторизация границ: edge-centric, каждая граница один раз, без наложений ———
    report(3, PIPELINE_STEPS[3])
    s_val = smooth_s if smooth_s is not None else max(0.8, (h * w) / 1e6)
    outline_paths = _vectorize_boundaries_edge_centric(
        color_index,
        w,
        h,
        douglas_peucker_eps=0.5,
        smooth_points=max(180, smooth_contour_points),
        smooth_s=max(1.5, s_val),
        min_path_len=4,
    )
    if preview_callback:
        preview_callback(3, PIPELINE_STEPS[3], _preview_contours(w, h, outline_paths))

    # ——— 4) Сегментация границ: связные компоненты по карте зон ———
    report(4, PIPELINE_STEPS[4])
    min_area_segment = max(20, (h * w) // 15000)
    segments = _segment_boundary_regions(color_index, min_area=min_area_segment)
    if preview_callback:
        preview_callback(4, PIPELINE_STEPS[4], _preview_segmentation(w, h, outline_paths, segments))

    # ——— 5) Расстановка меток: фильтр по площади, размер от области и расстояния до границы ———
    report(5, PIPELINE_STEPS[5])
    min_area_label = max(60, (h * w) // 8000)
    if preview_callback:
        preview_callback(5, PIPELINE_STEPS[5], _preview_with_labels(w, h, outline_paths, segments, palette, min_area_label))

    svg_str = _build_svg(w, h, outline_paths, segments, palette, min_area_label)

    legend = []
    for i in range(len(palette)):
        if i >= len(LABELS):
            break
        b, g, r = palette[i].tolist()
        legend.append((LABELS[i], (r, g, b)))
    return svg_str, legend


def run_with_validation(
    image: np.ndarray,
    *,
    max_side: int = MAX_SIZE,
    min_region_area: Optional[int] = None,
    max_retries: int = 2,
    validation_callback: Optional[Callable[[int, str, dict], None]] = None,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    preview_callback: Optional[Callable[[int, str, np.ndarray], None]] = None,
) -> Tuple[str, List[Tuple[str, Tuple[int, int, int]]], Dict[str, Any]]:
    """
    Запуск пайплайна с валидацией и адаптацией параметров.
    При неудачной валидации этапа параметры корректируются и этап повторяется (до max_retries раз).
    Возвращает (svg, legend, validation_report).
    """
    try:
        from numpaint_validation import (
            ValidationResult,
            validate_stage_0,
            validate_stage_1,
            validate_stage_2,
            validate_stage_3,
            validate_stage_4,
            validate_stage_5,
        )
    except ImportError:
        return run(image, max_side=max_side, min_region_area=min_region_area,
                   progress_callback=progress_callback, preview_callback=preview_callback), {}

    report: Dict[str, Any] = {"stages": [], "total_retries": 0, "params_used": {}}
    params: Dict[str, Any] = {
        "merge_thresh": 24.0,
        "merge_dist": 30.0,
        "grad_percentile": 72.0,
        "min_area_factor": 1.0,
        "dist_threshold": 20.0,
        "douglas_peucker_eps": 0.5,
        "min_path_len": 4,
        "min_area_label_factor": 1.0,
    }

    def do_report(step: int, name: str) -> None:
        if progress_callback:
            progress_callback(step, name)

    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

    # ——— 0) Подготовка ———
    do_report(0, PIPELINE_STEPS[0])
    img, quality = _prepare_image(image, max_side=max_side)
    h, w = img.shape[:2]
    if preview_callback:
        preview_callback(0, PIPELINE_STEPS[0], img.copy())
    v0 = validate_stage_0(quality, img)
    report["stages"].append({"stage": 0, "validation": v0.__dict__})
    if validation_callback:
        validation_callback(0, PIPELINE_STEPS[0], {"quality": quality, "result": v0})

    # ——— 1) Квантование (с ретраями) ———
    for attempt in range(max_retries + 1):
        do_report(1, PIPELINE_STEPS[1])
        if _HAS_SKIMAGE:
            n_seg = max(600, min(2000, (h * w) // 1200))
            palette, color_index = _segment_slic_and_palette(
                img, n_segments=n_seg, compactness=16.0,
                merge_thresh=params.get("merge_thresh", 24.0),
                max_colors=28,
            )
        else:
            palette, color_index = _extract_palette_from_image(
                img, max_colors=28, merge_dist=params.get("merge_dist", 30.0)
            )
        if preview_callback:
            preview_callback(1, PIPELINE_STEPS[1], _preview_quantized(color_index, palette))
        v1 = validate_stage_1(color_index, palette, h, w)
        report["stages"].append({"stage": 1, "validation": v1.__dict__, "attempt": attempt})
        if validation_callback:
            validation_callback(1, PIPELINE_STEPS[1], {"result": v1})
        if v1.passed or attempt >= max_retries:
            break
        report["total_retries"] += 1
        params.update(v1.suggestions)

    # ——— 2) Очистка карты зон (с ретраями) ———
    for attempt in range(max_retries + 1):
        do_report(2, PIPELINE_STEPS[2])
        color_index = _edge_preserving_label_smooth(
            color_index, img, grad_percentile=params.get("grad_percentile", 72.0)
        )
        color_index = _remove_isolated_pixels_only(color_index)
        color_index = _cleanup_speckles_soft(color_index, max_speckle_size=2)
        min_area = min_region_area if min_region_area is not None else max(40, (h * w) // 12000)
        min_area = int(min_area * params.get("min_area_factor", 1.0))
        color_index = _merge_small_regions(color_index, min_area=min_area, bgr=img, max_iterations=3)
        color_index, palette = _merge_adjacent_similar_colors(
            color_index, palette, dist_threshold=params.get("dist_threshold", 20.0)
        )
        if preview_callback:
            preview_callback(2, PIPELINE_STEPS[2], _preview_quantized(color_index, palette))
        v2 = validate_stage_2(color_index, h, w)
        report["stages"].append({"stage": 2, "validation": v2.__dict__, "attempt": attempt})
        if validation_callback:
            validation_callback(2, PIPELINE_STEPS[2], {"result": v2})
        if v2.passed or attempt >= max_retries:
            break
        report["total_retries"] += 1
        if "min_area_factor" in v2.suggestions:
            params["min_area_factor"] = params.get("min_area_factor", 1.0) * v2.suggestions["min_area_factor"]

    # ——— 3) Векторизация ———
    for attempt in range(max_retries + 1):
        do_report(3, PIPELINE_STEPS[3])
        s_val = max(0.8, (h * w) / 1e6)
        outline_paths = _vectorize_boundaries_edge_centric(
            color_index, w, h,
            douglas_peucker_eps=params.get("douglas_peucker_eps", 0.5),
            smooth_points=180, smooth_s=max(1.5, s_val),
            min_path_len=params.get("min_path_len", 4),
        )
        if preview_callback:
            preview_callback(3, PIPELINE_STEPS[3], _preview_contours(w, h, outline_paths))
        v3 = validate_stage_3(outline_paths, w, h)
        report["stages"].append({"stage": 3, "validation": v3.__dict__, "attempt": attempt})
        if validation_callback:
            validation_callback(3, PIPELINE_STEPS[3], {"result": v3})
        if v3.passed or attempt >= max_retries:
            break
        report["total_retries"] += 1
        params.update(v3.suggestions)

    # ——— 4, 5) Сегментация, метки, SVG ———
    do_report(4, PIPELINE_STEPS[4])
    min_area_segment = max(20, (h * w) // 15000)
    min_area_segment = int(min_area_segment * params.get("min_area_segment_factor", 1.0))
    segments = _segment_boundary_regions(
        color_index,
        min_area=min_area_segment,
        min_compactness=params.get("min_compactness", 0.04),
    )
    min_area_label = max(60, (h * w) // 8000)
    min_area_label = int(min_area_label * params.get("min_area_label_factor", 1.0))
    if preview_callback:
        preview_callback(4, PIPELINE_STEPS[4], _preview_segmentation(w, h, outline_paths, segments))
    v4 = validate_stage_4(segments, min_area_label, h * w)
    report["stages"].append({"stage": 4, "validation": v4.__dict__})
    if validation_callback:
        validation_callback(4, PIPELINE_STEPS[4], {"result": v4})

    do_report(5, PIPELINE_STEPS[5])
    svg_str = _build_svg(w, h, outline_paths, segments, palette, min_area_label)
    if preview_callback:
        preview_callback(5, PIPELINE_STEPS[5], _preview_with_labels(w, h, outline_paths, segments, palette, min_area_label))
    legend = []
    for i in range(min(len(palette), len(LABELS))):
        b, g, r = palette[i].tolist()
        legend.append((LABELS[i], (int(r), int(g), int(b))))
    v5 = validate_stage_5(svg_str, legend)
    report["stages"].append({"stage": 5, "validation": v5.__dict__})
    report["params_used"] = params

    return svg_str, legend, report


def run_from_bytes(image_bytes: bytes, **kwargs) -> Tuple[str, List[Tuple[str, Tuple[int, int, int]]]]:
    """Загрузка из bytes (PNG/JPEG), возврат (SVG-строка, легенда)."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Не удалось прочитать изображение")
    return run(img, **kwargs)


def main():
    parser = argparse.ArgumentParser(description="NumPaint — раскраска по номерам")
    parser.add_argument("input", help="Путь к входному изображению")
    parser.add_argument("-o", "--output", default="numpaint_output.png", help="Выходной файл")
    parser.add_argument("--min-area", type=int, default=None, help="Минимальная площадь области (пиксели)")
    parser.add_argument("--max-side", type=int, default=MAX_SIZE, help="Максимальная сторона в пикселях")
    args = parser.parse_args()
    img = cv2.imread(args.input)
    if img is None:
        raise SystemExit("Не удалось загрузить изображение: " + args.input)
    svg_str, legend = run(
        img,
        min_region_area=args.min_area,
        max_side=args.max_side,
    )
    out_path = args.output
    if not out_path.lower().endswith(".svg"):
        out_path = out_path.rsplit(".", 1)[0] + ".svg" if "." in out_path else out_path + ".svg"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(svg_str)
    print("Сохранено:", out_path)
    print("Палитра:", [f"{lbl}={rgb}" for lbl, rgb in legend])


if __name__ == "__main__":
    main()
