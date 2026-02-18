"""
NumPaint — раскраска по номерам.
Пайплайн: 1) квантование; 2) упрощение границ; 3) отслеживание границ;
4) сегментация границ (связные области); 5) расстановка меток (с учётом пересечений).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from typing import Callable, List, Optional, Tuple

import numpy as np
import cv2

try:
    from skimage import segmentation as sk_seg
    _HAS_SKIMAGE = True
except ImportError:
    _HAS_SKIMAGE = False

LABELS = "1234567890ABCDEFGHIJKLMNOPQRSTUVWXYZ"
MAX_SIZE = 2000  # рабочее разрешение для квантования (больше = детальнее, как в эталоне)

# A4 в пикселях при 300 DPI (печать высокого качества)
A4_MM = (210.0, 297.0)
A4_DPI = 300
A4_WIDTH_PX = int(A4_MM[0] * A4_DPI / 25.4)
A4_HEIGHT_PX = int(A4_MM[1] * A4_DPI / 25.4)

# Пайплайн: квантование → упрощение → отслеживание границ → сегментация границ → расстановка меток
PIPELINE_STEPS = [
    "Квантование изображения",
    "Упрощение границ",
    "Отслеживание границ",
    "Сегментация границ",
    "Расстановка меток",
]


def _resize_keep_aspect(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    if max(w, h) <= max_side:
        return img
    if w >= h:
        new_w = max_side
        new_h = int(round(h * max_side / w))
    else:
        new_h = max_side
        new_w = int(round(w * max_side / h))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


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


def _edge_preserving_label_smooth(color_index: np.ndarray, bgr: np.ndarray, grad_percentile: float = 55.0) -> np.ndarray:
    """
    Сглаживание карты меток с сохранением границ: медианный фильтр только в «плоских» областях,
    на границах исходного изображения метки не меняем — убираем шум без размытия контуров.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    thresh = np.percentile(grad, grad_percentile)
    flat = (grad < thresh)
    smoothed = cv2.medianBlur(color_index, 3)
    out = np.where(flat, smoothed, color_index)
    return out.astype(np.uint8)


def _morphological_cleanup(color_index: np.ndarray) -> np.ndarray:
    """
    Убираем шум и лишние элементы: мелкие точки (OPEN), сглаживание границ (median).
    Без агрессивного размытия — только удаление одиночных пикселей и мелких пятен.
    """
    out = color_index.copy().astype(np.uint8)
    kernel = np.ones((2, 2), np.uint8)
    out = cv2.morphologyEx(out, cv2.MORPH_OPEN, kernel)
    out = cv2.medianBlur(out, 3)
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
) -> np.ndarray:
    """
    Объединяем связные области одного цвета; области меньше min_area
    перекрашиваем в цвет наибольшего соседа (по площади). Итеративно,
    пока есть что объединять — убираем мелкий мусор и лишние элементы.
    """
    out = color_index.copy()
    max_id = int(color_index.max())
    for _ in range(6):  # больше проходов для тщательной очистки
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


def _smooth_contour(pts: np.ndarray, num_points: int = 80, smooth: float = 0.0) -> Optional[np.ndarray]:
    """Сглаживание замкнутого контура без scipy: передискретизация + усреднение по соседям."""
    if pts is None or len(pts) < 3:
        return pts
    pts = np.asarray(pts, dtype=np.float64)
    if pts.ndim == 3:
        pts = pts.squeeze(1)
    if pts.ndim == 1:
        pts = pts.reshape(-1, 2)
    n = len(pts)
    # замкнуть контур
    if np.any(pts[0] != pts[-1]):
        pts = np.vstack([pts, pts[0:1]])
        n = len(pts)
    # длина по рёбрам
    segs = np.diff(pts, axis=0)
    lengths = np.sqrt(np.sum(segs ** 2, axis=1))
    cum = np.concatenate([[0], np.cumsum(lengths)])
    total = cum[-1]
    if total <= 0:
        return pts[:-1].astype(np.float32)
    # равномерная выборка по длине
    t = np.linspace(0, total, num_points, endpoint=False)
    out = np.zeros((num_points, 2), dtype=np.float64)
    for i in range(num_points):
        s = t[i]
        idx = np.searchsorted(cum, s, side="right") - 1
        idx = min(idx, n - 2)
        frac = (s - cum[idx]) / (lengths[idx] + 1e-9)
        out[i] = (1 - frac) * pts[idx] + frac * pts[idx + 1]
    # сглаживание усреднением (несколько проходов)
    passes = max(1, int(smooth) + 2) if smooth else 2
    for _ in range(passes):
        out_new = out.copy()
        for i in range(num_points):
            prev_i = (i - 1) % num_points
            next_i = (i + 1) % num_points
            out_new[i] = 0.25 * out[prev_i] + 0.5 * out[i] + 0.25 * out[next_i]
        out = out_new
    return out.astype(np.float32)


def _get_region_contours(label_map: np.ndarray, label_value: int) -> List[np.ndarray]:
    """Контуры одной области (все связные компоненты). CHAIN_APPROX_NONE — без потери точек границы."""
    mask = (label_map == label_value).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return contours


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

    # Порог: контур считается внешней рамкой, если его bbox занимает ≥90% по ширине и высоте
    path_parts = []
    for pts in smoothed_contours:
        if len(pts) < 2:
            continue
        pts_f = np.asarray(pts, dtype=np.float64)
        min_x, max_x = float(pts_f[:, 0].min()), float(pts_f[:, 0].max())
        min_y, max_y = float(pts_f[:, 1].min()), float(pts_f[:, 1].max())
        bw = max_x - min_x
        bh = max_y - min_y
        if bw >= 0.9 * content_w and bh >= 0.9 * content_h:
            continue
        x0, y0 = tx(float(pts[0][0]), float(pts[0][1]))
        parts = [f"M {x0:.2f} {y0:.2f}"]
        for i in range(1, len(pts)):
            x, y = tx(float(pts[i][0]), float(pts[i][1]))
            parts.append(f"L {x:.2f} {y:.2f}")
        parts.append("Z")
        path_parts.append(" ".join(parts))

    candidates = [c for c in centroids if c["area"] >= min_area_label]
    areas = [c["area"] for c in candidates]
    ref_area = float(np.median(areas)) if areas else 1000.0
    px_to_mm = scale
    # Расстановка меток: крупные области первыми, размер от площади и расстояния до границы, уменьшение при пересечении
    placed: List[Tuple[float, float, float, float]] = []
    text_parts = []
    for c in sorted(candidates, key=lambda x: -x["area"]):
        label = LABELS[c["color_index"]]
        cx_mm, cy_mm = tx(float(c["x"]), float(c["y"]))
        area = max(1, c["area"])
        font_size = 1.0 + 1.2 * (np.sqrt(area) / (np.sqrt(ref_area) + 1e-6))
        font_size = max(0.85, min(3.2, font_size))
        dist_px = c.get("dist_to_boundary", 10.0)
        dist_mm = dist_px * px_to_mm
        font_size = min(font_size, max(0.55, dist_mm * 0.72))
        n_chars = max(1, len(label))
        w_mm = font_size * n_chars * 0.6
        h_mm = font_size * 1.2
        while font_size >= 0.5:
            left, right = cx_mm - w_mm / 2, cx_mm + w_mm / 2
            top, bottom = cy_mm - h_mm / 2, cy_mm + h_mm / 2
            overlap = any(
                not (right < pl[0] or left > pl[1] or bottom < pl[2] or top > pl[3])
                for pl in placed
            )
            if not overlap:
                break
            font_size *= 0.82
            w_mm = font_size * n_chars * 0.6
            h_mm = font_size * 1.2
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


def _preview_contours(content_w: int, content_h: int, outline_paths: List[np.ndarray]) -> np.ndarray:
    """Превью: белый холст с чёрными контурами."""
    canvas = np.ones((content_h, content_w, 3), dtype=np.uint8) * 255
    for pts in outline_paths:
        if len(pts) < 2:
            continue
        pts_i = np.array(pts, dtype=np.int32)
        cv2.polylines(canvas, [pts_i], isClosed=True, color=(0, 0, 0), thickness=1, lineType=cv2.LINE_AA)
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


def _segment_boundary_regions(color_index: np.ndarray, min_area: int = 0) -> List[dict]:
    """
    Сегментация границ: каждая связная компонента одного цвета — отдельный сегмент.
    Возвращает список сегментов с центроидом, площадью, цветом и расстоянием до границы.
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
            cx, cy = centroids[i]
            comp_mask = (labels == i).astype(np.uint8)
            comp_inv = (1 - comp_mask).astype(np.uint8)
            dist_img = cv2.distanceTransform(comp_inv, cv2.DIST_L2, 5)
            ix, iy = int(np.clip(cx, 0, w - 1)), int(np.clip(cy, 0, h - 1))
            dist_to_boundary = float(dist_img[iy, ix]) if comp_mask[iy, ix] else 0.0
            result.append({
                "x": float(cx), "y": float(cy), "color_index": int(color_id), "area": int(area),
                "dist_to_boundary": max(0.5, dist_to_boundary),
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
    Пайплайн: квантование → упрощение границ → отслеживание границ → сегментация границ → расстановка меток.
    preview_callback(step, name, bgr_image) вызывается после каждого шага для превью по этапам.
    """
    def report(step: int, name: str) -> None:
        if progress_callback:
            progress_callback(step, name)

    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    img = _resize_keep_aspect(image, max_side)
    h, w = img.shape[:2]
    img = cv2.bilateralFilter(img, d=5, sigmaColor=25, sigmaSpace=25)

    # ——— 1) Квантование изображения ———
    report(0, PIPELINE_STEPS[0])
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
        preview_callback(0, PIPELINE_STEPS[0], _preview_quantized(color_index, palette))

    # ——— 2) Постепенное упрощение границ (с сохранением границ исходника) ———
    report(1, PIPELINE_STEPS[1])
    color_index = _edge_preserving_label_smooth(color_index, img, grad_percentile=58.0)
    color_index = _morphological_cleanup(color_index)
    min_area = min_region_area if min_region_area is not None else max(80, (h * w) // 6000)
    color_index = _merge_small_regions(color_index, min_area=min_area)
    color_index, palette = _merge_adjacent_similar_colors(color_index, palette, dist_threshold=26.0)
    if preview_callback:
        preview_callback(1, PIPELINE_STEPS[1], _preview_quantized(color_index, palette))

    # ——— 3) Отслеживание границ: только из изображения с упрощёнными границами (этап 2) ———
    report(2, PIPELINE_STEPS[2])
    s_val = smooth_s if smooth_s is not None else max(0.8, (h * w) / 1e6)
    smoothed_contours = _get_smoothed_contours(
        color_index,
        smooth_points=max(220, smooth_contour_points),
        smooth_s=s_val,
    )
    outline_paths = _get_unique_boundary_paths(smoothed_contours, w, h)
    if preview_callback:
        preview_callback(2, PIPELINE_STEPS[2], _preview_contours(w, h, outline_paths))

    # ——— 4) Сегментация границ: связные компоненты по карте зон ———
    report(3, PIPELINE_STEPS[3])
    min_area_segment = max(20, (h * w) // 15000)
    segments = _segment_boundary_regions(color_index, min_area=min_area_segment)
    if preview_callback:
        preview_callback(3, PIPELINE_STEPS[3], _preview_segmentation(w, h, outline_paths, segments))

    # ——— 5) Расстановка меток: фильтр по площади, размер от области и расстояния до границы ———
    report(4, PIPELINE_STEPS[4])
    min_area_label = max(60, (h * w) // 8000)
    if preview_callback:
        preview_callback(4, PIPELINE_STEPS[4], _preview_with_labels(w, h, outline_paths, segments, palette, min_area_label))

    svg_str = _build_svg(w, h, outline_paths, segments, palette, min_area_label)

    legend = []
    for i in range(len(palette)):
        if i >= len(LABELS):
            break
        b, g, r = palette[i].tolist()
        legend.append((LABELS[i], (r, g, b)))
    return svg_str, legend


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
