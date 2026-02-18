"""
NumPaint Validation — метрики, пороги и адаптация параметров по этапам пайплайна.
Без эталона (reference-free): эвристические метрики и итеративное уточнение.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import cv2


@dataclass
class ValidationResult:
    """Результат валидации этапа."""
    stage: int
    metrics: Dict[str, float] = field(default_factory=dict)
    passed: bool = True
    failures: List[str] = field(default_factory=list)
    suggestions: Dict[str, Any] = field(default_factory=dict)


# Пороговые диапазоны (min, max) или (min,) для односторонних проверок
STAGE_THRESHOLDS = {
    0: {
        "sharpness": (80, None),      # мин. резкость после подготовки
        "noise_estimate": (None, 0.7),  # макс. шум
    },
    1: {
        "n_colors": (6, 35),
        "orphan_ratio": (None, 0.05),   # макс. доля «осиротевших» цветов
    },
    2: {
        "n_regions": (20, 1500),
        "small_region_ratio": (None, 0.55),
        "boundary_density": (0.02, 0.25),
    },
    3: {
        "path_count": (10, 10000),
        "degenerate_path_ratio": (None, 0.1),
        "avg_path_len": (8, 500),
    },
    4: {
        "segment_count": (10, 5000),
        "labeled_ratio": (0.6, None),
    },
    5: {
        "label_count": (5, 36),
        "svg_path_count": (5, 8000),
    },
}


def _check_threshold(name: str, value: float, bounds: Tuple[Optional[float], ...]) -> Optional[str]:
    """Возвращает описание нарушения или None если OK."""
    if bounds[0] is not None and value < bounds[0]:
        return f"{name}={value:.2f} < {bounds[0]}"
    if len(bounds) > 1 and bounds[1] is not None and value > bounds[1]:
        return f"{name}={value:.2f} > {bounds[1]}"
    return None


def validate_stage_0(quality: Any, img: np.ndarray) -> ValidationResult:
    """Валидация этапа подготовки изображения."""
    r = ValidationResult(stage=0)
    r.metrics["sharpness"] = quality.sharpness
    r.metrics["noise_estimate"] = quality.noise_estimate
    r.metrics["width"] = float(img.shape[1])
    r.metrics["height"] = float(img.shape[0])

    t = STAGE_THRESHOLDS.get(0, {})
    for k, bounds in t.items():
        if k not in r.metrics:
            continue
        err = _check_threshold(k, r.metrics[k], bounds)
        if err:
            r.failures.append(err)
            r.passed = False

    if not r.passed:
        if "sharpness" in str(r.failures):
            r.suggestions["force_sharpen"] = True
        if "noise" in str(r.failures).lower():
            r.suggestions["force_denoise"] = True
    return r


def validate_stage_1(
    color_index: np.ndarray,
    palette: np.ndarray,
    h: int,
    w: int,
) -> ValidationResult:
    """Валидация квантования."""
    r = ValidationResult(stage=1)
    n_colors = len(palette)
    total = h * w
    counts = np.bincount(color_index.ravel(), minlength=256)
    orphan = np.sum(counts[counts < max(2, total * 0.0005)])
    r.metrics["n_colors"] = float(n_colors)
    r.metrics["orphan_ratio"] = float(orphan / total) if total > 0 else 0

    t = STAGE_THRESHOLDS.get(1, {})
    for k, bounds in t.items():
        if k not in r.metrics:
            continue
        err = _check_threshold(k, r.metrics[k], bounds)
        if err:
            r.failures.append(err)
            r.passed = False

    if not r.passed:
        if "n_colors" in str(r.failures) and r.metrics.get("n_colors", 0) > 35:
            r.suggestions["merge_thresh"] = 22
            r.suggestions["merge_dist"] = 28
        elif "n_colors" in str(r.failures) and r.metrics.get("n_colors", 0) < 6:
            r.suggestions["merge_thresh"] = 30
            r.suggestions["merge_dist"] = 24
    return r


def validate_stage_2(
    color_index: np.ndarray,
    h: int,
    w: int,
) -> ValidationResult:
    """Валидация очистки карты зон."""
    r = ValidationResult(stage=2)
    total = h * w
    n_colors = int(color_index.max()) + 1
    region_count = 0
    small_count = 0
    boundary_pixels = 0
    min_area = max(20, total // 15000)

    for cid in range(n_colors):
        mask = (color_index == cid).astype(np.uint8)
        num_labels, labels, stats = cv2.connectedComponentsWithStats(mask, connectivity=8)[:3]
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            region_count += 1
            if area < min_area * 2:
                small_count += 1

    ci = color_index
    if ci.shape[1] > 1:
        boundary_pixels += int(np.sum(ci[:, :-1] != ci[:, 1:]))
    if ci.shape[0] > 1:
        boundary_pixels += int(np.sum(ci[:-1, :] != ci[1:, :]))

    r.metrics["n_regions"] = float(region_count)
    r.metrics["small_region_ratio"] = small_count / region_count if region_count > 0 else 0
    r.metrics["boundary_density"] = boundary_pixels / (2 * total) if total > 0 else 0

    t = STAGE_THRESHOLDS.get(2, {})
    for k, bounds in t.items():
        if k not in r.metrics:
            continue
        err = _check_threshold(k, r.metrics[k], bounds)
        if err:
            r.failures.append(err)
            r.passed = False

    if not r.passed:
        if "small_region_ratio" in str(r.failures):
            r.suggestions["min_area_factor"] = 1.3
        if "n_regions" in str(r.failures) and r.metrics.get("n_regions", 0) > 1500:
            r.suggestions["min_area_factor"] = 1.5
    return r


def validate_stage_3(
    outline_paths: List[Tuple[np.ndarray, bool]],
    content_w: int,
    content_h: int,
) -> ValidationResult:
    """Валидация векторизации границ."""
    r = ValidationResult(stage=3)
    if not outline_paths:
        r.passed = False
        r.failures.append("path_count=0")
        r.metrics["path_count"] = 0
        return r

    lens = [len(p[0]) for p in outline_paths]
    deg = sum(1 for L in lens if L < 3)
    r.metrics["path_count"] = float(len(outline_paths))
    r.metrics["degenerate_path_ratio"] = deg / len(outline_paths) if outline_paths else 0
    r.metrics["avg_path_len"] = float(np.mean(lens)) if lens else 0

    t = STAGE_THRESHOLDS.get(3, {})
    for k, bounds in t.items():
        if k not in r.metrics:
            continue
        err = _check_threshold(k, r.metrics[k], bounds)
        if err:
            r.failures.append(err)
            r.passed = False

    if not r.passed:
        if "degenerate" in str(r.failures).lower() or "avg_path_len" in str(r.failures):
            r.suggestions["douglas_peucker_eps"] = 0.4
            r.suggestions["min_path_len"] = 5
    return r


def validate_stage_4(
    segments: List[dict],
    min_area_label: int,
    total_pixels: int,
) -> ValidationResult:
    """Валидация сегментации."""
    r = ValidationResult(stage=4)
    labeled = sum(1 for s in segments if s.get("area", 0) >= min_area_label)
    r.metrics["segment_count"] = float(len(segments))
    r.metrics["labeled_ratio"] = labeled / len(segments) if segments else 0

    t = STAGE_THRESHOLDS.get(4, {})
    for k, bounds in t.items():
        if k not in r.metrics:
            continue
        err = _check_threshold(k, r.metrics[k], bounds)
        if err:
            r.failures.append(err)
            r.passed = False

    if not r.passed:
        if "labeled_ratio" in str(r.failures):
            r.suggestions["min_area_label_factor"] = 0.85
        if "segment_count" in str(r.failures):
            r.suggestions["min_compactness"] = 0.02
            r.suggestions["min_area_segment_factor"] = 0.7
    return r


def validate_stage_5(
    svg_str: str,
    legend: List[Tuple[str, Tuple[int, int, int]]],
) -> ValidationResult:
    """Валидация финального результата."""
    r = ValidationResult(stage=5)
    path_count = svg_str.count('<path d=')
    r.metrics["label_count"] = float(len(legend))
    r.metrics["svg_path_count"] = float(path_count)

    t = STAGE_THRESHOLDS.get(5, {})
    for k, bounds in t.items():
        if k not in r.metrics:
            continue
        err = _check_threshold(k, r.metrics[k], bounds)
        if err:
            r.failures.append(err)
            r.passed = False
    return r
