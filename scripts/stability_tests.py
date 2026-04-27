import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

# Optional plotting (only used if --plot is passed)
try:
    import matplotlib.pyplot as plt  # type: ignore
except Exception:  # pragma: no cover
    plt = None


@dataclass
class FrameMetric:
    frame_idx: int
    time_sec: float
    value: float


@dataclass
class FrameEval:
    """Per-frame evaluation result used internally for tracking/recording."""

    value: Optional[float]
    tag_centroid: Optional[Tuple[float, float]]
    debug: Optional[dict] = None


def translate_image(image: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Translate image by (dx, dy) pixels."""
    h, w = image.shape[:2]
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def contour_centroid(contour: np.ndarray) -> Optional[Tuple[float, float]]:
    """Compute contour centroid (cx, cy). contour can be (N,2) or (N,1,2)."""
    c = np.asarray(contour)
    if c.size == 0:
        return None
    if c.ndim == 3:
        c = c.reshape(-1, 2)
    if c.ndim != 2 or c.shape[1] != 2:
        return None
    m = cv2.moments(c.astype(np.float32))
    if abs(m["m00"]) < 1e-6:
        return None
    cx = m["m10"] / m["m00"]
    cy = m["m01"] / m["m00"]
    return float(cx), float(cy)


def closest_point_on_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, float]:
    """Closest point from p to segment ab, returns (closest_point, distance)."""
    ap = p - a
    ab = b - a
    ab_len2 = float(np.dot(ab, ab))
    if ab_len2 <= 1e-12:
        return a, float(np.linalg.norm(ap))
    t = float(np.dot(ap, ab) / ab_len2)
    t = max(0.0, min(1.0, t))
    closest = a + t * ab
    return closest, float(np.linalg.norm(p - closest))


def min_distance_contour_to_contour(tag_contour: np.ndarray, belt_contour: np.ndarray) -> Optional[float]:
    """True shortest distance between tag contour points and belt contour segments."""
    if tag_contour is None or belt_contour is None:
        return None
    tag_pts = np.asarray(tag_contour, dtype=np.float32).reshape(-1, 2)
    belt_pts = np.asarray(belt_contour, dtype=np.float32).reshape(-1, 2)
    if tag_pts.shape[0] == 0 or belt_pts.shape[0] < 2:
        return None

    min_d = float("inf")
    for p in tag_pts:
        for i in range(belt_pts.shape[0]):
            a = belt_pts[i]
            b = belt_pts[(i + 1) % belt_pts.shape[0]]
            _, d = closest_point_on_segment(p, a, b)
            if d < min_d:
                min_d = d
    return float(min_d) if math.isfinite(min_d) else None


def min_dx_contour_to_contour(tag_contour: np.ndarray, belt_contour: np.ndarray) -> Optional[float]:
    """
    Signed x-component at the closest tag->belt pair:
      dx = x_belt_closest - x_tag_point
    This is useful for injection linearity with positive/negative dx.
    """
    if tag_contour is None or belt_contour is None:
        return None
    tag_pts = np.asarray(tag_contour, dtype=np.float32).reshape(-1, 2)
    belt_pts = np.asarray(belt_contour, dtype=np.float32).reshape(-1, 2)
    if tag_pts.shape[0] == 0 or belt_pts.shape[0] < 2:
        return None

    best_d = float("inf")
    best_dx: Optional[float] = None
    for p in tag_pts:
        for i in range(belt_pts.shape[0]):
            a = belt_pts[i]
            b = belt_pts[(i + 1) % belt_pts.shape[0]]
            closest, d = closest_point_on_segment(p, a, b)
            if d < best_d:
                best_d = d
                best_dx = float(closest[0] - p[0])
    if best_dx is None or not math.isfinite(float(best_dx)):
        return None
    return float(best_dx)


def extract_contours_from_result(
    result,
    belt_class_id: int,
    tag_class_ids: Iterable[int],
    min_area: float = 50.0,
    approx_eps_factor: float = 0.0008,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Extract tag/belt contours from ultralytics result.masks.xy (image coords).
    Returns: (tag_contours, belt_contours)
    """
    tag_ids = set(int(x) for x in tag_class_ids)
    tag_contours: List[np.ndarray] = []
    belt_contours: List[np.ndarray] = []

    if result.masks is None or result.boxes is None:
        return tag_contours, belt_contours

    cls_array = result.boxes.cls.cpu().numpy()
    masks_xy = result.masks.xy  # list of [N, 2] arrays

    for i, cls_id in enumerate(cls_array):
        cls_id_int = int(cls_id)
        if cls_id_int != belt_class_id and cls_id_int not in tag_ids:
            continue

        polygon = masks_xy[i]
        if polygon is None or len(polygon) == 0:
            continue

        contour = np.array(polygon, dtype=np.float32).reshape(-1, 1, 2)
        area = float(cv2.contourArea(contour))
        if area < min_area:
            continue

        eps = float(approx_eps_factor) * float(cv2.arcLength(contour, True))
        contour = cv2.approxPolyDP(contour, eps, True)
        if contour is None or contour.size == 0:
            continue

        if cls_id_int == belt_class_id:
            belt_contours.append(contour)
        else:
            tag_contours.append(contour)

    return tag_contours, belt_contours


def pick_largest_contour(contours: List[np.ndarray]) -> Optional[np.ndarray]:
    if not contours:
        return None
    best = None
    best_area = -1.0
    for c in contours:
        try:
            a = float(cv2.contourArea(c))
        except Exception:
            continue
        if a > best_area:
            best_area = a
            best = c
    return best


def _parse_hsv_triplet(s: str) -> Tuple[int, int, int]:
    parts = [p.strip() for p in s.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Expected HSV triplet 'h,s,v', got: {s!r}")
    return int(parts[0]), int(parts[1]), int(parts[2])


def _extract_contours_from_binary(mask_u8: np.ndarray, min_area: float = 50.0) -> List[np.ndarray]:
    if mask_u8 is None or mask_u8.size == 0:
        return []
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out: List[np.ndarray] = []
    for c in contours:
        try:
            a = float(cv2.contourArea(c))
        except Exception:
            continue
        if a >= float(min_area):
            out.append(c)
    return out


def extract_tag_contours_traditional(
    frame: np.ndarray,
    hsv_low: Tuple[int, int, int],
    hsv_high: Tuple[int, int, int],
    hsv_low2: Optional[Tuple[int, int, int]] = None,
    hsv_high2: Optional[Tuple[int, int, int]] = None,
    min_area: float = 50.0,
    morph_kernel: int = 5,
) -> List[np.ndarray]:
    """
    Pure-traditional tag extraction using HSV color thresholding + morphology.
    This is meant for controlled setups where the tag has a distinct color.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    low = np.array(list(hsv_low), dtype=np.uint8)
    high = np.array(list(hsv_high), dtype=np.uint8)
    mask1 = cv2.inRange(hsv, low, high)

    mask = mask1
    if hsv_low2 is not None and hsv_high2 is not None:
        low2 = np.array(list(hsv_low2), dtype=np.uint8)
        high2 = np.array(list(hsv_high2), dtype=np.uint8)
        mask2 = cv2.inRange(hsv, low2, high2)
        mask = cv2.bitwise_or(mask1, mask2)

    k = max(3, int(morph_kernel) | 1)
    kernel = np.ones((k, k), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    return _extract_contours_from_binary(mask, min_area=min_area)


def _select_tag_contour(
    tag_contours: List[np.ndarray],
    tag_index: int,
    prev_tag_centroid: Optional[Tuple[float, float]],
    track_tag: bool,
) -> Tuple[Optional[np.ndarray], Optional[Tuple[float, float]]]:
    """Pick a tag contour with optional tracking; returns (tag_contour, tag_centroid)."""
    if not tag_contours:
        return None, None

    tag = None
    if track_tag and prev_tag_centroid is not None:
        best_d = float("inf")
        for c in tag_contours:
            cc = contour_centroid(c)
            if cc is None:
                continue
            d = float((cc[0] - prev_tag_centroid[0]) ** 2 + (cc[1] - prev_tag_centroid[1]) ** 2)
            if d < best_d:
                best_d = d
                tag = c

    if tag is None:
        # fallback: sort tags by area desc for stable selection
        tag_contours_sorted = sorted(tag_contours, key=lambda c: float(cv2.contourArea(c)), reverse=True)
        if tag_index < 0 or tag_index >= len(tag_contours_sorted):
            return None, None
        tag = tag_contours_sorted[tag_index]

    cc = contour_centroid(tag)
    return tag, cc


def compute_metric_for_frame_yolo(
    model: YOLO,
    frame: np.ndarray,
    conf: float,
    belt_class_id: int,
    tag_class_ids: Iterable[int],
    metric: str,
    tag_index: int = 0,
    prev_tag_centroid: Optional[Tuple[float, float]] = None,
    track_tag: bool = True,
    approx_eps_factor: float = 0.0008,
) -> FrameEval:
    """
    metric:
      - belt_cx: belt contour centroid x
      - tag_cx: tag contour centroid x (tag_index selects which tag after sorting by area desc)
      - min_dist: min distance between selected tag and belt (true contour-to-segment)
      - min_dx: signed x-component at the closest tag->belt pair (can be +/-)
      - cx_gap: signed x gap = belt_cx - tag_cx (can be +/-), recommended for injection linearity
    """
    results = model(frame, conf=conf, verbose=False)
    r = results[0]
    tag_contours, belt_contours = extract_contours_from_result(
        r,
        belt_class_id=belt_class_id,
        tag_class_ids=tag_class_ids,
        approx_eps_factor=approx_eps_factor,
    )

    belt = pick_largest_contour(belt_contours)
    belt_cx: Optional[float] = None
    if belt is not None:
        bc = contour_centroid(belt)
        belt_cx = None if bc is None else float(bc[0])
    if metric == "belt_cx":
        return FrameEval(value=belt_cx, tag_centroid=None)

    tag, tag_c = _select_tag_contour(
        tag_contours=tag_contours,
        tag_index=tag_index,
        prev_tag_centroid=prev_tag_centroid,
        track_tag=track_tag,
    )
    if tag is None:
        return FrameEval(value=None, tag_centroid=None)

    if metric == "tag_cx":
        return FrameEval(value=None if tag_c is None else tag_c[0], tag_centroid=tag_c)

    if metric == "cx_gap":
        if belt_cx is None or tag_c is None:
            return FrameEval(value=None, tag_centroid=tag_c, debug={"tag": tag, "belt": belt})
        return FrameEval(value=float(belt_cx - float(tag_c[0])), tag_centroid=tag_c, debug={"tag": tag, "belt": belt})

    if metric == "min_dist":
        if belt is None:
            return FrameEval(value=None, tag_centroid=tag_c)
        return FrameEval(value=min_distance_contour_to_contour(tag, belt), tag_centroid=tag_c, debug={"tag": tag, "belt": belt})

    if metric == "min_dx":
        if belt is None:
            return FrameEval(value=None, tag_centroid=tag_c)
        return FrameEval(value=min_dx_contour_to_contour(tag, belt), tag_centroid=tag_c, debug={"tag": tag, "belt": belt})

    raise ValueError(f"Unknown metric: {metric}")


def compute_metric_for_frame_canny_hough(
    frame: np.ndarray,
    conf: float,
    belt_class_id: int,
    tag_class_ids: Iterable[int],
    metric: str,
    tag_index: int = 0,
    prev_tag_centroid: Optional[Tuple[float, float]] = None,
    track_tag: bool = True,
    canny_t1: int = 50,
    canny_t2: int = 150,
    use_yolo_tag: bool = True,
    tag_model: Optional[YOLO] = None,
    tag_hsv_low: Tuple[int, int, int] = (0, 0, 200),
    tag_hsv_high: Tuple[int, int, int] = (180, 60, 255),
    tag_hsv_low2: Optional[Tuple[int, int, int]] = None,
    tag_hsv_high2: Optional[Tuple[int, int, int]] = None,
    tag_min_area: float = 80.0,
) -> FrameEval:
    """
    Traditional belt extraction (Canny->morph->contour), tag still from YOLO.

    Supports metrics:
      - belt_cx: centroid x of extracted belt contour
      - tag_cx: centroid x of selected tag contour (tracked)
      - min_dist: true shortest distance between selected tag contour and extracted belt contour
      - min_dx: signed x-component at the closest tag->belt pair (can be +/-)
      - cx_gap: signed x gap = belt_cx - tag_cx (can be +/-), recommended for injection linearity
    """
    # 1) tag (either YOLO or pure-traditional HSV thresholding)
    if use_yolo_tag:
        if tag_model is None:
            raise ValueError("use_yolo_tag=True requires tag_model")
        results = tag_model(frame, conf=conf, verbose=False)
        r = results[0]
        tag_contours, _ = extract_contours_from_result(
            r,
            belt_class_id=-1,  # ignore belt classes; keep tags only
            tag_class_ids=tag_class_ids,
            approx_eps_factor=0.0008,
        )
    else:
        tag_contours = extract_tag_contours_traditional(
            frame=frame,
            hsv_low=tag_hsv_low,
            hsv_high=tag_hsv_high,
            hsv_low2=tag_hsv_low2,
            hsv_high2=tag_hsv_high2,
            min_area=tag_min_area,
        )
    tag, tag_c = _select_tag_contour(
        tag_contours=tag_contours,
        tag_index=tag_index,
        prev_tag_centroid=prev_tag_centroid,
        track_tag=track_tag,
    )
    if metric == "tag_cx":
        return FrameEval(value=None if tag_c is None else tag_c[0], tag_centroid=tag_c, debug={"tag": tag})

    # 2) belt from canny-based contour extraction
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
    edges = cv2.Canny(blurred, threshold1=int(canny_t1), threshold2=int(canny_t2))

    # close small gaps then fill region
    kernel = np.ones((5, 5), np.uint8)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    dil = cv2.dilate(closed, kernel, iterations=1)

    contours, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    belt = pick_largest_contour(contours) if contours else None
    if belt is None:
        return FrameEval(value=None, tag_centroid=tag_c, debug={"tag": tag})

    if metric == "belt_cx":
        c = contour_centroid(belt)
        return FrameEval(value=None if c is None else c[0], tag_centroid=None, debug={"belt": belt})

    if metric == "cx_gap":
        bc = contour_centroid(belt)
        if bc is None or tag_c is None:
            return FrameEval(value=None, tag_centroid=tag_c, debug={"tag": tag, "belt": belt})
        return FrameEval(value=float(float(bc[0]) - float(tag_c[0])), tag_centroid=tag_c, debug={"tag": tag, "belt": belt})

    if metric == "min_dist":
        if tag is None:
            return FrameEval(value=None, tag_centroid=tag_c, debug={"belt": belt})
        return FrameEval(value=min_distance_contour_to_contour(tag, belt), tag_centroid=tag_c, debug={"tag": tag, "belt": belt})

    if metric == "min_dx":
        if tag is None:
            return FrameEval(value=None, tag_centroid=tag_c, debug={"belt": belt})
        return FrameEval(value=min_dx_contour_to_contour(tag, belt), tag_centroid=tag_c, debug={"tag": tag, "belt": belt})

    raise ValueError(f"Unknown metric: {metric}")


def run_stability(
    method: str,
    model_v8: YOLO,
    model_v5: Optional[YOLO],
    video_path: str,
    out_csv: str,
    conf: float,
    belt_class_id: int,
    tag_class_ids: List[int],
    metric: str,
    tag_index: int,
    approx_eps_factor: float,
    debug_video: str = "",
    debug_every: int = 1,
    canny_t1: int = 50,
    canny_t2: int = 150,
    canny_use_yolo_tag: bool = True,
    tag_hsv_low: Tuple[int, int, int] = (0, 0, 200),
    tag_hsv_high: Tuple[int, int, int] = (180, 60, 255),
    tag_hsv_low2: Optional[Tuple[int, int, int]] = None,
    tag_hsv_high2: Optional[Tuple[int, int, int]] = None,
    tag_min_area: float = 80.0,
) -> List[FrameMetric]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    rows: List[FrameMetric] = []
    prev_tag_c: Optional[Tuple[float, float]] = None
    frame_idx = 0

    writer = None
    if debug_video.strip():
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or not math.isfinite(float(fps)) or float(fps) <= 0:
            fps = 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        Path(debug_video).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(debug_video, fourcc, float(fps), (w, h))

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        t = float(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)

        if method == "yolov8seg":
            ev = compute_metric_for_frame_yolo(
                model=model_v8,
                frame=frame,
                conf=conf,
                belt_class_id=belt_class_id,
                tag_class_ids=tag_class_ids,
                metric=metric,
                tag_index=tag_index,
                prev_tag_centroid=prev_tag_c,
                track_tag=True,
                approx_eps_factor=approx_eps_factor,
            )
        elif method == "yolov5seg":
            if model_v5 is None:
                raise ValueError("method=yolov5seg requires --model-v5")
            ev = compute_metric_for_frame_yolo(
                model=model_v5,
                frame=frame,
                conf=conf,
                belt_class_id=belt_class_id,
                tag_class_ids=tag_class_ids,
                metric=metric,
                tag_index=tag_index,
                prev_tag_centroid=prev_tag_c,
                track_tag=True,
                approx_eps_factor=approx_eps_factor,
            )
        elif method == "canny_hough":
            # tag still uses YOLOv8 weights unless you later split a dedicated tag detector
            ev = compute_metric_for_frame_canny_hough(
                frame=frame,
                conf=conf,
                belt_class_id=belt_class_id,
                tag_class_ids=tag_class_ids,
                metric=metric,
                tag_index=tag_index,
                prev_tag_centroid=prev_tag_c,
                track_tag=True,
                canny_t1=canny_t1,
                canny_t2=canny_t2,
                use_yolo_tag=canny_use_yolo_tag,
                tag_model=model_v8 if canny_use_yolo_tag else None,
                tag_hsv_low=tag_hsv_low,
                tag_hsv_high=tag_hsv_high,
                tag_hsv_low2=tag_hsv_low2,
                tag_hsv_high2=tag_hsv_high2,
                tag_min_area=tag_min_area,
            )
        else:
            raise ValueError(f"Unknown method: {method}")

        # Always record each frame; use NaN for missing detections to preserve alignment
        rows.append(
            FrameMetric(
                frame_idx=frame_idx,
                time_sec=t,
                value=float(ev.value) if ev.value is not None else float("nan"),
            )
        )

        # update tracking centroid using selection from this frame
        if metric in {"tag_cx", "min_dist", "min_dx"} and ev.tag_centroid is not None:
            prev_tag_c = ev.tag_centroid

        # Optional debug visualization video
        if writer is not None and (debug_every <= 1 or (frame_idx % int(debug_every) == 0)):
            vis = frame.copy()
            dbg = ev.debug or {}
            belt = dbg.get("belt", None)
            tag = dbg.get("tag", None)
            if belt is not None:
                cv2.drawContours(vis, [np.asarray(belt).astype(np.int32)], -1, (0, 0, 255), 2)
            if tag is not None:
                cv2.drawContours(vis, [np.asarray(tag).astype(np.int32)], -1, (0, 255, 0), 2)
                cc = contour_centroid(tag)
                if cc is not None:
                    cv2.circle(vis, (int(cc[0]), int(cc[1])), 4, (0, 255, 0), -1)
            if belt is not None:
                bc = contour_centroid(belt)
                if bc is not None:
                    cv2.circle(vis, (int(bc[0]), int(bc[1])), 4, (0, 0, 255), -1)
            txt = f"method={method} metric={metric} value={rows[-1].value:.2f}"
            cv2.putText(vis, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            writer.write(vis)

        frame_idx += 1

    cap.release()
    if writer is not None:
        writer.release()

    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame_idx", "time_sec", "value"])
        for r in rows:
            w.writerow([r.frame_idx, f"{r.time_sec:.3f}", f"{r.value:.6f}"])

    return rows


def summarize(values: np.ndarray) -> dict:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"mean": None, "std": None, "ptp": None}
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "ptp": float(np.max(values) - np.min(values)),
    }


def summarize_trimmed(values: np.ndarray, trim_ratio: float = 0.01) -> dict:
    """Robust summary by trimming both tails (e.g., 1% each side)."""
    v = values[np.isfinite(values)]
    if v.size == 0:
        return {"mean": None, "std": None, "ptp": None, "n": 0}
    v = np.sort(v)
    k = int(round(v.size * trim_ratio))
    if v.size - 2 * k <= 1:
        core = v
    else:
        core = v[k:-k]
    return {
        "mean": float(np.mean(core)),
        "std": float(np.std(core)),
        "ptp": float(np.max(core) - np.min(core)),
        "n": int(core.size),
    }


def plot_stability_curve(
    frame_idx: np.ndarray,
    values: np.ndarray,
    out_path: str,
    title: str,
    ylabel: str,
    moving_avg_window: int = 31,
    trimmed_mean: Optional[float] = None,
) -> None:
    if plt is None:
        raise RuntimeError("matplotlib is not available. Please `pip install matplotlib` or run without --plot.")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    v = values.astype(np.float32)
    finite = np.isfinite(v)

    # Moving average over finite values only (for visualization)
    v_ma = np.full_like(v, np.nan, dtype=np.float32)
    if moving_avg_window and moving_avg_window >= 3:
        half = moving_avg_window // 2
        for i in range(len(v)):
            a = max(0, i - half)
            b = min(len(v), i + half + 1)
            w = v[a:b]
            ww = w[np.isfinite(w)]
            if ww.size:
                v_ma[i] = float(np.mean(ww))

    fig = plt.figure(figsize=(14, 5), dpi=150)
    ax = fig.add_subplot(1, 1, 1)
    ax.plot(frame_idx, v, linewidth=0.8, color="#1f77b4", label="per-frame")
    if np.any(np.isfinite(v_ma)):
        ax.plot(frame_idx, v_ma, linewidth=1.2, color="#ff7f0e", label=f"moving avg (w={moving_avg_window})")

    ax.set_title(title)
    ax.set_xlabel("Frame index")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    # trimmed mean horizontal line
    if trimmed_mean is not None and np.isfinite(trimmed_mean):
        ax.axhline(trimmed_mean, color="#2ca02c", linestyle="--", linewidth=1.0, label="trimmed mean (1%)")

    ax.legend(loc="best")

    # annotate coverage
    cov = float(np.mean(finite)) * 100.0 if v.size else 0.0
    ax.text(
        0.99,
        0.01,
        f"coverage: {cov:.2f}%",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.85),
    )

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_injection_curve(inject_dx: np.ndarray, preds: np.ndarray, out_path: str, title: str) -> None:
    if plt is None:
        raise RuntimeError("matplotlib is not available. Please `pip install matplotlib` or run without --plot.")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(6, 6), dpi=150)
    ax = fig.add_subplot(1, 1, 1)

    ax.scatter(inject_dx, preds, s=30, color="#1f77b4", label="prediction")
    lo = float(np.nanmin(np.concatenate([inject_dx, preds])))
    hi = float(np.nanmax(np.concatenate([inject_dx, preds])))
    pad = (hi - lo) * 0.05 if hi > lo else 1.0
    lo -= pad
    hi += pad
    ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.0, label="ideal y=x")

    if inject_dx.size >= 2 and np.all(np.isfinite(preds)):
        k, b = np.polyfit(inject_dx, preds, 1)
        r2 = float(np.corrcoef(inject_dx, preds)[0, 1] ** 2)
        ax.text(
            0.01,
            0.99,
            f"fit: y={k:.3f}x+{b:.3f}\nR²={r2:.4f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.85),
        )

    ax.set_title(title)
    ax.set_xlabel("Injected displacement dx (px)")
    ax.set_ylabel("Predicted displacement (px)")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def run_injection(
    method: str,
    model_v8: YOLO,
    model_v5: Optional[YOLO],
    video_path: str,
    out_csv: str,
    conf: float,
    belt_class_id: int,
    tag_class_ids: List[int],
    metric: str,
    tag_index: int,
    dx_levels: List[float],
    approx_eps_factor: float,
    win_start: int = -1,
    win_end: int = -1,
) -> List[dict]:
    if method == "canny_hough":
        raise ValueError("method=canny_hough currently supports only --mode stability (no injection).")

    model = model_v8 if method == "yolov8seg" else model_v5
    if model is None:
        raise ValueError("method=yolov5seg requires --model-v5")

    # baseline (dx=0) mean, computed using THE SAME injection evaluation path
    # (important: ensures same tag selection/tracking behavior so Δpred(dx=0) ~= 0)
    base: float
    baseline_frame_vals: List[float] = []
    cap0 = cv2.VideoCapture(video_path)
    if not cap0.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    prev_tag_c0: Optional[Tuple[float, float]] = None
    frame_idx0 = 0
    while True:
        ret, frame = cap0.read()
        if not ret:
            break
        if win_start >= 0 and frame_idx0 < win_start:
            frame_idx0 += 1
            continue
        if win_end >= 0 and frame_idx0 > win_end:
            break
        ev0 = compute_metric_for_frame_yolo(
            model=model,
            frame=frame,
            conf=conf,
            belt_class_id=belt_class_id,
            tag_class_ids=tag_class_ids,
            metric=metric,
            tag_index=tag_index,
            prev_tag_centroid=prev_tag_c0,
            track_tag=True,
            approx_eps_factor=approx_eps_factor,
        )
        if metric in {"tag_cx", "min_dist", "min_dx"} and ev0.tag_centroid is not None:
            prev_tag_c0 = ev0.tag_centroid
        if ev0.value is not None and math.isfinite(float(ev0.value)):
            baseline_frame_vals.append(float(ev0.value))
        frame_idx0 += 1
    cap0.release()
    base = float(np.mean(np.array(baseline_frame_vals, dtype=np.float32))) if baseline_frame_vals else float("nan")

    # also save baseline frames for traceability
    baseline_name = f"baseline_{method}_{metric}_tag{tag_index}_conf{conf:.2f}_eps{approx_eps_factor:g}_dx0_frames.csv"
    baseline_out = Path(out_csv).with_name(baseline_name)
    baseline_out.parent.mkdir(parents=True, exist_ok=True)
    with open(baseline_out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["value"])
        for v in baseline_frame_vals:
            w.writerow([f"{v:.6f}"])

    results_summary: List[dict] = []

    for dx in dx_levels:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")

        frame_vals: List[float] = []
        prev_tag_c: Optional[Tuple[float, float]] = None
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if win_start >= 0 and frame_idx < win_start:
                frame_idx += 1
                continue
            if win_end >= 0 and frame_idx > win_end:
                break

            h, w = frame.shape[:2]

            # 1) 在原始帧上做一次分割，提取 belt/tag 的轮廓，用于生成“只移动 belt”的合成图像
            results0 = model(frame, conf=conf, verbose=False)
            r0 = results0[0]
            tag_contours0, belt_contours0 = extract_contours_from_result(
                r0,
                belt_class_id=belt_class_id,
                tag_class_ids=tag_class_ids,
                approx_eps_factor=approx_eps_factor,
            )
            belt0 = pick_largest_contour(belt_contours0)

            if belt0 is None:
                # 没有检测到皮带时，退化为不注入（保持整帧不变）
                injected = frame
            else:
                # 2) 构造 belt 掩码和 tag 掩码
                belt_mask = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(belt_mask, [belt0.astype(np.int32)], 255)

                tag_mask = np.zeros((h, w), dtype=np.uint8)
                if tag_contours0:
                    cv2.fillPoly(
                        tag_mask,
                        [c.astype(np.int32) for c in tag_contours0],
                        255,
                    )

                # 仅对“皮带非 tag 区域”做平移，tag 像素保持不动
                belt_only_mask = cv2.bitwise_and(
                    belt_mask, cv2.bitwise_not(tag_mask)
                )

                shifted = translate_image(frame, dx=dx, dy=0)
                injected = frame.copy()
                m = belt_only_mask.astype(bool)
                injected[m] = shifted[m]

            # 3) 在合成后的 injected 帧上重新推理，计算指标
            ev = compute_metric_for_frame_yolo(
                model=model,
                frame=injected,
                conf=conf,
                belt_class_id=belt_class_id,
                tag_class_ids=tag_class_ids,
                metric=metric,
                tag_index=tag_index,
                prev_tag_centroid=prev_tag_c,
                track_tag=True,
                approx_eps_factor=approx_eps_factor,
            )
            if metric in {"tag_cx", "min_dist", "min_dx"} and ev.tag_centroid is not None:
                prev_tag_c = ev.tag_centroid
            if ev.value is not None and math.isfinite(float(ev.value)):
                frame_vals.append(float(ev.value))
            frame_idx += 1
        cap.release()

        if frame_vals:
            pred_mean_abs = float(np.mean(np.array(frame_vals, dtype=np.float32)))
        else:
            pred_mean_abs = float("nan")

        # Δpred = pred_abs - base (base may be nan if baseline had no valid frames)
        if math.isfinite(pred_mean_abs) and math.isfinite(base):
            pred = pred_mean_abs - base
        else:
            pred = float("nan")

        err = abs(pred - dx) if math.isfinite(pred) else float("nan")
        results_summary.append(
            {
                "inject_dx": dx,
                "pred": float(pred),  # 这里的 pred 实际表示 Δpred
                "abs_error": float(err),
                "pred_mean_abs": pred_mean_abs,
            }
        )

    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["inject_dx", "pred", "abs_error", "pred_mean_abs"])
        w.writeheader()
        w.writerows(results_summary)

    return results_summary


def main():
    p = argparse.ArgumentParser(description="Stability + synthetic injection tests for segmentation output.")
    p.add_argument("--mode", choices=["stability", "injection"], required=True)
    p.add_argument("--model", required=True, help="YOLOv8Seg model path (.pt). Also used as tag detector for canny_hough.")
    p.add_argument("--model-v5", default="", help="YOLOv5Seg model path (.pt), required when --method yolov5seg")
    p.add_argument("--method", choices=["canny_hough", "yolov5seg", "yolov8seg"], default="yolov8seg")
    p.add_argument("--video", required=True, help="Video path")
    p.add_argument("--out", required=True, help="Output CSV path")
    p.add_argument("--plot", action="store_true", help="Save a PNG plot alongside CSV output")
    p.add_argument("--plot-out", default="", help="Optional plot output path (.png). Default: based on --out")
    p.add_argument("--conf", type=float, default=0.3)
    p.add_argument("--belt-class-id", type=int, default=0)
    p.add_argument("--tag-class-ids", type=str, default="2,3,4,6", help="Comma-separated tag class IDs")
    p.add_argument("--metric", choices=["belt_cx", "tag_cx", "min_dist", "min_dx", "cx_gap"], default="belt_cx")
    p.add_argument("--tag-index", type=int, default=0, help="Which tag to use after sorting tags by area desc")
    p.add_argument("--approx-eps-factor", type=float, default=0.0008, help="Polygon approx epsilon factor")
    p.add_argument("--dx-levels", type=str, default="0,5,10,20,50", help="Comma-separated dx levels for injection")
    p.add_argument("--win-start", type=int, default=-1, help="Use only frames in [win-start, win-end] for injection (baseline and injected). -1 means from start.")
    p.add_argument("--win-end", type=int, default=-1, help="Use only frames in [win-start, win-end] for injection (baseline and injected). -1 means to end.")

    # canny/traditional tuning + debug
    p.add_argument("--debug-video", default="", help="Optional debug overlay video output path (.mp4)")
    p.add_argument("--debug-every", type=int, default=1, help="Write every Nth frame to debug video (default=1)")
    p.add_argument("--canny-t1", type=int, default=50, help="Canny threshold1 (traditional belt)")
    p.add_argument("--canny-t2", type=int, default=150, help="Canny threshold2 (traditional belt)")
    p.add_argument("--canny-tag-mode", choices=["yolo", "hsv"], default="yolo", help="Tag detection mode for canny_hough method")
    p.add_argument("--tag-hsv-low", type=str, default="0,0,200", help="HSV low threshold for tag (h,s,v)")
    p.add_argument("--tag-hsv-high", type=str, default="180,60,255", help="HSV high threshold for tag (h,s,v)")
    p.add_argument("--tag-hsv-low2", type=str, default="", help="Optional 2nd HSV low threshold for tag (h,s,v), e.g. for red wrap-around")
    p.add_argument("--tag-hsv-high2", type=str, default="", help="Optional 2nd HSV high threshold for tag (h,s,v)")
    p.add_argument("--tag-min-area", type=float, default=80.0, help="Min contour area for tag (traditional hsv)")
    args = p.parse_args()

    tag_ids = [int(x.strip()) for x in args.tag_class_ids.split(",") if x.strip() != ""]

    model_v8 = YOLO(args.model)
    model_v5 = YOLO(args.model_v5) if args.model_v5.strip() != "" else None
    if args.method == "yolov5seg" and model_v5 is None:
        raise ValueError("--method yolov5seg requires --model-v5 PATH_TO_YOLOV5SEG_WEIGHTS")
    if args.mode == "stability":
        hsv_low = _parse_hsv_triplet(args.tag_hsv_low)
        hsv_high = _parse_hsv_triplet(args.tag_hsv_high)
        hsv_low2 = _parse_hsv_triplet(args.tag_hsv_low2) if args.tag_hsv_low2.strip() else None
        hsv_high2 = _parse_hsv_triplet(args.tag_hsv_high2) if args.tag_hsv_high2.strip() else None
        rows = run_stability(
            method=args.method,
            model_v8=model_v8,
            model_v5=model_v5,
            video_path=args.video,
            out_csv=args.out,
            conf=args.conf,
            belt_class_id=args.belt_class_id,
            tag_class_ids=tag_ids,
            metric=args.metric,
            tag_index=args.tag_index,
            approx_eps_factor=args.approx_eps_factor,
            debug_video=args.debug_video,
            debug_every=args.debug_every,
            canny_t1=args.canny_t1,
            canny_t2=args.canny_t2,
            canny_use_yolo_tag=(args.canny_tag_mode == "yolo"),
            tag_hsv_low=hsv_low,
            tag_hsv_high=hsv_high,
            tag_hsv_low2=hsv_low2,
            tag_hsv_high2=hsv_high2,
            tag_min_area=args.tag_min_area,
        )
        vals = np.array([r.value for r in rows], dtype=np.float32)
        finite = np.isfinite(vals)
        coverage = float(np.mean(finite)) if vals.size else 0.0
        s = summarize(vals)
        st = summarize_trimmed(vals, trim_ratio=0.01)
        print(
            f"[stability] method={args.method} metric={args.metric} frames={vals.size} coverage={coverage*100:.2f}% "
            f"mean={s['mean']:.4f} std={s['std']:.4f} ptp={s['ptp']:.4f} | "
            f"trim1% n={st['n']} mean={st['mean']:.4f} std={st['std']:.4f} ptp={st['ptp']:.4f}"
        )
        print(f"[stability] saved: {args.out}")
        if args.plot:
            plot_path = args.plot_out.strip() or str(Path(args.out).with_suffix(".png"))
            plot_stability_curve(
                frame_idx=np.array([r.frame_idx for r in rows], dtype=np.int32),
                values=vals,
                out_path=plot_path,
                title=f"Stability curve ({args.method}, {args.metric})",
                ylabel="Distance (px)" if args.metric == "min_dist" else "X (px)",
                trimmed_mean=st["mean"],
            )
            print(f"[stability] plot saved: {plot_path}")

    else:
        dx_levels = [float(x.strip()) for x in args.dx_levels.split(",") if x.strip() != ""]
        summary = run_injection(
            method=args.method,
            model_v8=model_v8,
            model_v5=model_v5,
            video_path=args.video,
            out_csv=args.out,
            conf=args.conf,
            belt_class_id=args.belt_class_id,
            tag_class_ids=tag_ids,
            metric=args.metric,
            tag_index=args.tag_index,
            dx_levels=dx_levels,
            approx_eps_factor=args.approx_eps_factor,
            win_start=args.win_start,
            win_end=args.win_end,
        )
        injects = np.array([r["inject_dx"] for r in summary], dtype=np.float32)
        preds = np.array([r["pred"] for r in summary], dtype=np.float32)
        if injects.size >= 2 and np.all(np.isfinite(preds)):
            # 此处拟合关系：Δpred ≈ a * dx + b
            a, b = np.polyfit(injects, preds, 1)
            r2 = float(np.corrcoef(injects, preds)[0, 1] ** 2)
            print(f"[injection] fit (Δpred): Δpred ≈ {a:.4f} * dx + {b:.4f}, R^2={r2:.4f}")
            if abs(a) > 1e-6 and math.isfinite(a) and math.isfinite(b):
                print(f"[injection] linear calibration: dx ≈ (Δpred - {b:.4f}) / {a:.4f}")
        print(f"[injection] saved: {args.out}")
        if args.plot:
            plot_path = args.plot_out.strip() or str(Path(args.out).with_suffix(".png"))
            plot_injection_curve(
                inject_dx=injects,
                preds=preds,
                out_path=plot_path,
                title=f"Injection linearity ({args.method}, {args.metric})",
            )
            print(f"[injection] plot saved: {plot_path}")


if __name__ == "__main__":
    main()

