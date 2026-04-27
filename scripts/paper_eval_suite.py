import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO


ImageExts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


@dataclass
class PerImageMetrics:
    image_name: str
    iou: float
    bf: float
    hd95: float
    tip_dist_gt: float
    tip_dist_pred: float
    dist_abs_error: float
    pck_pass: int
    tip_error_px: float
    # failure accounting (paper-friendly reproducibility)
    has_gt_belt: int
    has_pred_belt: int
    has_gt_arrow: int
    has_pred_arrow: int
    has_gt_tip: int
    has_pred_tip: int
    failure_reason: str


def list_images(val_dir: Path) -> List[Path]:
    files = [p for p in val_dir.iterdir() if p.suffix.lower() in ImageExts]
    return sorted(files)


def parse_seg_label_to_masks(label_path: Path, shape_hw: Tuple[int, int]) -> List[Tuple[int, np.ndarray]]:
    h, w = shape_hw
    out: List[Tuple[int, np.ndarray]] = []
    if not label_path.exists():
        return out

    lines = label_path.read_text(encoding="utf-8").splitlines()
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 7:
            continue
        cls_id = int(float(parts[0]))
        coords = np.array([float(x) for x in parts[1:]], dtype=np.float32)
        if coords.size % 2 != 0:
            continue
        pts = coords.reshape(-1, 2)
        pts[:, 0] = np.clip(pts[:, 0] * w, 0, w - 1)
        pts[:, 1] = np.clip(pts[:, 1] * h, 0, h - 1)
        poly = pts.astype(np.int32).reshape(-1, 1, 2)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [poly], 1)
        out.append((cls_id, mask))
    return out


def merge_masks(class_masks: Sequence[Tuple[int, np.ndarray]], class_ids: Sequence[int]) -> np.ndarray:
    merged: Optional[np.ndarray] = None
    id_set = {int(x) for x in class_ids}
    for cls_id, mask in class_masks:
        if cls_id not in id_set:
            continue
        if merged is None:
            merged = mask.copy().astype(np.uint8)
        else:
            merged = np.maximum(merged, mask.astype(np.uint8))
    if merged is None:
        if class_masks:
            h, w = class_masks[0][1].shape
            return np.zeros((h, w), dtype=np.uint8)
        return np.zeros((1, 1), dtype=np.uint8)
    return (merged > 0).astype(np.uint8)


def predict_masks(model: YOLO, image_bgr: np.ndarray, conf: float, belt_class: int, arrow_classes: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    h, w = image_bgr.shape[:2]
    belt = np.zeros((h, w), dtype=np.uint8)
    arrow = np.zeros((h, w), dtype=np.uint8)
    results = model(image_bgr, conf=conf, verbose=False)
    r = results[0]
    if r.masks is None or r.boxes is None:
        return belt, arrow

    cls_array = r.boxes.cls.detach().cpu().numpy().astype(np.int32)
    masks_xy = r.masks.xy
    arrow_set = {int(x) for x in arrow_classes}
    for idx, cls_id in enumerate(cls_array):
        pts = masks_xy[idx]
        if pts is None or len(pts) == 0:
            continue
        contour = np.asarray(pts, dtype=np.int32).reshape(-1, 1, 2)
        if contour.shape[0] < 3:
            continue
        if int(cls_id) == int(belt_class):
            cv2.fillPoly(belt, [contour], 1)
        elif int(cls_id) in arrow_set:
            cv2.fillPoly(arrow, [contour], 1)
    return belt, arrow


def _largest_connected_component(mask_u8: np.ndarray, min_area: int = 50) -> np.ndarray:
    """Keep the largest connected component of a binary mask, suppressing small spurious regions."""
    if mask_u8 is None or mask_u8.size == 0:
        return mask_u8
    m = (mask_u8 > 0).astype(np.uint8)
    if int(m.sum()) == 0:
        return m
    num, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if num <= 1:
        return m
    # stats: [label, x, y, w, h, area] with label 0 as background
    areas = stats[1:, cv2.CC_STAT_AREA]
    idx = int(np.argmax(areas)) + 1
    if int(stats[idx, cv2.CC_STAT_AREA]) < int(min_area):
        return np.zeros_like(m)
    out = (labels == idx).astype(np.uint8)
    return out


def _morph_close(mask_u8: np.ndarray, k: int = 7, iters: int = 1) -> np.ndarray:
    if mask_u8 is None or mask_u8.size == 0:
        return mask_u8
    kk = max(3, int(k) | 1)
    kernel = np.ones((kk, kk), np.uint8)
    m = (mask_u8 > 0).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=int(iters))


def postprocess_belt_mask(mask_u8: np.ndarray, keep_largest: bool, morph_close_k: int, morph_close_iters: int, min_area: int) -> np.ndarray:
    m = (mask_u8 > 0).astype(np.uint8)
    if morph_close_k > 0 and morph_close_iters > 0:
        m = _morph_close(m, k=morph_close_k, iters=morph_close_iters)
    if keep_largest:
        m = _largest_connected_component(m, min_area=min_area)
    return (m > 0).astype(np.uint8)


def boundary_mask(mask_u8: np.ndarray) -> np.ndarray:
    if mask_u8.size == 0:
        return mask_u8
    k = np.ones((3, 3), np.uint8)
    er = cv2.erode(mask_u8, k, iterations=1)
    bd = mask_u8 - er
    return (bd > 0).astype(np.uint8)


def iou_score(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a > 0, b > 0).sum()
    union = np.logical_or(a > 0, b > 0).sum()
    return float(inter / union) if union > 0 else 0.0


def boundary_f1(pred: np.ndarray, gt: np.ndarray, tol_px: int = 2) -> float:
    pred_b = boundary_mask(pred)
    gt_b = boundary_mask(gt)
    if pred_b.sum() == 0 and gt_b.sum() == 0:
        return 1.0
    if pred_b.sum() == 0 or gt_b.sum() == 0:
        return 0.0
    gt_dt = cv2.distanceTransform((1 - gt_b).astype(np.uint8), cv2.DIST_L2, 3)
    pred_dt = cv2.distanceTransform((1 - pred_b).astype(np.uint8), cv2.DIST_L2, 3)

    pred_match = (gt_dt[pred_b > 0] <= tol_px).sum()
    gt_match = (pred_dt[gt_b > 0] <= tol_px).sum()

    p = float(pred_match / max(int(pred_b.sum()), 1))
    r = float(gt_match / max(int(gt_b.sum()), 1))
    return float(2 * p * r / (p + r + 1e-9))


def hd95(pred: np.ndarray, gt: np.ndarray) -> float:
    pred_b = boundary_mask(pred)
    gt_b = boundary_mask(gt)
    if pred_b.sum() == 0 or gt_b.sum() == 0:
        return float("nan")
    gt_dt = cv2.distanceTransform((1 - gt_b).astype(np.uint8), cv2.DIST_L2, 3)
    pred_dt = cv2.distanceTransform((1 - pred_b).astype(np.uint8), cv2.DIST_L2, 3)
    d_pred_to_gt = gt_dt[pred_b > 0]
    d_gt_to_pred = pred_dt[gt_b > 0]
    all_d = np.concatenate([d_pred_to_gt, d_gt_to_pred], axis=0)
    if all_d.size == 0:
        return float("nan")
    return float(np.percentile(all_d, 95))


def extract_tip(mask_u8: np.ndarray) -> Optional[Tuple[int, int]]:
    if mask_u8.sum() == 0:
        return None
    contours, _ = cv2.findContours((mask_u8 > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    pts = c.reshape(-1, 2).astype(np.float32)
    if pts.shape[0] < 3:
        return None
    center = pts.mean(axis=0)
    d = np.linalg.norm(pts - center[None, :], axis=1)
    i = int(np.argmax(d))
    return int(pts[i, 0]), int(pts[i, 1])


def mask_bbox(mask_u8: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Return xyxy bbox for a binary mask, or None if empty."""
    ys, xs = np.where((mask_u8 > 0).astype(np.uint8) > 0)
    if xs.size == 0:
        return None
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    return x1, y1, x2, y2


def point_to_boundary_distance(pt: Tuple[int, int], belt_mask_u8: np.ndarray) -> float:
    bd = boundary_mask(belt_mask_u8)
    ys, xs = np.where(bd > 0)
    if xs.size == 0:
        return float("nan")
    arr = np.stack([xs, ys], axis=1).astype(np.float32)
    p = np.array([pt[0], pt[1]], dtype=np.float32)
    d = np.linalg.norm(arr - p[None, :], axis=1)
    return float(d.min()) if d.size else float("nan")


def overlay_geom(image: np.ndarray, belt_mask: np.ndarray, arrow_mask: np.ndarray, color_belt=(0, 255, 0), color_arrow=(255, 255, 0)) -> np.ndarray:
    vis = image.copy()
    belt_bd = boundary_mask(belt_mask)
    arrow_bd = boundary_mask(arrow_mask)
    vis[belt_bd > 0] = color_belt
    vis[arrow_bd > 0] = color_arrow
    tip = extract_tip(arrow_mask)
    if tip is not None:
        cv2.circle(vis, tip, 4, (0, 0, 255), -1)
        d = point_to_boundary_distance(tip, belt_mask)
        cv2.putText(vis, f"d={d:.1f}px", (tip[0] + 8, tip[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
    return vis


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def write_csv(path: Path, rows: List[Dict[str, object]], fieldnames: List[str]) -> None:
    ensure_dir(path.parent)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def evaluate_one_model(
    model_name: str,
    model_path: Path,
    image_paths: Sequence[Path],
    labels_dir: Path,
    belt_class: int,
    arrow_classes: Sequence[int],
    conf: float,
    pck_alpha: float,
    pck_mode: str,
    keep_largest_belt: bool,
    morph_close_k: int,
    morph_close_iters: int,
    min_component_area: int,
) -> Tuple[List[PerImageMetrics], List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
    model = YOLO(str(model_path))
    per_image: List[PerImageMetrics] = []
    packs: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    for img_path in image_paths:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        label_path = labels_dir / f"{img_path.stem}.txt"
        gt_items = parse_seg_label_to_masks(label_path, (h, w))
        gt_belt = merge_masks(gt_items, [belt_class])
        gt_arrow = merge_masks(gt_items, arrow_classes)
        pred_belt, pred_arrow = predict_masks(model, img, conf, belt_class, arrow_classes)

        # Postprocess belt masks before boundary-sensitive metrics (paper-standard for structured objects)
        gt_belt_pp = postprocess_belt_mask(gt_belt, keep_largest_belt, morph_close_k, morph_close_iters, min_component_area)
        pred_belt_pp = postprocess_belt_mask(pred_belt, keep_largest_belt, morph_close_k, morph_close_iters, min_component_area)

        iou = iou_score(pred_belt_pp, gt_belt_pp)
        bf = boundary_f1(pred_belt_pp, gt_belt_pp, tol_px=2)
        h95 = hd95(pred_belt_pp, gt_belt_pp)

        gt_tip = extract_tip(gt_arrow)
        pred_tip = extract_tip(pred_arrow)
        gt_dist = point_to_boundary_distance(gt_tip, gt_belt_pp) if gt_tip is not None else float("nan")
        pred_dist = point_to_boundary_distance(pred_tip, pred_belt_pp) if pred_tip is not None else float("nan")
        dist_err = abs(pred_dist - gt_dist) if math.isfinite(gt_dist) and math.isfinite(pred_dist) else float("nan")

        has_gt_belt = int(gt_belt_pp.sum() > 0)
        has_pred_belt = int(pred_belt_pp.sum() > 0)
        has_gt_arrow = int(gt_arrow.sum() > 0)
        has_pred_arrow = int(pred_arrow.sum() > 0)
        has_gt_tip = int(gt_tip is not None)
        has_pred_tip = int(pred_tip is not None)
        failure_reason = ""
        if not has_gt_belt:
            failure_reason = "no_gt_belt"
        elif not has_pred_belt:
            failure_reason = "no_pred_belt"
        elif not has_gt_arrow:
            failure_reason = "no_gt_arrow"
        elif not has_pred_arrow:
            failure_reason = "no_pred_arrow"
        elif not has_gt_tip:
            failure_reason = "no_gt_tip"
        elif not has_pred_tip:
            failure_reason = "no_pred_tip"

        if gt_tip is not None and pred_tip is not None:
            tip_err = float(np.linalg.norm(np.array(gt_tip, np.float32) - np.array(pred_tip, np.float32)))
            if pck_mode == "image_diag":
                thr = float(pck_alpha) * float(math.hypot(w, h))
            elif pck_mode == "arrow_bbox_diag":
                bb = mask_bbox(gt_arrow)
                if bb is None:
                    thr = float(pck_alpha) * float(math.hypot(w, h))
                else:
                    x1, y1, x2, y2 = bb
                    thr = float(pck_alpha) * float(math.hypot(max(1, x2 - x1), max(1, y2 - y1)))
            else:
                thr = float(pck_alpha) * float(math.hypot(w, h))
            pck_pass = int(tip_err <= thr)
        else:
            tip_err = float("nan")
            pck_pass = 0

        per_image.append(
            PerImageMetrics(
                image_name=img_path.name,
                iou=iou,
                bf=bf,
                hd95=h95,
                tip_dist_gt=gt_dist,
                tip_dist_pred=pred_dist,
                dist_abs_error=dist_err,
                pck_pass=pck_pass,
                tip_error_px=tip_err,
                has_gt_belt=has_gt_belt,
                has_pred_belt=has_pred_belt,
                has_gt_arrow=has_gt_arrow,
                has_pred_arrow=has_pred_arrow,
                has_gt_tip=has_gt_tip,
                has_pred_tip=has_pred_tip,
                failure_reason=failure_reason,
            )
        )
        packs.append((img_path.name, img, gt_belt_pp, gt_arrow, pred_belt_pp))

    return per_image, packs


def summarize_model(model_name: str, rows: Sequence[PerImageMetrics]) -> Dict[str, object]:
    arr_iou = np.array([r.iou for r in rows], dtype=np.float32)
    arr_bf = np.array([r.bf for r in rows], dtype=np.float32)
    arr_hd95 = np.array([r.hd95 for r in rows], dtype=np.float32)
    arr_err = np.array([r.dist_abs_error for r in rows], dtype=np.float32)
    arr_tip = np.array([r.tip_error_px for r in rows], dtype=np.float32)
    arr_pck = np.array([r.pck_pass for r in rows], dtype=np.float32)
    n = max(len(rows), 1)
    n_valid_dist = int(np.isfinite(arr_err).sum())
    n_valid_tip = int(np.isfinite(arr_tip).sum())
    n_fail = int(sum(1 for r in rows if r.failure_reason))
    return {
        "model_name": model_name,
        "num_images": len(rows),
        "IoU_mean": float(np.nanmean(arr_iou)) if rows else float("nan"),
        "BF_mean": float(np.nanmean(arr_bf)) if rows else float("nan"),
        "HD95_mean": float(np.nanmean(arr_hd95)) if rows else float("nan"),
        "DistAbsErr_mean": float(np.nanmean(arr_err)) if n_valid_dist else float("nan"),
        "PCK": float(np.nansum(arr_pck) / n),
        "TipErr_mean_px": float(np.nanmean(arr_tip)) if n_valid_tip else float("nan"),
        "n_valid_dist": n_valid_dist,
        "n_valid_tip": n_valid_tip,
        "failure_rate": float(n_fail / n),
    }


def plot_A_visual_grid(
    out_path: Path,
    packs_ref: Sequence[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    packs_cmp: Optional[Sequence[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]],
    max_rows: int = 6,
) -> None:
    n = min(max_rows, len(packs_ref))
    if n == 0:
        return
    fig, axes = plt.subplots(n, 4, figsize=(14, 3 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)
    for i in range(n):
        name, img, gt_belt, gt_arrow, pred_ref = packs_ref[i]
        pred_cmp = packs_cmp[i][4] if (packs_cmp is not None and i < len(packs_cmp)) else pred_ref
        vis_gt = overlay_geom(img, gt_belt, gt_arrow)
        vis_cmp = overlay_geom(img, pred_cmp, np.zeros_like(pred_cmp))
        vis_ref = overlay_geom(img, pred_ref, np.zeros_like(pred_ref))
        imgs = [cv2.cvtColor(img, cv2.COLOR_BGR2RGB), cv2.cvtColor(vis_gt, cv2.COLOR_BGR2RGB), cv2.cvtColor(vis_cmp, cv2.COLOR_BGR2RGB), cv2.cvtColor(vis_ref, cv2.COLOR_BGR2RGB)]
        titles = ["Original", "GT + Geometry", "Baseline Pred", "Ours Pred"]
        for j in range(4):
            axes[i, j].imshow(imgs[j])
            axes[i, j].set_title(titles[j], fontsize=10)
            axes[i, j].axis("off")
        axes[i, 0].text(0.01, 0.03, name, color="yellow", fontsize=8, transform=axes[i, 0].transAxes, bbox=dict(fc="black", alpha=0.5, pad=2))
    plt.tight_layout()
    ensure_dir(out_path.parent)
    plt.savefig(str(out_path), dpi=200)
    plt.close(fig)


def plot_B_error_heatmap(out_path: Path, pack: Sequence[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]) -> None:
    if not pack:
        return
    acc = None
    target_hw: Optional[Tuple[int, int]] = None
    c = 0
    for _, _, gt_belt, _, pred_belt in pack:
        e = np.abs(gt_belt.astype(np.float32) - pred_belt.astype(np.float32))
        if target_hw is None:
            target_hw = (int(e.shape[0]), int(e.shape[1]))
        elif e.shape != target_hw:
            e = cv2.resize(e, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_LINEAR)
        if acc is None:
            acc = e
        else:
            acc += e
        c += 1
    if acc is None or c == 0:
        return
    hm = acc / c
    fig = plt.figure(figsize=(7, 4))
    plt.imshow(hm, cmap="hot")
    plt.colorbar()
    plt.title("B: Pixel Error Heatmap (|GT - Pred| mean)")
    plt.axis("off")
    ensure_dir(out_path.parent)
    plt.tight_layout()
    plt.savefig(str(out_path), dpi=220)
    plt.close(fig)


def plot_C_boxplot(out_path: Path, per_model_rows: Dict[str, List[PerImageMetrics]]) -> None:
    labels = list(per_model_rows.keys())
    if not labels:
        return
    # Journal-style labels: keep axis clean with A0~A4 only.
    display_labels: List[str] = []
    for name in labels:
        if name.startswith("A") and "_" in name:
            display_labels.append(name.split("_", 1)[0])
        else:
            display_labels.append(name)
    # Filter non-finite values before boxplot, otherwise matplotlib may render empty axes.
    bf_data = []
    hd_data = []
    for k in labels:
        bf = np.array([r.bf for r in per_model_rows[k]], dtype=np.float32)
        hd = np.array([r.hd95 for r in per_model_rows[k]], dtype=np.float32)
        bf = bf[np.isfinite(bf)]
        hd = hd[np.isfinite(hd)]
        if bf.size == 0:
            bf = np.array([np.nan], dtype=np.float32)
        if hd.size == 0:
            hd = np.array([np.nan], dtype=np.float32)
        bf_data.append(bf)
        hd_data.append(hd)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].boxplot(bf_data, tick_labels=display_labels, showfliers=False)
    axes[0].set_title("C1: Boundary F1 distribution")
    axes[0].set_ylabel("BF")
    axes[0].grid(alpha=0.25)
    axes[0].tick_params(axis="x", labelsize=10, rotation=0)

    axes[1].boxplot(hd_data, tick_labels=display_labels, showfliers=False)
    axes[1].set_title("C2: HD95 distribution")
    axes[1].set_ylabel("HD95 (px)")
    axes[1].grid(alpha=0.25)
    axes[1].tick_params(axis="x", labelsize=10, rotation=0)
    plt.tight_layout()
    ensure_dir(out_path.parent)
    plt.savefig(str(out_path), dpi=220)
    plt.close(fig)


def plot_D_scatter(out_path: Path, rows: Sequence[PerImageMetrics], title_suffix: str) -> None:
    if not rows:
        return
    x = np.array([r.iou for r in rows], dtype=np.float32)
    y = np.array([r.dist_abs_error for r in rows], dtype=np.float32)
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]
    if x.size < 2:
        return
    corr = float(np.corrcoef(x, y)[0, 1])
    fig = plt.figure(figsize=(6, 5))
    plt.scatter(x, y, s=16, alpha=0.7)
    k, b = np.polyfit(x, y, 1)
    xl = np.linspace(float(x.min()), float(x.max()), 100)
    yl = k * xl + b
    plt.plot(xl, yl, "r--", linewidth=1.2)
    plt.xlabel("Mask IoU")
    plt.ylabel("Distance Absolute Error (px)")
    plt.title(f"D: IoU vs Distance Error ({title_suffix})")
    plt.grid(alpha=0.25)
    plt.text(0.03, 0.95, f"Pearson r={corr:.3f}", transform=plt.gca().transAxes, va="top")
    plt.tight_layout()
    ensure_dir(out_path.parent)
    plt.savefig(str(out_path), dpi=220)
    plt.close(fig)


def parse_model_items(items: Sequence[str]) -> List[Tuple[str, Path]]:
    out: List[Tuple[str, Path]] = []
    for it in items:
        if "=" in it:
            name, path = it.split("=", 1)
            out.append((name.strip(), Path(path.strip())))
        else:
            p = Path(it.strip())
            out.append((p.stem, p))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Paper evaluation suite (paper-standard): BF/HD95/PCK + failure stats + plots A-D")
    ap.add_argument("--val-images", required=True, help="Validation images directory")
    ap.add_argument("--val-labels", required=True, help="Validation labels directory (YOLO-seg txt)")
    ap.add_argument("--models", nargs="+", required=True, help="Model items: name=path.pt")
    ap.add_argument("--out-dir", default="stability_out/paper_eval", help="Output directory")
    ap.add_argument("--belt-class", type=int, default=0)
    ap.add_argument("--arrow-classes", default="2,3,4,6")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--pck-alpha", type=float, default=0.1, help="PCK threshold factor (see --pck-mode).")
    ap.add_argument("--pck-mode", choices=["arrow_bbox_diag", "image_diag"], default="arrow_bbox_diag", help="PCK normalization reference.")
    ap.add_argument("--keep-largest-belt", action="store_true", help="Keep largest connected component for belt masks before metrics.")
    ap.add_argument("--morph-close-k", type=int, default=7, help="Morphological close kernel size (odd). Set 0 to disable.")
    ap.add_argument("--morph-close-iters", type=int, default=1, help="Morphological close iterations.")
    ap.add_argument("--min-component-area", type=int, default=2000, help="Min area for largest component (belt).")
    ap.add_argument("--max-images", type=int, default=0, help="0 means full val set")
    args = ap.parse_args()

    val_images = Path(args.val_images)
    val_labels = Path(args.val_labels)
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    image_paths = list_images(val_images)
    if args.max_images > 0:
        image_paths = image_paths[: args.max_images]
    if not image_paths:
        raise FileNotFoundError(f"No images found in {val_images}")

    arrow_classes = [int(x.strip()) for x in args.arrow_classes.split(",") if x.strip()]
    model_items = parse_model_items(args.models)

    per_model_rows: Dict[str, List[PerImageMetrics]] = {}
    per_model_packs: Dict[str, List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
    summary_rows: List[Dict[str, object]] = []

    for model_name, model_path in model_items:
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        rows, packs = evaluate_one_model(
            model_name=model_name,
            model_path=model_path,
            image_paths=image_paths,
            labels_dir=val_labels,
            belt_class=args.belt_class,
            arrow_classes=arrow_classes,
            conf=args.conf,
            pck_alpha=args.pck_alpha,
            pck_mode=args.pck_mode,
            keep_largest_belt=bool(args.keep_largest_belt),
            morph_close_k=int(args.morph_close_k),
            morph_close_iters=int(args.morph_close_iters),
            min_component_area=int(args.min_component_area),
        )
        per_model_rows[model_name] = rows
        per_model_packs[model_name] = packs
        summary_rows.append(summarize_model(model_name, rows))

        detail_csv = out_dir / f"per_image_{model_name}.csv"
        write_csv(
            detail_csv,
            [
                {
                    "image_name": r.image_name,
                    "IoU": r.iou,
                    "BF": r.bf,
                    "HD95": r.hd95,
                    "TipDistGT": r.tip_dist_gt,
                    "TipDistPred": r.tip_dist_pred,
                    "DistAbsErr": r.dist_abs_error,
                    "PCK_pass": r.pck_pass,
                    "TipErrPx": r.tip_error_px,
                    "has_gt_belt": r.has_gt_belt,
                    "has_pred_belt": r.has_pred_belt,
                    "has_gt_arrow": r.has_gt_arrow,
                    "has_pred_arrow": r.has_pred_arrow,
                    "has_gt_tip": r.has_gt_tip,
                    "has_pred_tip": r.has_pred_tip,
                    "failure_reason": r.failure_reason,
                }
                for r in rows
            ],
            [
                "image_name",
                "IoU",
                "BF",
                "HD95",
                "TipDistGT",
                "TipDistPred",
                "DistAbsErr",
                "PCK_pass",
                "TipErrPx",
                "has_gt_belt",
                "has_pred_belt",
                "has_gt_arrow",
                "has_pred_arrow",
                "has_gt_tip",
                "has_pred_tip",
                "failure_reason",
            ],
        )

    write_csv(
        out_dir / "ablation_summary.csv",
        summary_rows,
        [
            "model_name",
            "num_images",
            "IoU_mean",
            "BF_mean",
            "HD95_mean",
            "DistAbsErr_mean",
            "PCK",
            "TipErr_mean_px",
            "n_valid_dist",
            "n_valid_tip",
            "failure_rate",
        ],
    )

    if model_items:
        ours_name = model_items[-1][0]
        base_name = model_items[0][0]
        pack_ours = per_model_packs.get(ours_name, [])
        pack_base = per_model_packs.get(base_name, [])
        plot_A_visual_grid(out_dir / "fig_A_visual_comparison.png", pack_ours, pack_base, max_rows=6)
        plot_B_error_heatmap(out_dir / "fig_B_error_heatmap.png", pack_ours)
        plot_C_boxplot(out_dir / "fig_C_boundary_boxplot.png", per_model_rows)
        plot_D_scatter(out_dir / "fig_D_iou_vs_distance_error.png", per_model_rows.get(ours_name, []), title_suffix=ours_name)

    print(f"[paper_eval] done. results in: {out_dir.resolve()}")


if __name__ == "__main__":
    main()

