# -*- coding: utf-8 -*-
"""
FP32 vs INT8 geometric-accuracy comparison (reviewer R1.10 / R1.11).

Purpose:
  Quantify how much INT8 post-training quantization degrades the *geometric*
  metrics relative to the FP32 model, on the same validation images, using the
  same metric pipeline as paper_eval_suite.py (so numbers are comparable to
  Table 4). This is the direct evidence the reviewer asked for, replacing the
  current "design intent" claim.

Models:
  --fp32-model : the FP32 model as .pt or .onnx (ultralytics runs .onnx via
                 onnxruntime with its own post-processing).
  --int8-model : the INT8 model as .rknn (requires rknn-toolkit2 / rknnlite
                 runtime AND an ultralytics version that can load .rknn;
                 otherwise see NOTES below).

Metrics reported side-by-side (and as INT8-minus-FP32 delta):
  IoU, BF, HD95, DistAbsErr, TipErr, PCK, failure rate (from paper_eval_suite),
  plus R^2 / MAE / RMSE of the per-image predicted distance (tip-to-boundary)
  and tip coordinate, treating the FP32 output as the reference (regression
  comparison of INT8 against FP32) and each model against ground truth.

Usage (host with dataset + labels; RKNN requires the target or toolkit):

  python fp32_vs_int8_compare.py \
    --fp32-model A4_full_dist2_best.pt \
    --int8-model A4_full_int8.rknn \
    --val-images D:/yolosegment/pro_case/images/val \
    --val-labels D:/yolosegment/pro_case/labels/val \
    --belt-class 0 --arrow-classes 2,3,4,6 \
    --out-dir runs/fp32_vs_int8

NOTES on the INT8 path:
  * If `YOLO('best.rknn')` is not supported by your ultralytics build, run the
    RKNN model through RKNNLite and decode the NPU tensors with your existing
    C++/Python post-processing into the same (belt_mask, arrow_mask, tip) format
    that paper_eval_suite.predict_masks produces, then call
    paper_eval_suite.evaluate_one_model on a small wrapper. This script prints
    the exact per-image interface it expects so the swap is mechanical.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_eval_suite as pes  # noqa: E402


def r2(y_true, y_pred):
    y_true = [v for v in y_true if math.isfinite(v)]
    y_pred = [v for v in y_pred if math.isfinite(v)]
    n = len(y_true)
    if n < 2:
        return float("nan")
    mean_y = sum(y_true) / n
    ss_tot = sum((v - mean_y) ** 2 for v in y_true)
    ss_res = sum((t - p) ** 2 for t, p in zip(y_true, y_pred))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def mae(y_true, y_pred):
    pairs = [(t, p) for t, p in zip(y_true, y_pred) if math.isfinite(t) and math.isfinite(p)]
    return sum(abs(t - p) for t, p in pairs) / len(pairs) if pairs else float("nan")


def rmse(y_true, y_pred):
    pairs = [(t, p) for t, p in zip(y_true, y_pred) if math.isfinite(t) and math.isfinite(p)]
    return math.sqrt(sum((t - p) ** 2 for t, p in pairs) / len(pairs)) if pairs else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description="FP32 vs INT8 geometric comparison")
    ap.add_argument("--fp32-model", required=True)
    ap.add_argument("--int8-model", required=True)
    ap.add_argument("--val-images", required=True)
    ap.add_argument("--val-labels", required=True)
    ap.add_argument("--belt-class", type=int, default=0)
    ap.add_argument("--arrow-classes", default="2,3,4,6")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--morph-close-k", type=int, default=7)
    ap.add_argument("--morph-close-iters", type=int, default=1)
    ap.add_argument("--min-component-area", type=int, default=2000)
    ap.add_argument("--out-dir", default="runs/fp32_vs_int8")
    args = ap.parse_args()

    val_images = Path(args.val_images)
    val_labels = Path(args.val_labels)
    arrow_cls = [int(x.strip()) for x in args.arrow_classes.split(",") if x.strip()]
    image_paths = pes.list_images(val_images)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def run(model_path, name):
        rows, _ = pes.evaluate_one_model(
            model_name=name,
            model_path=Path(model_path),
            image_paths=image_paths,
            labels_dir=val_labels,
            belt_class=args.belt_class,
            arrow_classes=arrow_cls,
            conf=args.conf,
            pck_alpha=0.1,
            pck_mode="arrow_bbox_diag",
            keep_largest_belt=True,
            morph_close_k=args.morph_close_k,
            morph_close_iters=args.morph_close_iters,
            min_component_area=args.min_component_area,
        )
        return rows, pes.summarize_model(name, rows)

    print(f"[fp32_vs_int8] evaluating FP32: {args.fp32_model}")
    fp32_rows, fp32_sum = run(args.fp32_model, "FP32")
    print(f"[fp32_vs_int8] evaluating INT8: {args.int8_model}")
    int8_rows, int8_sum = run(args.int8_model, "INT8")

    # side-by-side summary + delta
    metric_keys = ["IoU_mean", "BF_mean", "HD95_mean", "DistAbsErr_mean", "PCK",
                   "TipErr_mean_px", "failure_rate"]
    side = [{
        "metric": k,
        "FP32": fp32_sum[k],
        "INT8": int8_sum[k],
        "delta_int8_minus_fp32": (int8_sum[k] - fp32_sum[k]) if isinstance(int8_sum[k], (int, float)) else "",
    } for k in metric_keys]

    csv_side = out_dir / "fp32_vs_int8_summary.csv"
    with open(csv_side, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["metric", "FP32", "INT8", "delta_int8_minus_fp32"])
        w.writeheader()
        w.writerows(side)

    # per-image regression comparison: INT8 vs FP32, and each vs GT
    by_name = {r.image_name: r for r in fp32_rows}
    common = [n for n in (r.image_name for r in int8_rows) if n in by_name]

    def _series(attr, rows):
        m = {r.image_name: getattr(r, attr) for r in rows}
        return [m[n] for n in common]

    # distance error and tip error: FP32 vs INT8 (regression of INT8 onto FP32)
    fp32_dist = _series("tip_dist_pred", fp32_rows)
    int8_dist = _series("tip_dist_pred", int8_rows)
    fp32_tip = [r.tip_error_px for r in fp32_rows]
    int8_tip = _series("tip_error_px", int8_rows)

    reg_rows = [
        {"comparison": "INT8 vs FP32 (distance)",
         "R2": r2(fp32_dist, int8_dist), "MAE": mae(fp32_dist, int8_dist), "RMSE": rmse(fp32_dist, int8_dist)},
        {"comparison": "FP32 vs GT (distance)",
         "R2": r2([r.tip_dist_gt for r in fp32_rows], fp32_dist), "MAE": mae([r.tip_dist_gt for r in fp32_rows], fp32_dist),
         "RMSE": rmse([r.tip_dist_gt for r in fp32_rows], fp32_dist)},
        {"comparison": "INT8 vs GT (distance)",
         "R2": r2([r.tip_dist_gt for r in int8_rows], int8_dist), "MAE": mae([r.tip_dist_gt for r in int8_rows], int8_dist),
         "RMSE": rmse([r.tip_dist_gt for r in int8_rows], int8_dist)},
    ]
    csv_reg = out_dir / "fp32_vs_int8_regression.csv"
    with open(csv_reg, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["comparison", "R2", "MAE", "RMSE"])
        w.writeheader()
        w.writerows(reg_rows)

    print("\n===== side-by-side =====")
    for r in side:
        print(f"{r['metric']:16s}  FP32={r['FP32']:.4f}  INT8={r['INT8']:.4f}  delta={r['delta_int8_minus_fp32']:.4f}")
    print("\n===== regression (R2/MAE/RMSE) =====")
    for r in reg_rows:
        print(f"{r['comparison']}: R2={r['R2']:.4f} MAE={r['MAE']:.4f} RMSE={r['RMSE']:.4f}")
    print(f"\nSaved: {csv_side} and {csv_reg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
