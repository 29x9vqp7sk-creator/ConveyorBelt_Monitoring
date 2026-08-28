# -*- coding: utf-8 -*-
"""
Evaluate the deployed (pruned, RKNN-format) YOLOv8-seg model on the val set with the
paper-standard metrics, using a pluggable runner so the SAME post-processing is used for:

  --mode onnx : FP32 .onnx via onnxruntime   (runs on Windows/Linux)
  --mode rknn : INT8 .rknn via rknn-toolkit2 / rknnlite  (runs on Linux + RK3588)

The runner only has to map a (1,3,640,640) float32 RGB blob (normalized [0,1]) to the
13 RKNN-format output tensors. The rest (decode/NMS/mask/metrics) is shared, so the
FP32-vs-INT8 comparison is apples-to-apples.

Usage (FP32):
  python eval_rknn_seg.py --model A4_rknn-seg.onnx --mode onnx \
      --val-images D:/yolosegment/pro_case/images/val \
      --val-labels D:/yolosegment/pro_case/labels/val --out fp32_eval

Usage (INT8, on Linux/RK3588):
  python eval_rknn_seg.py --model A4_int8.rknn --mode rknn \
      --val-images /path/to/images/val --val-labels /path/to/labels/val --out int8_eval
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np

import paper_eval_suite as pes
from rknn_seg_postprocess import predict_masks_rknn


def build_run_fn(model_path: str, mode: str, rknn_target: str = ""):
    if mode == "onnx":
        import onnxruntime as ort
        sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        iname = sess.get_inputs()[0].name
        return lambda blob: sess.run(None, {iname: blob})
    if mode == "rknn":
        # rknn-toolkit2 (board / simulator) or rknnlite
        try:
            from rknn.api import RKNN
        except Exception:
            from rknnlite.api import RKNNLite as RKNN
        rknn = RKNN()
        if rknn.load_rknn(model_path) != 0:
            raise RuntimeError("failed to load rknn")
        # empty target => x86 simulator; on the board use --rknn-target rk3588
        kwargs = {"target": rknn_target} if rknn_target else {}
        if rknn.init_runtime(**kwargs) != 0:
            raise RuntimeError("failed to init rknn runtime (is the board connected / simulator available?)")
        def run(blob):
            outs = rknn.inference(inputs=[blob])
            if outs is None:
                raise RuntimeError("rknn inference returned None")
            return list(outs)
        return run
    raise ValueError(f"unknown mode: {mode}")


def evaluate(run_fn, val_images: Path, val_labels: Path, belt_class: int,
             arrow_classes, conf: float):
    arrow_set = set(int(x) for x in arrow_classes)
    rows = []
    for img_path in pes.list_images(val_images):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        label_path = val_labels / f"{img_path.stem}.txt"
        gt_items = pes.parse_seg_label_to_masks(label_path, (h, w))
        gt_belt = pes.merge_masks(gt_items, [belt_class])
        gt_arrow = pes.merge_masks(gt_items, arrow_set)
        pred_belt, pred_arrow = predict_masks_rknn(run_fn, img, conf=conf, belt_class=belt_class,
                                                   arrow_classes=arrow_set)

        gt_belt_pp = pes.postprocess_belt_mask(gt_belt, True, 7, 1, 2000)
        pred_belt_pp = pes.postprocess_belt_mask(pred_belt, True, 7, 1, 2000)

        iou = pes.iou_score(pred_belt_pp, gt_belt_pp)
        bf = pes.boundary_f1(pred_belt_pp, gt_belt_pp, tol_px=2)
        h95 = pes.hd95(pred_belt_pp, gt_belt_pp)

        gt_tip = pes.extract_tip(gt_arrow)
        pred_tip = pes.extract_tip(pred_arrow)
        gt_dist = pes.point_to_boundary_distance(gt_tip, gt_belt_pp) if gt_tip is not None else float("nan")
        pred_dist = pes.point_to_boundary_distance(pred_tip, pred_belt_pp) if pred_tip is not None else float("nan")
        dist_err = abs(pred_dist - gt_dist) if math.isfinite(gt_dist) and math.isfinite(pred_dist) else float("nan")
        tip_err = float(np.linalg.norm(np.array(gt_tip, np.float32) - np.array(pred_tip, np.float32))) \
            if (gt_tip is not None and pred_tip is not None) else float("nan")

        failure = not (gt_belt_pp.sum() > 0 and pred_belt_pp.sum() > 0 and gt_arrow.sum() > 0
                       and pred_arrow.sum() > 0 and gt_tip is not None and pred_tip is not None)
        rows.append({
            "image_name": img_path.name, "iou": iou, "bf": bf, "hd95": h95,
            "dist_abs_error": dist_err, "tip_error_px": tip_err, "failure": int(failure),
        })
    return rows


def summarize(rows):
    n = max(len(rows), 1)
    iou = np.nanmean([r["iou"] for r in rows])
    bf = np.nanmean([r["bf"] for r in rows])
    hd = np.nanmean([r["hd95"] for r in rows])
    dist = np.nanmean([r["dist_abs_error"] for r in rows])
    tip = np.nanmean([r["tip_error_px"] for r in rows])
    fail = sum(r["failure"] for r in rows) / n
    return {
        "num_images": len(rows), "IoU_mean": float(iou), "BF_mean": float(bf),
        "HD95_mean": float(hd), "DistAbsErr_mean": float(dist), "TipErr_mean_px": float(tip),
        "failure_rate": float(fail),
        "n_valid_dist": int(sum(1 for r in rows if math.isfinite(r["dist_abs_error"]))),
        "n_valid_tip": int(sum(1 for r in rows if math.isfinite(r["tip_error_px"]))),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=["onnx", "rknn"], default="onnx")
    ap.add_argument("--val-images", required=True)
    ap.add_argument("--val-labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--belt-class", type=int, default=0)
    ap.add_argument("--arrow-classes", default="2,3,4,6")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--rknn-target", default="", help="rknn runtime target (empty = simulator, 'rk3588' = board)")
    args = ap.parse_args()

    run_fn = build_run_fn(args.model, args.mode, args.rknn_target)
    arrow_cls = [int(x) for x in args.arrow_classes.split(",") if x.strip()]
    rows = evaluate(run_fn, Path(args.val_images), Path(args.val_labels), args.belt_class,
                    arrow_cls, args.conf)
    s = summarize(rows)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(s.keys()))
        w.writeheader()
        w.writerow(s)
    with open(out / "per_image.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("=== summary ===")
    for k, v in s.items():
        print(f"{k}: {v}")
    print(f"saved to {out.resolve()}")


if __name__ == "__main__":
    main()
