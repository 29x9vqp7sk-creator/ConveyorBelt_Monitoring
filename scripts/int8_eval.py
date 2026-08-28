# -*- coding: utf-8 -*-
"""
Self-contained FP32/INT8 segmentation evaluator for the deployed (pruned, RKNN-format)
YOLOv8-seg model. No ultralytics dependency — only numpy + opencv (+ onnxruntime for
--mode onnx, + rknn for --mode rknn).

The model outputs 13 tensors (see decode_outputs). FP32 and INT8 use the identical
post-processing, so the comparison is apples-to-apples.

Usage:
  # FP32 (any OS with onnxruntime)
  python int8_eval.py --model A4_rknn-seg.onnx --mode onnx \
      --val-images <images/val> --val-labels <labels/val> --out fp32_eval

  # INT8 (Linux + rknn-toolkit2; empty target = x86 simulator, 'rk3588' = board)
  python int8_eval.py --model A4_int8.rknn --mode rknn \
      --val-images <images/val> --val-labels <labels/val> --out int8_eval
"""
import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np

NC = 7
REG_MAX = 16
NM = 32
STRIDES = [8, 16, 32]
FEAT_SIZES = [(80, 80), (40, 40), (20, 20)]
INPUT = (640, 640)
CONF = 0.25
IOU = 0.7


# ---------------------------------------------------------------- letterbox
def letterbox(img, new_shape=INPUT, color=(114, 114, 114)):
    h, w = img.shape[:2]
    r = min(new_shape[0] / w, new_shape[1] / h)
    rw, rh = int(round(w * r)), int(round(h * r))
    dw, dh = (new_shape[0] - rw) / 2, (new_shape[1] - rh) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_LINEAR)
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, r, (left, top)


def _make_anchors():
    anchors, strides = [], []
    for stride, (h, w) in zip(STRIDES, FEAT_SIZES):
        sx = np.arange(w, dtype=np.float32) + 0.5
        sy = np.arange(h, dtype=np.float32) + 0.5
        sy, sx = np.meshgrid(sy, sx, indexing="ij")
        anchors.append(np.stack((sx, sy), -1).reshape(-1, 2))
        strides.append(np.full((h * w, 1), stride, dtype=np.float32))
    return np.concatenate(anchors, 0), np.concatenate(strides, 0)


# ---------------------------------------------------------------- decode
def decode_outputs(outputs):
    """13 RKNN tensors -> (boxes xyxy (8400,4), cls (8400,7) sigmoid, mc (8400,32), proto (32,160,160))."""
    anchors, strides = _make_anchors()
    boxes, cls_list, mc_list = [], [], []
    for i in range(3):
        bbox = np.asarray(outputs[i * 4], dtype=np.float32)      # (1,64,H,W)
        cls = np.asarray(outputs[i * 4 + 1], dtype=np.float32)   # (1,7,H,W)
        mc = np.asarray(outputs[i * 4 + 3], dtype=np.float32)    # (1,32,H,W)
        _, _, h, w = bbox.shape
        # DFL decode -> (l,t,r,b) in grid units
        dfl = bbox.reshape(1, 4, REG_MAX, h, w)
        dfl = np.exp(dfl - dfl.max(axis=2, keepdims=True))
        dfl = dfl / dfl.sum(axis=2, keepdims=True)
        arange = np.arange(REG_MAX, dtype=np.float32).reshape(1, 1, REG_MAX, 1, 1)
        dfl = (dfl * arange).sum(2)                              # (1,4,h,w)
        dfl = dfl.reshape(4, h * w)                              # (4, h*w) = l,t,r,b
        a = anchors[: h * w].T                                   # (2, h*w)
        s = strides[: h * w].T                                   # (1, h*w)
        l, t, r, b = dfl[0], dfl[1], dfl[2], dfl[3]
        x1 = (a[0] - l) * s[0]
        y1 = (a[1] - t) * s[0]
        x2 = (a[0] + r) * s[0]
        y2 = (a[1] + b) * s[0]
        boxes.append(np.stack((x1, y1, x2, y2), 1))              # (h*w, 4)
        cls_list.append(cls.reshape(NC, h * w).T)                # (h*w, 7)
        mc_list.append(mc.reshape(NM, h * w).T)                  # (h*w, 32)
        anchors = anchors[h * w:]
        strides = strides[h * w:]
    boxes = np.concatenate(boxes, 0)
    cls = np.concatenate(cls_list, 0)
    mc = np.concatenate(mc_list, 0)
    proto = np.asarray(outputs[12], dtype=np.float32)[0]         # (32,160,160)
    return boxes, cls, mc, proto


# ---------------------------------------------------------------- nms
def _box_iou(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a1 = (box[2] - box[0]) * (box[3] - box[1])
    a2 = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (a1 + a2 - inter + 1e-9)


def nms(boxes, scores, classes, conf=CONF, iou=IOU):
    orig = np.where(scores > conf)[0]
    if orig.size == 0:
        return (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32),
                np.zeros((0,), np.int64), np.zeros((0,), np.int64))
    boxes, scores, classes = boxes[orig], scores[orig], classes[orig]
    order = scores.argsort()[::-1]
    kept = []
    while order.size > 0:
        i = order[0]
        kept.append(i)
        if order.size == 1:
            break
        ious = _box_iou(boxes[i], boxes[order[1:]])
        order = order[1:][ious <= iou]
    kept = np.array(kept, dtype=np.int64)
    return boxes[kept], scores[kept], classes[kept], orig[kept]


# ---------------------------------------------------------------- mask decode
def decode_masks(mc, proto, boxes, r, pad_w, pad_h, orig_w, orig_h):
    """mc (n,32), proto (32,160,160), boxes (n,4) xyxy at 640 -> masks (n, orig_h, orig_w) bool.

    Matches ultralytics process_mask(upsample=True) + letterbox undo."""
    n = mc.shape[0]
    c, mh, mw = proto.shape
    masks = 1.0 / (1.0 + np.exp(-(mc @ proto.reshape(c, -1))))     # sigmoid (n, mh*mw)
    masks = masks.reshape(n, mh, mw)
    # downsample boxes to proto scale and zero out pixels outside each bbox
    db = boxes.copy()
    db[:, [0, 2]] *= mw / INPUT[0]
    db[:, [1, 3]] *= mh / INPUT[1]
    yy, xx = np.mgrid[0:mh, 0:mw]
    for i in range(n):
        x1, y1, x2, y2 = db[i]
        inside = (xx >= x1) & (xx < x2) & (yy >= y1) & (yy < y2)
        masks[i] = masks[i] * inside.astype(np.float32)
    # resize whole (n,160,160) -> (n,640,640)
    masks = np.stack([cv2.resize(m, INPUT, interpolation=cv2.INTER_LINEAR) for m in masks]) if n else np.zeros((0,) + INPUT, np.float32)
    # remove letterbox padding, resize to original, threshold
    rw = int(round(orig_w * r)); rh = int(round(orig_h * r))
    out = []
    for m in masks:
        m = m[pad_h:pad_h + rh, pad_w:pad_w + rw]
        m = cv2.resize(m, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        out.append(m > 0.5)
    return np.array(out)


def predict_masks(run_fn, orig_bgr, belt_class=0, arrow_classes=(2, 3, 4, 6), nhwc=False):
    h0, w0 = orig_bgr.shape[:2]
    img_lb, r, (pad_w, pad_h) = letterbox(orig_bgr)
    if nhwc:
        blob = img_lb[:, :, ::-1][None]  # (1, 640, 640, 3) RGB uint8 [0,255]
    else:
        blob = img_lb[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0  # (1,3,640,640) float [0,1]
    outputs = run_fn(blob)
    boxes, cls, mc, proto = decode_outputs(outputs)
    scores = cls.max(1)
    classes = cls.argmax(1)
    boxes, scores, classes, mc_idx = nms(boxes, scores, classes)
    if boxes.shape[0] == 0:
        return np.zeros((h0, w0), np.uint8), np.zeros((h0, w0), np.uint8)
    masks = decode_masks(mc[mc_idx], proto, boxes, r, pad_w, pad_h, w0, h0)
    belt = np.zeros((h0, w0), np.uint8)
    arrow = np.zeros((h0, w0), np.uint8)
    arrow_set = set(int(x) for x in arrow_classes)
    for i in range(boxes.shape[0]):
        cls_id = int(classes[i])
        m = masks[i].astype(np.uint8)
        if cls_id == int(belt_class):
            belt = np.maximum(belt, m)
        elif cls_id in arrow_set:
            arrow = np.maximum(arrow, m)
    return (belt > 0).astype(np.uint8), (arrow > 0).astype(np.uint8)


# ---------------------------------------------------------------- metrics
def parse_seg_label_to_masks(label_path, shape_hw):
    h, w = shape_hw
    out = []
    if not label_path.exists():
        return out
    for line in label_path.read_text(encoding="utf-8").splitlines():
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
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [pts.astype(np.int32).reshape(-1, 1, 2)], 1)
        out.append((cls_id, mask))
    return out


def merge_masks(class_masks, class_ids):
    merged = None
    id_set = {int(x) for x in class_ids}
    for cls_id, mask in class_masks:
        if cls_id not in id_set:
            continue
        merged = mask.copy().astype(np.uint8) if merged is None else np.maximum(merged, mask.astype(np.uint8))
    if merged is None:
        return np.zeros((class_masks[0][1].shape[0], class_masks[0][1].shape[1]), np.uint8) if class_masks else np.zeros((1, 1), np.uint8)
    return (merged > 0).astype(np.uint8)


def _morph_close(m, k=7, iters=1):
    kk = max(3, int(k) | 1)
    return cv2.morphologyEx((m > 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((kk, kk), np.uint8), iterations=int(iters))


def _largest_cc(m, min_area=50):
    m = (m > 0).astype(np.uint8)
    if m.sum() == 0:
        return m
    num, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if num <= 1:
        return m
    areas = stats[1:, cv2.CC_STAT_AREA]
    idx = int(np.argmax(areas)) + 1
    if stats[idx, cv2.CC_STAT_AREA] < min_area:
        return np.zeros_like(m)
    return (labels == idx).astype(np.uint8)


def postprocess_belt_mask(m, keep_largest=True, mk=7, mi=1, min_area=2000):
    m = (m > 0).astype(np.uint8)
    if mk > 0 and mi > 0:
        m = _morph_close(m, mk, mi)
    if keep_largest:
        m = _largest_cc(m, min_area)
    return (m > 0).astype(np.uint8)


def boundary_mask(m):
    if m.size == 0:
        return m
    er = cv2.erode(m, np.ones((3, 3), np.uint8), iterations=1)
    return ((m - er) > 0).astype(np.uint8)


def iou_score(a, b):
    inter = np.logical_and(a > 0, b > 0).sum()
    union = np.logical_or(a > 0, b > 0).sum()
    return float(inter / union) if union > 0 else 0.0


def boundary_f1(pred, gt, tol=2):
    pb, gb = boundary_mask(pred), boundary_mask(gt)
    if pb.sum() == 0 and gb.sum() == 0:
        return 1.0
    if pb.sum() == 0 or gb.sum() == 0:
        return 0.0
    gdt = cv2.distanceTransform((1 - gb).astype(np.uint8), cv2.DIST_L2, 3)
    pdt = cv2.distanceTransform((1 - pb).astype(np.uint8), cv2.DIST_L2, 3)
    p = float((gdt[pb > 0] <= tol).sum() / max(int(pb.sum()), 1))
    r = float((pdt[gb > 0] <= tol).sum() / max(int(gb.sum()), 1))
    return float(2 * p * r / (p + r + 1e-9))


def hd95(pred, gt):
    pb, gb = boundary_mask(pred), boundary_mask(gt)
    if pb.sum() == 0 or gb.sum() == 0:
        return float("nan")
    gdt = cv2.distanceTransform((1 - gb).astype(np.uint8), cv2.DIST_L2, 3)
    pdt = cv2.distanceTransform((1 - pb).astype(np.uint8), cv2.DIST_L2, 3)
    d = np.concatenate([gdt[pb > 0], pdt[gb > 0]])
    return float(np.percentile(d, 95)) if d.size else float("nan")


def extract_tip(mask):
    if mask.sum() == 0:
        return None
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    pts = c.reshape(-1, 2).astype(np.float32)
    if pts.shape[0] < 3:
        return None
    center = pts.mean(0)
    d = np.linalg.norm(pts - center[None, :], axis=1)
    i = int(np.argmax(d))
    return int(pts[i, 0]), int(pts[i, 1])


def point_to_boundary_distance(pt, belt_mask):
    bd = boundary_mask(belt_mask)
    ys, xs = np.where(bd > 0)
    if xs.size == 0:
        return float("nan")
    d = np.linalg.norm(np.stack([xs, ys], 1).astype(np.float32) - np.array(pt, np.float32), axis=1)
    return float(d.min())


# ---------------------------------------------------------------- runners
def build_run_fn(model, mode, rknn_target="", onnx=None, dataset=None):
    if mode == "onnx":
        import onnxruntime as ort
        sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
        iname = sess.get_inputs()[0].name
        return lambda blob: sess.run(None, {iname: blob})
    if mode == "rknn":
        from rknn.api import RKNN
        rknn = RKNN()
        if rknn_target:
            # board mode: load the pre-built .rknn and run on the board
            if rknn.load_rknn(model) != 0:
                raise RuntimeError("load_rknn failed")
            if rknn.init_runtime(target=rknn_target) != 0:
                raise RuntimeError("init_runtime failed (board)")
        else:
            # x86 simulator: must load_onnx + build (load_rknn is not supported on simulator)
            if not onnx or not dataset:
                raise RuntimeError("simulator mode needs --onnx and --dataset")
            rknn.config(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]],
                        target_platform='rk3588', quant_img_RGB2BGR=False)
            if rknn.load_onnx(onnx) != 0:
                raise RuntimeError("load_onnx failed")
            if rknn.build(do_quantization=True, dataset=dataset) != 0:
                raise RuntimeError("build failed")
            if rknn.init_runtime() != 0:
                raise RuntimeError("init_runtime failed (simulator)")
        def run(blob):
            outs = rknn.inference(inputs=[blob])
            return list(outs) if outs is not None else []
        return run
    raise ValueError(mode)


# ---------------------------------------------------------------- main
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
    ap.add_argument("--rknn-target", default="")
    ap.add_argument("--onnx", default="", help="ONNX path for simulator mode")
    ap.add_argument("--dataset", default="", help="calibration dataset txt for simulator mode")
    args = ap.parse_args()

    arrow_set = set(int(x) for x in args.arrow_classes.split(",") if x.strip())
    run_fn = build_run_fn(args.model, args.mode, args.rknn_target, args.onnx or None, args.dataset or None)
    val_dir = Path(args.val_images)
    lbl_dir = Path(args.val_labels)

    rows = []
    for p in sorted(val_dir.iterdir()):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
            continue
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt_items = parse_seg_label_to_masks(lbl_dir / (p.stem + ".txt"), (h, w))
        gt_belt = merge_masks(gt_items, [args.belt_class])
        gt_arrow = merge_masks(gt_items, arrow_set)
        pred_belt, pred_arrow = predict_masks(run_fn, img, args.belt_class, arrow_set, nhwc=(args.mode == "rknn"))

        gt_belt_pp = postprocess_belt_mask(gt_belt)
        pred_belt_pp = postprocess_belt_mask(pred_belt)
        iou = iou_score(pred_belt_pp, gt_belt_pp)
        bf = boundary_f1(pred_belt_pp, gt_belt_pp)
        h95 = hd95(pred_belt_pp, gt_belt_pp)
        gt_tip = extract_tip(gt_arrow)
        pred_tip = extract_tip(pred_arrow)
        gt_dist = point_to_boundary_distance(gt_tip, gt_belt_pp) if gt_tip is not None else float("nan")
        pred_dist = point_to_boundary_distance(pred_tip, pred_belt_pp) if pred_tip is not None else float("nan")
        dist_err = abs(pred_dist - gt_dist) if math.isfinite(gt_dist) and math.isfinite(pred_dist) else float("nan")
        tip_err = float(np.linalg.norm(np.array(gt_tip, np.float32) - np.array(pred_tip, np.float32))) if (gt_tip is not None and pred_tip is not None) else float("nan")
        failure = not (gt_belt_pp.sum() > 0 and pred_belt_pp.sum() > 0 and gt_arrow.sum() > 0 and pred_arrow.sum() > 0 and gt_tip is not None and pred_tip is not None)
        rows.append(dict(image_name=p.name, iou=iou, bf=bf, hd95=h95, dist_abs_error=dist_err, tip_error_px=tip_err, failure=int(failure)))

    n = max(len(rows), 1)
    summary = dict(
        num_images=len(rows),
        IoU_mean=float(np.nanmean([r["iou"] for r in rows])),
        BF_mean=float(np.nanmean([r["bf"] for r in rows])),
        HD95_mean=float(np.nanmean([r["hd95"] for r in rows])),
        DistAbsErr_mean=float(np.nanmean([r["dist_abs_error"] for r in rows])),
        TipErr_mean_px=float(np.nanmean([r["tip_error_px"] for r in rows])),
        failure_rate=float(sum(r["failure"] for r in rows) / n),
        n_valid_dist=int(sum(1 for r in rows if math.isfinite(r["dist_abs_error"]))),
        n_valid_tip=int(sum(1 for r in rows if math.isfinite(r["tip_error_px"]))),
    )
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary.keys())); w.writeheader(); w.writerow(summary)
    print("=== summary ===")
    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"saved to {out.resolve()}")


if __name__ == "__main__":
    main()
