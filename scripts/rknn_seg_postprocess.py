# -*- coding: utf-8 -*-
"""
Self-contained post-processing for the RKNN-format YOLOv8-seg output (13 tensors).

RKNN export format (head.py format='rknn') emits per scale P3/P4/P5:
    bbox_i   (1, 64, H, W)  raw DFL logits (4 * reg_max, reg_max=16)
    cls_i    (1, 7,  H, W)  sigmoid class scores
    cls_sum  (1, 1,  H, W)  sum(sigmoid cls) clamped [0,1] (objectness)
    mc_i     (1, 32, H, W)  mask coefficients
plus one shared proto (1, 32, 160, 160).

This module decodes them into the standard (1, 4+nc+nm, 8400) prediction and reuses
ultralytics' non_max_suppression / process_mask, so FP32 (onnxruntime) and INT8 (rknn)
are evaluated identically.
"""
from __future__ import annotations

import numpy as np
import torch
import cv2
from ultralytics.utils.ops import non_max_suppression, process_mask

NC = 7
REG_MAX = 16
NM = 32
STRIDES = [8, 16, 32]
FEAT_SIZES = [(80, 80), (40, 40), (20, 20)]
INPUT_SIZE = (640, 640)


def _make_anchors():
    anchors, strides = [], []
    for stride, (h, w) in zip(STRIDES, FEAT_SIZES):
        sx = torch.arange(w, dtype=torch.float32) + 0.5
        sy = torch.arange(h, dtype=torch.float32) + 0.5
        sy, sx = torch.meshgrid(sy, sx, indexing="ij")
        anchors.append(torch.stack((sx, sy), -1).reshape(-1, 2))
        strides.append(torch.full((h * w, 1), stride, dtype=torch.float32))
    return torch.cat(anchors, 0), torch.cat(strides, 0)


def _letterbox(img, new_shape=INPUT_SIZE, color=(114, 114, 114)):
    """Letterbox resize (ultralytics-style). Returns (img_padded, ratio, (pad_w, pad_h))."""
    h, w = img.shape[:2]
    r = min(new_shape[0] / w, new_shape[1] / h)
    rw, rh = int(round(w * r)), int(round(h * r))
    dw = new_shape[0] - rw
    dh = new_shape[1] - rh
    dw, dh = dw / 2, dh / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_LINEAR)
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, r, (left, top)


def decode_rknn_outputs(outputs):
    """Return (preds, proto) with preds=(1, 43, 8400) decoded to pixel coords (letterbox 640 space)."""
    anchors, strides = _make_anchors()
    parts = []
    for i in range(3):
        bbox = torch.as_tensor(outputs[i * 4], dtype=torch.float32)      # (1,64,H,W)
        cls = torch.as_tensor(outputs[i * 4 + 1], dtype=torch.float32)   # (1,7,H,W) sigmoid
        mc = torch.as_tensor(outputs[i * 4 + 3], dtype=torch.float32)    # (1,32,H,W)
        b, c, h, w = bbox.shape
        dfl = bbox.view(b, 4, REG_MAX, h, w).softmax(2)
        arange = torch.arange(REG_MAX, dtype=torch.float32).view(1, 1, REG_MAX, 1, 1)
        dfl = (dfl * arange).sum(2)                                      # (1,4,h,w) = l,t,r,b
        lt = dfl[:, :2].reshape(1, 2, h * w)
        rb = dfl[:, 2:].reshape(1, 2, h * w)
        a = anchors[: h * w].t().unsqueeze(0)                            # (1,2,h*w)
        x1y1 = a - lt
        x2y2 = a + rb
        cxy = (x1y1 + x2y2) / 2
        wh = x2y2 - x1y1
        s = strides[: h * w].t().unsqueeze(0)                            # (1,1,h*w)
        dbox = torch.cat((cxy, wh), 1) * s                               # (1,4,h*w) pixel cxcywh
        cls_f = cls.reshape(1, NC, h * w)
        mc_f = mc.reshape(1, NM, h * w)
        parts.append(torch.cat((dbox, cls_f, mc_f), 1))                  # (1,43,h*w)
        anchors = anchors[h * w:]
        strides = strides[h * w:]
    preds = torch.cat(parts, 2)                                          # (1,43,8400)
    proto = torch.as_tensor(outputs[12], dtype=torch.float32)            # (1,32,160,160)
    return preds, proto


def predict_masks_rknn(run_fn, orig_bgr, conf=0.25, belt_class=0, arrow_classes=(2, 3, 4, 6)):
    """Full pipeline: letterbox -> run -> decode -> NMS -> mask -> scale back -> (belt, arrow) at orig res.

    run_fn(blob) -> list of 13 numpy arrays (the RKNN-format model outputs), where blob is
    the (1,3,640,640) float32 RGB image normalized to [0,1].
    """
    h0, w0 = orig_bgr.shape[:2]
    img_lb, r, (pad_w, pad_h) = _letterbox(orig_bgr)
    # model inputs are normalized [0,1] (the ONNX/RKNN preprocessing)
    blob = img_lb[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    outputs = run_fn(blob)
    preds, proto = decode_rknn_outputs(outputs)
    dets = non_max_suppression(preds, conf, 0.7, nc=NC)[0]

    belt = np.zeros((h0, w0), dtype=np.uint8)
    arrow = np.zeros((h0, w0), dtype=np.uint8)
    if dets is None or len(dets) == 0:
        return belt, arrow

    boxes = dets[:, :4]                              # xyxy in 640 letterbox space
    classes = dets[:, 5].long().cpu().numpy()
    masks_in = dets[:, 6:]                           # (n, 32)

    # mask decode at 640x640 (letterbox space)
    masks = process_mask(proto[0], masks_in, boxes, INPUT_SIZE, upsample=True)  # (n,640,640) bool

    # scale boxes and masks back to original image
    # remove padding and resize to original
    boxes_np = boxes.cpu().numpy()
    boxes_orig = boxes_np.copy()
    boxes_orig[:, [0, 2]] = (boxes_np[:, [0, 2]] - pad_w) / r
    boxes_orig[:, [1, 3]] = (boxes_np[:, [1, 3]] - pad_h) / r
    boxes_orig[:, [0, 2]] = boxes_orig[:, [0, 2]].clip(0, w0)
    boxes_orig[:, [1, 3]] = boxes_orig[:, [1, 3]].clip(0, h0)

    masks_np = masks.float().cpu().numpy()           # (n, 640, 640)
    arrow_set = set(int(x) for x in arrow_classes)
    rw, rh = int(round(w0 * r)), int(round(h0 * r))
    for i in range(masks_np.shape[0]):
        cls_id = int(classes[i])
        m = masks_np[i]
        # crop the letterbox padding region
        m = m[pad_h:pad_h + rh, pad_w:pad_w + rw]
        # resize back to original resolution
        m = cv2.resize(m.astype(np.float32), (w0, h0), interpolation=cv2.INTER_LINEAR) > 0.5
        if cls_id == int(belt_class):
            belt = np.maximum(belt, m.astype(np.uint8))
        elif cls_id in arrow_set:
            arrow = np.maximum(arrow, m.astype(np.uint8))
    return (belt > 0).astype(np.uint8), (arrow > 0).astype(np.uint8)
