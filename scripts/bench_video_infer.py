from __future__ import annotations

import argparse
import csv
import os
import time
from typing import Any, Dict, List

import cv2
import numpy as np
import psutil


def letterbox_bgr(img: np.ndarray, new_shape=(640, 640), color=(114, 114, 114)) -> np.ndarray:
    h, w = img.shape[:2]
    nh, nw = new_shape
    r = min(nh / h, nw / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw, dh = nw - new_unpad[0], nh - new_unpad[1]
    dw /= 2
    dh /= 2
    if (w, h) != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    return cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)


def preprocess_for_yolo(img_bgr: np.ndarray, imgsz: int) -> np.ndarray:
    x = letterbox_bgr(img_bgr, (imgsz, imgsz))
    x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB)
    x = x.astype(np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))[None, ...]
    return x


def cpu_percent_for_proc(proc: psutil.Process, wall_s: float, c0: Any, c1: Any) -> float:
    user = float(getattr(c1, "user", 0.0) - getattr(c0, "user", 0.0))
    system = float(getattr(c1, "system", 0.0) - getattr(c0, "system", 0.0))
    cpu_s = user + system
    return 0.0 if wall_s <= 0 else cpu_s / wall_s * 100.0


def bench_onnx_video(args) -> Dict[str, Any]:
    import onnxruntime as ort

    so = ort.SessionOptions()
    if args.intra_threads > 0:
        so.intra_op_num_threads = args.intra_threads
    if args.inter_threads > 0:
        so.inter_op_num_threads = args.inter_threads
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(args.model, sess_options=so, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    infer_times: List[float] = []
    e2e_times: List[float] = []
    proc = psutil.Process(os.getpid())
    c0 = proc.cpu_times()
    wall0 = time.perf_counter()

    idx = 0
    while True:
        if args.max_frames > 0 and idx >= args.max_frames:
            break
        t0 = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            break
        x = preprocess_for_yolo(frame, args.imgsz)
        t1 = time.perf_counter()
        sess.run(None, {input_name: x})
        t2 = time.perf_counter()

        if idx >= args.warmup_frames:
            infer_times.append(t2 - t1)
            e2e_times.append(t2 - t0)
        idx += 1

    wall1 = time.perf_counter()
    c1 = proc.cpu_times()
    cap.release()

    infer_ms = np.array(infer_times, dtype=np.float64) * 1000.0
    e2e_ms = np.array(e2e_times, dtype=np.float64) * 1000.0
    infer_mean = float(infer_ms.mean()) if len(infer_ms) else 0.0
    e2e_mean = float(e2e_ms.mean()) if len(e2e_ms) else 0.0

    return {
        "backend": "onnxruntime",
        "model": os.path.abspath(args.model),
        "video": os.path.abspath(args.video),
        "video_resolution": f"{video_w}x{video_h}",
        "video_total_frames": total_frames,
        "tested_frames": int(len(infer_times)),
        "warmup_frames": int(args.warmup_frames),
        "imgsz": int(args.imgsz),
        "infer_mean_ms": infer_mean,
        "infer_fps": (1000.0 / infer_mean) if infer_mean > 0 else 0.0,
        "e2e_mean_ms": e2e_mean,
        "e2e_fps": (1000.0 / e2e_mean) if e2e_mean > 0 else 0.0,
        "proc_cpu_percent": cpu_percent_for_proc(proc, wall1 - wall0, c0, c1),
    }


def bench_rknn_video(args) -> Dict[str, Any]:
    try:
        from rknnlite.api import RKNNLite  # type: ignore
        rknn = RKNNLite()
        backend = "rknnlite"
    except Exception:
        from rknn.api import RKNN  # type: ignore
        rknn = RKNN()
        backend = "rknn"

    ret = rknn.load_rknn(args.model)
    if ret != 0:
        raise RuntimeError(f"load_rknn failed: {ret}")
    ret = rknn.init_runtime()
    if ret != 0:
        raise RuntimeError(f"init_runtime failed: {ret}")

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    infer_times: List[float] = []
    e2e_times: List[float] = []
    proc = psutil.Process(os.getpid())
    c0 = proc.cpu_times()
    wall0 = time.perf_counter()

    idx = 0
    while True:
        if args.max_frames > 0 and idx >= args.max_frames:
            break
        t0 = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            break
        x = letterbox_bgr(frame, (args.imgsz, args.imgsz))
        x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB)
        if args.rknn_dtype == "uint8":
            x = x.astype(np.uint8)
        else:
            x = (x.astype(np.float32) / 255.0).astype(np.float32)
        if args.rknn_layout.upper() == "NCHW":
            x = np.transpose(x, (2, 0, 1))
        t1 = time.perf_counter()
        rknn.inference(inputs=[x])
        t2 = time.perf_counter()

        if idx >= args.warmup_frames:
            infer_times.append(t2 - t1)
            e2e_times.append(t2 - t0)
        idx += 1

    wall1 = time.perf_counter()
    c1 = proc.cpu_times()
    cap.release()
    try:
        rknn.release()
    except Exception:
        pass

    infer_ms = np.array(infer_times, dtype=np.float64) * 1000.0
    e2e_ms = np.array(e2e_times, dtype=np.float64) * 1000.0
    infer_mean = float(infer_ms.mean()) if len(infer_ms) else 0.0
    e2e_mean = float(e2e_ms.mean()) if len(e2e_ms) else 0.0

    return {
        "backend": backend,
        "model": os.path.abspath(args.model),
        "video": os.path.abspath(args.video),
        "video_resolution": f"{video_w}x{video_h}",
        "video_total_frames": total_frames,
        "tested_frames": int(len(infer_times)),
        "warmup_frames": int(args.warmup_frames),
        "imgsz": int(args.imgsz),
        "infer_mean_ms": infer_mean,
        "infer_fps": (1000.0 / infer_mean) if infer_mean > 0 else 0.0,
        "e2e_mean_ms": e2e_mean,
        "e2e_fps": (1000.0 / e2e_mean) if e2e_mean > 0 else 0.0,
        "proc_cpu_percent": cpu_percent_for_proc(proc, wall1 - wall0, c0, c1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--backend", choices=["onnx", "rknn"], required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--warmup-frames", type=int, default=30)
    ap.add_argument("--max-frames", type=int, default=600, help="0 means full video.")
    ap.add_argument("--csv-out", required=True)
    ap.add_argument("--intra-threads", type=int, default=0)
    ap.add_argument("--inter-threads", type=int, default=0)
    ap.add_argument("--rknn-layout", default="NHWC", choices=["NHWC", "NCHW"])
    ap.add_argument("--rknn-dtype", default="uint8", choices=["uint8", "fp32"])
    args = ap.parse_args()

    if args.backend == "onnx":
        row = bench_onnx_video(args)
    else:
        row = bench_rknn_video(args)

    os.makedirs(os.path.dirname(os.path.abspath(args.csv_out)), exist_ok=True)
    with open(args.csv_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        w.writeheader()
        w.writerow(row)

    print("[bench_video] result:", row)
    print(f"[bench_video] saved: {args.csv_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

