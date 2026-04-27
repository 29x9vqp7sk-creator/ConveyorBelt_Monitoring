"""
Benchmark single-frame inference latency/FPS/CPU usage for ONNX and (optionally) RKNN models.

Windows typically supports ONNXRuntime; RKNN requires Rockchip runtime on Linux/target device.

Outputs a one-row CSV with:
  - mean/p50/p95 latency (ms)
  - FPS (1 / mean latency)
  - process CPU utilization (%): (process_cpu_time_delta / wall_time_delta) * 100
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _percentile_ms(values_s: Sequence[float], q: float) -> float:
    arr = np.asarray(values_s, dtype=np.float64)
    return float(np.percentile(arr * 1000.0, q))


def _mean_ms(values_s: Sequence[float]) -> float:
    return float(np.mean(np.asarray(values_s, dtype=np.float64)) * 1000.0)


def _ensure_parent(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)


def _proc_cpu_util_percent(proc: "psutil.Process", t_wall_s: float, cpu0: Any, cpu1: Any) -> float:
    # cpu_times() returns a namedtuple with user/system on most platforms.
    # Use robust attribute access to avoid platform-specific issues.
    def _get(t: Any, k: str) -> float:
        return float(getattr(t, k, 0.0) or 0.0)

    cpu_s = (_get(cpu1, "user") - _get(cpu0, "user")) + (_get(cpu1, "system") - _get(cpu0, "system"))
    if t_wall_s <= 0:
        return 0.0
    return float(cpu_s / t_wall_s * 100.0)


@dataclass
class BenchResult:
    backend: str
    model: str
    iters: int
    warmup: int
    input_shape: str
    mean_ms: float
    p50_ms: float
    p95_ms: float
    fps: float
    proc_cpu_percent: float

    def to_row(self) -> Dict[str, Any]:
        return {
            "backend": self.backend,
            "model": self.model,
            "iters": self.iters,
            "warmup": self.warmup,
            "input_shape": self.input_shape,
            "mean_ms": self.mean_ms,
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "fps": self.fps,
            "proc_cpu_percent": self.proc_cpu_percent,
        }


def bench_onnx(
    model_path: str,
    imgsz: int,
    iters: int,
    warmup: int,
    intra_threads: int,
    inter_threads: int,
    providers: Optional[List[str]] = None,
) -> BenchResult:
    import onnxruntime as ort
    import psutil

    so = ort.SessionOptions()
    if intra_threads and intra_threads > 0:
        so.intra_op_num_threads = int(intra_threads)
    if inter_threads and inter_threads > 0:
        so.inter_op_num_threads = int(inter_threads)
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    sess = ort.InferenceSession(model_path, sess_options=so, providers=providers or ["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    in_name = inp.name
    in_shape = list(inp.shape)
    in_type = inp.type

    # Resolve dynamic dims to imgsz
    # Typical YOLO ONNX input: [1, 3, H, W] or [1, H, W, 3]
    def _is_int_dim(x: Any) -> bool:
        try:
            return x is not None and int(x) > 0
        except Exception:
            return False

    resolved = []
    for i, d in enumerate(in_shape):
        if _is_int_dim(d):
            resolved.append(int(d))
        else:
            # dynamic: set batch=1, channels=3, spatial=imgsz
            if i == 0:
                resolved.append(1)
            elif i in (1, 3) and len(in_shape) == 4:
                # could be channels or width depending on layout
                resolved.append(3 if i == 1 and (len(in_shape) == 4) else imgsz)
            else:
                resolved.append(imgsz)
    if len(resolved) != 4:
        raise ValueError(f"Unsupported input rank for ONNX: shape={in_shape} (resolved={resolved})")

    # Determine layout
    # If second dim is 3 -> NCHW else if last dim is 3 -> NHWC; fallback to NCHW
    is_nchw = resolved[1] == 3
    is_nhwc = resolved[3] == 3
    if not is_nchw and not is_nhwc:
        is_nchw = True

    dtype = np.float16 if "float16" in in_type else np.float32
    if is_nchw:
        x = np.random.rand(resolved[0], 3, imgsz, imgsz).astype(dtype)
        input_shape_str = f"{resolved[0]}x3x{imgsz}x{imgsz} (NCHW)"
    else:
        x = np.random.rand(resolved[0], imgsz, imgsz, 3).astype(dtype)
        input_shape_str = f"{resolved[0]}x{imgsz}x{imgsz}x3 (NHWC)"

    # Warmup + timed runs
    for _ in range(warmup):
        sess.run(None, {in_name: x})

    proc = psutil.Process(os.getpid())
    cpu0 = proc.cpu_times()
    t0 = time.perf_counter()

    times: List[float] = []
    for _ in range(iters):
        ts = time.perf_counter()
        sess.run(None, {in_name: x})
        te = time.perf_counter()
        times.append(te - ts)

    t1 = time.perf_counter()
    cpu1 = proc.cpu_times()

    mean_ms = _mean_ms(times)
    p50 = _percentile_ms(times, 50)
    p95 = _percentile_ms(times, 95)
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
    cpu_util = _proc_cpu_util_percent(proc, t1 - t0, cpu0, cpu1)

    return BenchResult(
        backend="onnxruntime",
        model=os.path.abspath(model_path),
        iters=iters,
        warmup=warmup,
        input_shape=input_shape_str,
        mean_ms=mean_ms,
        p50_ms=p50,
        p95_ms=p95,
        fps=fps,
        proc_cpu_percent=cpu_util,
    )


def bench_rknn(
    model_path: str,
    imgsz: int,
    iters: int,
    warmup: int,
    input_layout: str,
    input_dtype: str,
) -> BenchResult:
    """
    RKNN benchmark on target device. Requires either:
      - rknnlite.api (commonly on device), or
      - rknn.api (toolkit/runtime)
    """
    import psutil

    rknn_obj = None
    backend = None
    try:
        from rknnlite.api import RKNNLite  # type: ignore

        rknn_obj = RKNNLite()
        backend = "rknnlite"
    except Exception:
        try:
            from rknn.api import RKNN  # type: ignore

            rknn_obj = RKNN()
            backend = "rknn"
        except Exception as e:
            raise RuntimeError(
                "RKNN runtime not found. Install RKNN runtime on Linux/target device, then re-run with --backend rknn.\n"
                "Tried imports: rknnlite.api, rknn.api."
            ) from e

    assert rknn_obj is not None and backend is not None

    ret = rknn_obj.load_rknn(model_path)
    if ret != 0:
        raise RuntimeError(f"load_rknn failed with code {ret}")

    # init runtime
    try:
        ret = rknn_obj.init_runtime()
    except TypeError:
        # some versions require target arg; leave default
        ret = rknn_obj.init_runtime()
    if ret != 0:
        raise RuntimeError(f"init_runtime failed with code {ret}")

    # Prepare random input
    layout = input_layout.upper()
    if layout not in {"NHWC", "NCHW"}:
        raise ValueError("--rknn-layout must be NHWC or NCHW")
    dt = input_dtype.lower()
    if dt not in {"uint8", "fp32", "float32"}:
        raise ValueError("--rknn-dtype must be uint8 or fp32")

    if dt == "uint8":
        dtype = np.uint8
        x = (np.random.rand(imgsz, imgsz, 3) * 255).astype(dtype)
    else:
        dtype = np.float32
        x = np.random.rand(imgsz, imgsz, 3).astype(dtype)

    if layout == "NCHW":
        x = np.transpose(x, (2, 0, 1))
        input_shape_str = f"3x{imgsz}x{imgsz} (NCHW, {dtype.__name__})"
    else:
        input_shape_str = f"{imgsz}x{imgsz}x3 (NHWC, {dtype.__name__})"

    # Warmup
    for _ in range(warmup):
        _ = rknn_obj.inference(inputs=[x])

    proc = psutil.Process(os.getpid())
    cpu0 = proc.cpu_times()
    t0 = time.perf_counter()

    times: List[float] = []
    for _ in range(iters):
        ts = time.perf_counter()
        _ = rknn_obj.inference(inputs=[x])
        te = time.perf_counter()
        times.append(te - ts)

    t1 = time.perf_counter()
    cpu1 = proc.cpu_times()
    mean_ms = _mean_ms(times)
    p50 = _percentile_ms(times, 50)
    p95 = _percentile_ms(times, 95)
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
    cpu_util = _proc_cpu_util_percent(proc, t1 - t0, cpu0, cpu1)

    # release
    try:
        rknn_obj.release()
    except Exception:
        pass

    return BenchResult(
        backend=backend,
        model=os.path.abspath(model_path),
        iters=iters,
        warmup=warmup,
        input_shape=input_shape_str,
        mean_ms=mean_ms,
        p50_ms=p50,
        p95_ms=p95,
        fps=fps,
        proc_cpu_percent=cpu_util,
    )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Path to model file (.onnx or .rknn).")
    p.add_argument("--backend", default="auto", choices=["auto", "onnx", "rknn"], help="Inference backend.")
    p.add_argument("--imgsz", type=int, default=640, help="Input image size for synthetic input.")
    p.add_argument("--iters", type=int, default=200, help="Timed iterations.")
    p.add_argument("--warmup", type=int, default=30, help="Warmup iterations (not timed).")
    p.add_argument("--intra-threads", type=int, default=0, help="ONNXRuntime intra_op threads (0=default).")
    p.add_argument("--inter-threads", type=int, default=0, help="ONNXRuntime inter_op threads (0=default).")
    p.add_argument("--csv-out", default="", help="Write one-row CSV results to this path.")
    # RKNN-specific
    p.add_argument("--rknn-layout", default="NHWC", help="RKNN input layout: NHWC or NCHW.")
    p.add_argument("--rknn-dtype", default="uint8", help="RKNN input dtype: uint8 or fp32.")
    args = p.parse_args()

    model_path = args.model
    if not os.path.exists(model_path):
        print(f"[bench] model not found: {model_path}", file=sys.stderr)
        return 2

    ext = os.path.splitext(model_path)[1].lower()
    backend = args.backend
    if backend == "auto":
        backend = "onnx" if ext == ".onnx" else "rknn" if ext == ".rknn" else "onnx"

    if backend == "onnx":
        res = bench_onnx(
            model_path=model_path,
            imgsz=args.imgsz,
            iters=args.iters,
            warmup=args.warmup,
            intra_threads=args.intra_threads,
            inter_threads=args.inter_threads,
        )
    else:
        res = bench_rknn(
            model_path=model_path,
            imgsz=args.imgsz,
            iters=args.iters,
            warmup=args.warmup,
            input_layout=args.rknn_layout,
            input_dtype=args.rknn_dtype,
        )

    row = res.to_row()
    print("[bench] result:", row)

    if args.csv_out:
        _ensure_parent(args.csv_out)
        with open(args.csv_out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            w.writeheader()
            w.writerow(row)
        print(f"[bench] saved csv: {args.csv_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

