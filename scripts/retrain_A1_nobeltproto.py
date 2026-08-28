# -*- coding: utf-8 -*-
"""
Retrain A1 (boundary-aware loss only) with use_belt_proto=False.

Purpose:
  The original A1 run (`abl_A1_boundary_fast`) did NOT specify `use_belt_proto`, so the
  modified ultralytics defaulted it to True — i.e. A1 actually trained with the belt-specific
  prototype branch active, which makes the ablation chain A0->A1->A2->A3 non-incremental.
  This script retrains A1 with `use_belt_proto=False` (everything else identical to the original
  A1 config), so the chain becomes:
    A0 (native YOLOv8n-Seg)
    A1 (+ boundary loss, no belt proto)
    A2 (+ tip branch, no belt proto)
    A3 (+ tip + belt proto)
    A4 (+ distance-aware loss)

Config replicated from runs/segment/abl_A1_boundary_fast/args.yaml:
  model=cfg/models/v8/yolov8-seg.yaml, pretrained=yolov8n-seg.pt, epochs=150, batch=8,
  imgsz=640, cache=True, seed=0, deterministic=True, close_mosaic=10, amp=True,
  lambda_seg=1.0, lambda_dice=0.5, lambda_boundary=0.3, lambda_tip=0.0, lambda_dist=0.0,
  belt_class_name=belt, arrow_class_names=[tagb,tags,tagyel,tagfm], and use_belt_proto=False.

NOTE: workers is set to 0 (vs the original 8) only to avoid Windows DataLoader
multiprocessing issues; cache=True already preloads the data, and workers does not affect results.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO  # noqa: E402


def main() -> int:
    model = YOLO("cfg/models/v8/yolov8-seg.yaml")
    model.load("D:/yolosegment/yolov8n-seg.pt")
    model.train(
        data="D:/yolosegment/pro_case/data.yaml",
        epochs=150,
        imgsz=640,
        batch=8,
        device=0,
        workers=0,
        cache=True,
        seed=0,
        deterministic=True,
        close_mosaic=10,
        amp=True,
        name="abl_A1_boundary_nobeltproto",
        project="D:/yolosegment/runs/segment",
        exist_ok=True,
        belt_class_name="belt",
        arrow_class_names=["tagb", "tags", "tagyel", "tagfm"],
        lambda_seg=1.0,
        lambda_dice=0.5,
        lambda_boundary=0.3,
        lambda_tip=0.0,
        lambda_dist=0.0,
        use_belt_proto=False,  # <-- the fix for a clean ablation chain
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
