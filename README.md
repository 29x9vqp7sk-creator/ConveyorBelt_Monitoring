# Geometric-Aware Instance Segmentation for Conveyor Belt Deviation Monitoring

Official implementation for the paper:
**Geometric-Aware Instance Segmentation for Robust Industrial Monitoring of Conveyor Belt Deviation**

This repository contains training, evaluation, ablation, and visualization scripts for conveyor belt deviation monitoring based on an improved YOLOv8-seg framework.

## 1. What is included

- Improved segmentation training pipeline (boundary-aware, tip branch, belt-specific proto, distance-aware loss)
- Ablation evaluation script for paper tables/figures
- Distance/error analysis and stability analysis scripts
- Export and deployment helper scripts (ONNX / RKNN)

## 2. Recommended repository structure

```text
yolosegment/
├── README.md
├── paper_eval_suite.py
├── train_with_improvements.py
├── stability_tests.py
├── evaluate_distance_error.py
├── evaluate_distance_error_fixed.py
├── bench_infer.py
├── bench_video_infer.py
├── convert_*.py
├── export_yolov8_seg_rknn.py
├── pro_case/
│   ├── data.yaml
│   ├── images/
│   └── labels/
├── ultralytics/                      # modified ultralytics codebase used by this project
└── stability_out/                    # generated evaluation outputs (optional to include)
```

## 3. Environment

- OS: Windows 10/11
- Python: 3.10+
- PyTorch: CUDA-enabled build (tested with RTX 4060)

Install dependencies:

```bash
pip install -r requirements_from_venv.txt
```

If you prefer a minimal install:

```bash
pip install ultralytics opencv-python numpy pandas matplotlib pyyaml
```

## 4. Dataset

Current experiments are configured with:

- `pro_case/data.yaml`
- validation images: `pro_case/images/val`
- validation labels: `pro_case/labels/val`

> Note: If your dataset is private, do not upload raw data to GitHub.
> Provide a data format description and optionally a download request/contact process.

## 5. Training

Example (A1 boundary ablation):

```powershell
& "d:\yolosegment\yolov8seg1-env\Scripts\python.exe" -c "from ultralytics import YOLO;
m=YOLO('cfg/models/v8/yolov8-seg.yaml');
m.load('yolov8n-seg.pt');
m.train(
data=r'D:/yolosegment/pro_case/data.yaml',
epochs=150, imgsz=640, batch=8, device=0,
workers=8, cache=True, amp=True,
name='abl_A1_boundary',
belt_class_name='belt', arrow_class_names=['tagb','tags','tagyel','tagfm'],
lambda_seg=1.0, lambda_dice=0.5, lambda_boundary=0.3, lambda_tip=0.0, lambda_dist=0.0,
use_belt_proto=False
)"
```

## 6. Ablation evaluation (paper-standard)

Run one-shot A0/A1/A2/A3/A4 evaluation and export table/figures:

```powershell
& "d:\yolosegment\yolov8seg1-env\Scripts\python.exe" "d:\yolosegment\paper_eval_suite.py" `
  --val-images "d:\yolosegment\pro_case\images\val" `
  --val-labels "d:\yolosegment\pro_case\labels\val" `
  --models `
    "A0_baseline_dist4=d:\yolosegment\runs\segment\yolov8_seg_improved_dice_boundary_tip_dist4\weights\best.pt" `
    "A1_boundary=d:\yolosegment\runs\segment\abl_A1_boundary_fast\weights\best.pt" `
    "A2_boundary_tip_no_belt_proto=d:\yolosegment\runs\segment\abl_A2_boundary_tip2\weights\best.pt" `
    "A3_boundary_tip_with_belt_proto=d:\yolosegment\runs\segment\abl_A3_boundary_tip_proto\weights\best.pt" `
    "A4_full_dist2=d:\yolosegment\runs\segment\yolov8_seg_improved_dice_boundary_tip_dist2\weights\best.pt" `
  --out-dir "d:\yolosegment\stability_out\paper_eval_ablation_A0_A4_paperstd" `
  --belt-class 0 `
  --arrow-classes "2,3,4,6" `
  --conf 0.25 `
  --keep-largest-belt `
  --morph-close-k 7 `
  --morph-close-iters 1 `
  --min-component-area 2000 `
  --pck-mode arrow_bbox_diag `
  --pck-alpha 0.1
```

Main output table:

- `stability_out/paper_eval_ablation_A0_A4_paperstd/ablation_summary.csv`

## 7. Reproducibility notes

- Randomness and hardware can cause small metric fluctuations.
- Ensure the same:
  - dataset split
  - model weights
  - ultralytics code version (this repo contains local modifications)
  - evaluation parameters in `paper_eval_suite.py`

## 8. What to upload to GitHub

Upload:

- core scripts (`paper_eval_suite.py`, `train_with_improvements.py`, evaluation scripts)
- config/data yaml files (`pro_case/data.yaml`, model cfg)
- modified `ultralytics/` code (if required to reproduce your method)
- a small `demo/` with a few visualization images
- optional: final ablation outputs (`ablation_summary.csv`, key figures)

Do NOT upload:

- virtual environments (`yolov8seg1-env/`)
- large binaries (`*.pt`, `*.onnx`, `*.rknn`, zip/rar)
- huge raw videos and private datasets (unless you have permission)
- temporary outputs (`runs/`, most of `stability_out/`)

## 9. Citation

If you use this code, please cite:

```bibtex
@article{your_paper_2026,
  title={Geometric-Aware Instance Segmentation for Robust Industrial Monitoring of Conveyor Belt Deviation},
  author={...},
  journal={The Visual Computer},
  year={2026}
}
```

