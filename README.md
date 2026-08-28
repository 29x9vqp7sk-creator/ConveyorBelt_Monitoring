# Geometric-Aware Instance Segmentation for Robust Industrial Monitoring of Conveyor Belt Deviation

Official implementation for the manuscript submitted to **Scientific Reports**.

This repository provides the training, evaluation, and deployment code for a geometric-aware instance-segmentation framework that monitors conveyor-belt deviation using dedicated arrow-shaped physical markers and an enhanced YOLOv8-Seg model deployed on the RK3588 edge platform.

## 1. Overview

The method integrates four components on top of YOLOv8-Seg:

1. **Multi-granularity boundary-aware loss** (Dice + morphological boundary loss).
2. **Arrow-tip offset regression branch** for refined keypoint localization.
3. **Category-adaptive dual-path prototype network** (shared + belt-specific prototypes).
4. **Task-oriented distance-aware loss** that embeds the pixel-domain distance error into training.

The model is quantized to INT8 and deployed on the Rockchip RK3588 NPU (≈26 FPS end-to-end on 1080p).

## 2. Repository structure

```text
.
├── README.md
├── requirements.txt                  # minimal dependencies
├── requirements_from_venv.txt        # full environment dump
├── DATASET.md                        # dataset description
├── PACKAGE_GUIDE_CN.md               # Chinese packaging guide
├── configs/
│   └── pro_case/
│       ├── data.yaml                 # 7-class dataset config
│       └── site_map.csv              # per-image site mapping (power plant / coal mine)
├── scripts/
│   ├── train_with_improvements.py    # main training entry
│   ├── paper_eval_suite.py           # paper-standard metrics (Table 4 / figures A-D)
│   ├── multi_seed_train.py           # 5-seed repeatability (Table 5)
│   ├── cross_site_validation.py      # leave-one-site-out evaluation
│   ├── fp32_vs_int8_compare.py       # FP32 vs INT8 geometric comparison
│   ├── int8_eval.py                  # self-contained ONNX/RKNN evaluator (numpy+cv2 only)
│   ├── rknn_seg_postprocess.py       # RKNN 13-output post-processing
│   ├── eval_rknn_seg.py              # RKNN-format segment evaluator
│   ├── retrain_A1_nobeltproto.py     # retrain A1 with use_belt_proto=False
│   ├── fix_loss_differentiability.py # optional STE patch (see §7)
│   ├── evaluate_distance_error.py    # distance error analysis
│   ├── evaluate_distance_error_fixed.py
│   ├── stability_tests.py            # micro-vibration stability
│   ├── bench_infer.py / bench_video_infer.py
│   └── export_yolov8_seg_rknn.py     # ONNX / RKNN export helpers
├── ultralytics/                      # MODIFIED ultralytics (see §4)
├── weights/                          # trained ablation models (A0-A4)
│   ├── A0_baseline_dist4_best.pt
│   ├── A1_boundary_best.pt           # retrained with use_belt_proto=False
│   ├── A2_boundary_tip_no_belt_proto_best.pt
│   ├── A3_boundary_tip_with_belt_proto_best.pt
│   └── A4_full_dist2_best.pt
├── results/
│   └── paper_eval_ablation_A0_A4_paperstd/
│       ├── ablation_summary.csv      # Table 4 numbers
│       └── fig_A ... fig_D.png
└── dataset_samples/                  # 2 representative samples
```

> Note: the `weights/` and `results/` files are also archived at Zenodo (DOI 10.5281/zenodo.19810651). The raw annotated dataset (445 images) is not public and is available on reasonable request (see `DATASET.md`).

## 3. Requirements

- Python 3.10+ (tested with 3.11)
- PyTorch ≥2.1 with CUDA (tested on RTX 4060)
- opencv-python, numpy, matplotlib, pyyaml, pandas

```bash
pip install -r requirements.txt
```

The repo ships a **modified** `ultralytics/`; use it instead of a stock install (`python` must import from this directory, e.g. run scripts from the repo root or set `PYTHONPATH=.`).

## 4. What is modified in `ultralytics/`

- `ultralytics/nn/modules/head.py`: `Segment` head gains a belt-specific prototype branch (`proto_belt`, 8 channels), mask-coefficient branch (`cv4_belt`), and an arrow-tip offset branch (`cv4_tip`, 2 outputs). Export modes (`format='rknn'`/`'onnx'`) prune the auxiliary branches for single-branch inference.
- `ultralytics/utils/loss.py`: `v8SegmentationLoss` adds the morphological boundary loss, the arrow-tip L1 offset loss, and the (non-differentiable) distance-aware loss. The distance loss is **vectorized** (`calculate_distance_loss`, with the legacy loop kept as `calculate_distance_loss_loop`).
- `ultralytics/cfg/__init__.py`: registers the custom training arguments (`belt_class_name`, `arrow_class_names`, `lambda_seg`, `lambda_dice`, `lambda_boundary`, `lambda_tip`, `lambda_dist`, `use_belt_proto`).

## 5. Dataset

- 445 annotated images (before augmentation), 7 classes: `belt, coal, tagb, tags, tagyel, roller, tagfm`.
- Split: 354 train / 91 val (approximate 8:2).
- Two sites: power plant and coal mine (see `configs/pro_case/site_map.csv`).
- Augmentation is applied online to the training set only.

See `DATASET.md` for the annotation format and access policy.

## 6. Training the ablation variants (A0–A4)

All variants use `epochs=150, imgsz=640, batch=8, optimizer=auto (AdamW), seed=0, deterministic=True`, pretrained `yolov8n-seg.pt`.

| Variant | Config | Key flags |
|---|---|---|
| A0 (Baseline) | native YOLOv8-Seg | `model=yolov8n-seg.pt` |
| A1 (+Boundary) | boundary loss, no belt proto | `lambda_boundary=0.3, lambda_tip=0.0, lambda_dist=0.0, use_belt_proto=False` |
| A2 (+Tip) | + tip branch | `lambda_tip=0.5, use_belt_proto=False` |
| A3 (+belt proto) | + belt-specific proto | `use_belt_proto=True` |
| A4 (Full) | + distance-aware loss | `lambda_dist=0.2` |

Example (A4, full model):

```bash
python scripts/train_with_improvements.py \
  --data configs/pro_case/data.yaml \
  --epochs 150 --imgsz 640 --batch 8 --device 0 \
  --name A4_full \
  --belt-class-name belt --arrow-class-names tagb,tags,tagyel,tagfm \
  --lambda-seg 1.0 --lambda-dice 0.5 --lambda-boundary 0.3 --lambda-tip 0.5 --lambda-dist 0.2 \
  --use-belt-proto
```

## 7. Evaluation (paper-standard metrics)

`paper_eval_suite.py` computes IoU, Boundary F1, HD95, DistAbsErr, TipErr, PCK, and the failure rate (Table 4), and exports figures A–D:

```bash
python scripts/paper_eval_suite.py \
  --val-images /path/to/images/val \
  --val-labels /path/to/labels/val \
  --models \
    "A0=weights/A0_baseline_dist4_best.pt" \
    "A1=weights/A1_boundary_best.pt" \
    "A2=weights/A2_boundary_tip_no_belt_proto_best.pt" \
    "A3=weights/A3_boundary_tip_with_belt_proto_best.pt" \
    "A4=weights/A4_full_dist2_best.pt" \
  --out-dir results/paper_eval \
  --belt-class 0 --arrow-classes 2,3,4,6 \
  --conf 0.25 --keep-largest-belt --morph-close-k 7 --morph-close-iters 1 \
  --min-component-area 2000 --pck-mode arrow_bbox_diag --pck-alpha 0.1
```

### Additional experiments

- **Five-seed repeatability** (Table 5):

```bash
python scripts/multi_seed_train.py --data configs/pro_case/data.yaml \
  --seeds 0,1,2,3,4 --epochs 150 --val-images /path/to/images/val \
  --val-labels /path/to/labels/val --out-dir runs/multi_seed
```

- **Cross-site leave-one-site-out** (Section 5.2):

```bash
python scripts/cross_site_validation.py \
  --images /path/to/all/images --labels /path/to/all/labels \
  --site-map configs/pro_case/site_map.csv \
  --data-template configs/pro_case/data.yaml \
  --epochs 150 --out-dir runs/cross_site
```

- **FP32 vs INT8 geometric comparison** (Section 4.2.3). `int8_eval.py` is self-contained (numpy + opencv only, no ultralytics):

```bash
# FP32 (onnxruntime)
python scripts/int8_eval.py --model A4_rknn-seg.onnx --mode onnx \
  --val-images /path/to/images/val --val-labels /path/to/labels/val --out fp32_eval

# INT8 (rknn-toolkit2 on Linux; empty target = x86 simulator, 'rk3588' = board)
python scripts/int8_eval.py --model A4_int8.rknn --mode rknn \
  --onnx A4_rknn-seg.onnx --dataset calibration_200.txt \
  --val-images /path/to/images/val --val-labels /path/to/labels/val --out int8_eval
```

## 8. Important implementation note (honesty about the losses)

In the released implementation, the **morphological boundary term** and the **distance-aware term** binarize the predicted mask with a hard threshold and are **not** equipped with a gradient estimator; they therefore act as non-differentiable auxiliary penalties (zero gradient). The genuinely differentiable supervision comes from the BCE/Dice terms and the arrow-tip L1 offset regression. `fix_loss_differentiability.py` is an *optional* patch that adds a straight-through estimator to the boundary binarization and corrects the ground-truth distance reference to the nearest belt boundary; applying it changes the training results and requires retraining all variants.

## 9. Deployment (RK3588)

- Export: `scripts/export_yolov8_seg_rknn.py` (ONNX, `format='rknn'`).
- Quantization: RKNN-Toolkit2, INT8, 200-image calibration set.
- Runtime: C++ (ARM64 Linux) producer-consumer pipeline (capture → NPU inference → NMS/mask/keypoint post-processing).

## 10. Citation

```bibtex
@article{li2026geometric,
  title={Geometric-Aware Instance Segmentation for Robust Industrial Monitoring of Conveyor Belt Deviation},
  author={Li, Junjie and Gu, Jijun and Gao, Lun and Zhao, Shanshan and Chen, Zhifeng and Guo, Tianjin},
  journal={Scientific Reports},
  year={2026}
}
```

## 11. License

The stock ultralytics code is AGPL-3.0; the custom modifications and scripts in this repository are provided for reproducibility of the accompanying manuscript.
