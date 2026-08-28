# -*- coding: utf-8 -*-
"""
Multi-seed repeated training + evaluation for the improved YOLOv8-seg model.

Purpose (reviewer R1.2 / R1.7):
  Report means +/- std (and 95% CI) of the evaluation metrics over N independent
  training runs (different random seeds) instead of a single run. This directly
  addresses the reviewer request for repeated trials and statistical reporting.

What it does:
  1. For each seed in --seeds, trains the *full* model (A4 config: Dice + Boundary
     + arrow-tip offset regression + belt-specific proto + distance-aware loss)
     using the modified ultralytics in this repo (same code path as
     train_with_improvements.py), writing each run to its own directory.
  2. After all seeds finish, evaluates each seed's best.pt with the SAME metric
     pipeline as paper_eval_suite.py (imported, so numbers are comparable to
     Table 4), then aggregates mean / std / 95% CI across seeds.

Usage (run on the machine that has the dataset + CUDA + this repo's ultralytics):

  python multi_seed_train.py \
    --data D:/yolosegment/pro_case/data.yaml \
    --seeds 0,1,2,3,4 \
    --epochs 200 --imgsz 640 --batch 8 --device 0 \
    --val-images D:/yolosegment/pro_case/images/val \
    --val-labels D:/yolosegment/pro_case/labels/val \
    --out-dir runs/multi_seed \
    --arrow-classes 2,3,4,6 --belt-class 0

NOTE: --seeds is comma-separated. Use >=3 seeds for a credible mean +/- std.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

# Make the local (modified) ultralytics importable, as in train_with_improvements.py.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO  # noqa: E402


def parse_seeds(s: str):
    return [int(x.strip()) for x in s.split(",") if x.strip() != ""]


def train_one_seed(args, seed: int) -> Path:
    """Train the full model for a single seed; return the path to best.pt."""
    run_name = f"{args.name}_seed{seed}"
    model = YOLO("cfg/models/v8/yolov8-seg.yaml")
    model.load(args.pretrained)

    train_args = {
        "data": args.data,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "workers": args.workers,
        "name": run_name,
        "seed": seed,
        "deterministic": args.deterministic,
        "project": args.out_dir,
        "exist_ok": True,
        # custom losses / modules (same as train_with_improvements.py A4 config)
        "belt_class_name": args.belt_class_name,
        "arrow_class_names": args.arrow_class_names,
        "lambda_seg": args.lambda_seg,
        "lambda_dice": args.lambda_dice,
        "lambda_boundary": args.lambda_boundary,
        "lambda_tip": args.lambda_tip,
        "lambda_dist": args.lambda_dist,
        "use_belt_proto": True,
    }
    model.train(**train_args)

    best = Path(args.out_dir) / run_name / "weights" / "best.pt"
    if not best.exists():
        # ultralytics may nest under project/name
        alt = Path(args.out_dir) / run_name / "best.pt"
        best = best if best.exists() else alt
    if not best.exists():
        raise FileNotFoundError(f"best.pt not found for seed {seed} under {args.out_dir}/{run_name}")
    return best


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-seed repeated training + evaluation")
    ap.add_argument("--data", required=True)
    ap.add_argument("--pretrained", default="yolov8n-seg.pt")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--name", default="multi_seed_full")
    ap.add_argument("--out-dir", default="runs/multi_seed")

    # class / loss config (A4 full model)
    ap.add_argument("--belt-class-name", default="belt")
    ap.add_argument("--arrow-class-names", default="tagb,tags,tagyel,tagfm")
    ap.add_argument("--lambda-seg", type=float, default=1.0)
    ap.add_argument("--lambda-dice", type=float, default=0.5)
    ap.add_argument("--lambda-boundary", type=float, default=0.3)
    ap.add_argument("--lambda-tip", type=float, default=0.5)
    ap.add_argument("--lambda-dist", type=float, default=0.2)

    # evaluation args (forwarded to paper_eval_suite)
    ap.add_argument("--val-images", required=True)
    ap.add_argument("--val-labels", required=True)
    ap.add_argument("--belt-class", type=int, default=0)
    ap.add_argument("--arrow-classes", default="2,3,4,6")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--keep-largest-belt", action="store_true", default=True)
    ap.add_argument("--morph-close-k", type=int, default=7)
    ap.add_argument("--morph-close-iters", type=int, default=1)
    ap.add_argument("--min-component-area", type=int, default=2000)
    ap.add_argument("--pck-mode", default="arrow_bbox_diag")
    ap.add_argument("--pck-alpha", type=float, default=0.1)
    args = ap.parse_args()

    args.arrow_class_names = [x.strip() for x in args.arrow_class_names.split(",") if x.strip()]
    seeds = parse_seeds(args.seeds)
    if len(seeds) < 2:
        print("[multi_seed] warning: at least 3 seeds are recommended for a meaningful mean +/- std.")

    # ---- import the metric pipeline (same source of truth as paper_eval_suite) ----
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import paper_eval_suite as pes  # noqa: E402

    best_paths = []
    for seed in seeds:
        print(f"\n===== training seed {seed} =====")
        best_paths.append(train_one_seed(args, seed))

    # ---- evaluate every seed on the shared val set ----
    val_images = Path(args.val_images)
    val_labels = Path(args.val_labels)
    image_paths = pes.list_images(val_images)
    arrow_cls = [int(x.strip()) for x in args.arrow_classes.split(",") if x.strip()]

    seed_rows = []
    for seed, best in zip(seeds, best_paths):
        rows, _ = pes.evaluate_one_model(
            model_name=f"seed{seed}",
            model_path=best,
            image_paths=image_paths,
            labels_dir=val_labels,
            belt_class=args.belt_class,
            arrow_classes=arrow_cls,
            conf=args.conf,
            pck_alpha=args.pck_alpha,
            pck_mode=args.pck_mode,
            keep_largest_belt=args.keep_largest_belt,
            morph_close_k=args.morph_close_k,
            morph_close_iters=args.morph_close_iters,
            min_component_area=args.min_component_area,
        )
        s = pes.summarize_model(f"seed{seed}", rows)
        s["seed"] = seed
        seed_rows.append(s)

    fieldnames = ["seed"] + [k for k in seed_rows[0].keys() if k != "seed"]
    out_csv = Path(args.out_dir) / "multi_seed_per_seed.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in seed_rows:
            w.writerow({k: r.get(k) for k in fieldnames})

    # ---- aggregate mean / std / 95% CI across seeds ----
    agg = {}
    metric_keys = [k for k in seed_rows[0].keys() if k != "seed" and isinstance(seed_rows[0][k], (int, float))]
    for k in metric_keys:
        vals = [r[k] for r in seed_rows if isinstance(r[k], (int, float))]
        n = len(vals)
        mean = sum(vals) / n if n else float("nan")
        var = sum((v - mean) ** 2 for v in vals) / (n - 1) if n > 1 else 0.0
        std = math.sqrt(var)
        ci = 1.96 * std / math.sqrt(n) if n > 0 else float("nan")
        agg[k] = (mean, std, ci)

    agg_rows = [{
        "metric": k,
        "mean": agg[k][0],
        "std": agg[k][1],
        "ci95": agg[k][2],
        "n_seeds": len(seeds),
    } for k in metric_keys]

    agg_csv = Path(args.out_dir) / "multi_seed_aggregated.csv"
    with open(agg_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["metric", "mean", "std", "ci95", "n_seeds"])
        w.writeheader()
        w.writerows(agg_rows)

    print("\n===== per-seed =====")
    for r in seed_rows:
        print({k: (round(r[k], 4) if isinstance(r[k], float) else r[k]) for k in r})
    print("\n===== aggregated mean +/- std (95% CI) =====")
    for r in agg_rows:
        print(f"{r['metric']}: {r['mean']:.4f} +/- {r['std']:.4f}  (CI95 {r['ci95']:.4f})")
    print(f"\nSaved: {out_csv} and {agg_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
