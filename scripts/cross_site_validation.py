# -*- coding: utf-8 -*-
"""
Cross-site (leave-one-site-out) validation for the improved YOLOv8-seg model.

Purpose (reviewer R1.5 / R1.6):
  The original split is a random/frame-level 354/91 partition, so near-duplicate
  frames from the same camera/site may leak across train and val. This script
  re-partitions the dataset *by site* (power plant vs coal mine) and performs a
  2-fold leave-one-site-out evaluation: train on one site, test on the other, and
  vice versa. This yields a site-wise independent test set, which is the strongest
  evidence we can give short of collecting new data.

Site mapping:
  Provide a CSV with columns `image,site`, where `image` is the base filename
  (e.g. "image_073.jpg") and `site` is an arbitrary string (e.g. "power_plant" or
  "coal_mine"). Alternatively, if your images are already split into per-site
  subdirectories, pass --site-by-dir with a directory containing one subfolder per
  site (images only; labels are looked up in --labels-dir by stem).

Usage:

  python cross_site_validation.py \
    --images D:/yolosegment/pro_case/images \
    --labels D:/yolosegment/pro_case/labels \
    --site-map D:/yolosegment/site_map.csv \
    --data-template D:/yolosegment/pro_case/data.yaml \
    --epochs 200 --imgsz 640 --batch 8 --device 0 \
    --out-dir runs/cross_site

The script writes per-fold data.yaml files, trains, then evaluates each held-out
site with the same metric pipeline as paper_eval_suite.py, and aggregates.
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO  # noqa: E402


ImageExts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def list_images(dirpath: Path):
    return sorted(p for p in dirpath.iterdir() if p.suffix.lower() in ImageExts)


def load_site_map(site_map_csv: str):
    """Return {image_stem: site} from a CSV with columns image,site."""
    mapping = {}
    with open(site_map_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = Path(row["image"]).stem
            mapping[name] = row["site"].strip()
    return mapping


def resolve_sites(args):
    """Return {site: [image_stems]}."""
    sites = {}
    if args.site_by_dir:
        root = Path(args.site_by_dir)
        for sub in sorted(p for p in root.iterdir() if p.is_dir()):
            sites[sub.name] = [p.stem for p in list_images(sub)]
    else:
        mapping = load_site_map(args.site_map)
        for stem, site in mapping.items():
            sites.setdefault(site, []).append(stem)
    return sites


def write_data_yaml(template_path, out_path, train_stems, val_stems, images_root, labels_root):
    """Copy the template data.yaml and override train/val with explicit image lists."""
    # Parse template to preserve nc/names.
    import yaml
    with open(template_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # ultralytics accepts a directory; here we write explicit lists as .txt paths.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    train_list = out_path.parent / f"{out_path.stem}_train.txt"
    val_list = out_path.parent / f"{out_path.stem}_val.txt"
    train_list.write_text("\n".join(str(Path(images_root) / (s + ".jpg")) for s in train_stems), encoding="utf-8")
    val_list.write_text("\n".join(str(Path(images_root) / (s + ".jpg")) for s in val_stems), encoding="utf-8")

    cfg["train"] = str(train_list)
    cfg["val"] = str(val_list)
    cfg["labels_root"] = str(labels_root)  # informational only

    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    return train_list, val_list


def main() -> int:
    ap = argparse.ArgumentParser(description="Cross-site leave-one-site-out validation")
    ap.add_argument("--images", required=True, help="Root dir containing all images (flat) OR per-site subdirs.")
    ap.add_argument("--labels", required=True, help="Root dir containing labels (flat, by stem).")
    ap.add_argument("--site-map", default="", help="CSV with columns image,site (base filename -> site).")
    ap.add_argument("--site-by-dir", default="", help="Dir with one subfolder per site (images only).")
    ap.add_argument("--data-template", required=True, help="Base data.yaml (preserves nc/names).")
    ap.add_argument("--pretrained", default="yolov8n-seg.pt")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="runs/cross_site")

    ap.add_argument("--belt-class-name", default="belt")
    ap.add_argument("--arrow-class-names", default="tagb,tags,tagyel,tagfm")
    ap.add_argument("--lambda-seg", type=float, default=1.0)
    ap.add_argument("--lambda-dice", type=float, default=0.5)
    ap.add_argument("--lambda-boundary", type=float, default=0.3)
    ap.add_argument("--lambda-tip", type=float, default=0.5)
    ap.add_argument("--lambda-dist", type=float, default=0.2)

    # evaluation args
    ap.add_argument("--belt-class", type=int, default=0)
    ap.add_argument("--arrow-classes", default="2,3,4,6")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--morph-close-k", type=int, default=7)
    ap.add_argument("--morph-close-iters", type=int, default=1)
    ap.add_argument("--min-component-area", type=int, default=2000)
    args = ap.parse_args()

    if not args.site_by_dir and not args.site_map:
        ap.error("provide either --site-map or --site-by-dir")

    args.arrow_class_names = [x.strip() for x in args.arrow_class_names.split(",") if x.strip()]
    sites = resolve_sites(args)
    site_names = sorted(sites.keys())
    if len(site_names) < 2:
        ap.error(f"need >=2 sites, found {site_names}")

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import paper_eval_suite as pes  # noqa: E402

    labels_root = Path(args.labels)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fold_rows = []
    # Leave-one-site-out: for each site as test, train on all others.
    for test_site in site_names:
        train_stems = []
        for s in site_names:
            if s != test_site:
                train_stems.extend(sites[s])
        val_stems = sites[test_site]
        print(f"\n===== fold: train on {[s for s in site_names if s != test_site]}, test on {test_site} "
              f"(train={len(train_stems)}, test={len(val_stems)}) =====")

        fold_dir = out_dir / f"test_{test_site}"
        data_yaml = fold_dir / "data.yaml"
        write_data_yaml(args.data_template, data_yaml, train_stems, val_stems, args.images, args.labels)

        model = YOLO("cfg/models/v8/yolov8-seg.yaml")
        model.load(args.pretrained)
        model.train(
            data=str(data_yaml),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            seed=args.seed,
            name=f"test_{test_site}",
            project=str(out_dir),
            exist_ok=True,
            belt_class_name=args.belt_class_name,
            arrow_class_names=args.arrow_class_names,
            lambda_seg=args.lambda_seg,
            lambda_dice=args.lambda_dice,
            lambda_boundary=args.lambda_boundary,
            lambda_tip=args.lambda_tip,
            lambda_dist=args.lambda_dist,
            use_belt_proto=True,
        )

        best = out_dir / f"test_{test_site}" / "weights" / "best.pt"
        if not best.exists():
            raise FileNotFoundError(f"best.pt not found: {best}")

        # Evaluate on the held-out site images.
        val_image_paths = []
        for stem in val_stems:
            for ext in ImageExts:
                cand = Path(args.images) / (stem + ext)
                if cand.exists():
                    val_image_paths.append(cand)
                    break
        val_image_paths = sorted(val_image_paths)

        rows, _ = pes.evaluate_one_model(
            model_name=f"test_{test_site}",
            model_path=best,
            image_paths=val_image_paths,
            labels_dir=labels_root,
            belt_class=args.belt_class,
            arrow_classes=[int(x.strip()) for x in args.arrow_classes.split(",") if x.strip()],
            conf=args.conf,
            pck_alpha=0.1,
            pck_mode="arrow_bbox_diag",
            keep_largest_belt=True,
            morph_close_k=args.morph_close_k,
            morph_close_iters=args.morph_close_iters,
            min_component_area=args.min_component_area,
        )
        s = pes.summarize_model(f"test_{test_site}", rows)
        s["test_site"] = test_site
        s["train_sites"] = ",".join(s for s in site_names if s != test_site)
        fold_rows.append(s)

    fieldnames = ["test_site", "train_sites"] + [k for k in fold_rows[0].keys() if k not in ("test_site", "train_sites")]
    out_csv = out_dir / "cross_site_summary.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in fold_rows:
            w.writerow({k: r.get(k) for k in fieldnames})

    print("\n===== cross-site results =====")
    for r in fold_rows:
        print({k: (round(r[k], 4) if isinstance(r[k], float) else r[k]) for k in r})
    print(f"\nSaved: {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
