# -*- coding: utf-8 -*-
"""
OPTIONAL code patch: make the boundary loss and distance loss differentiable.

Context (see the code-verification report):
  In the released `ultralytics/utils/loss.py`, `boundary_loss` binarizes the
  predicted mask with a plain hard threshold `(pred_mask > 0.5).float()`, and the
  distance loss likewise binarizes the boundary and quantizes the tip with
  `.long()`. As written these terms produce *zero* gradient and therefore do not
  actually train the network; this is why A1 (boundary only) does not improve over
  A0. This patch:

    1. Adds a straight-through estimator (STE) to the boundary binarization so the
       boundary loss propagates a gradient through the sigmoid.
    2. Fixes the ground-truth distance reference in `_point_to_boundary_distance`
       to use the nearest *boundary* pixel (matching the predicted distance), instead
       of the belt-mask centroid used by the earlier simplified implementation.

IMPORTANT:
  - Applying this patch CHANGES the training loss and therefore the results. You
    must retrain (all ablations A0-A4) to get consistent numbers. Do not mix
    old and new checkpoints.
  - Back up first (the script writes `loss.py.bak` automatically).

Usage:
  python fix_loss_differentiability.py --loss-path path/to/ultralytics/utils/loss.py
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

BOUNDARY_OLD = (
    "    pred_binary = (pred_mask > 0.5).float()\n"
    "    gt_binary = (gt_mask > 0.5).float()\n"
)

BOUNDARY_NEW = (
    "    pred_binary = (pred_mask > 0.5).float()\n"
    "    # Straight-through estimator: keep the hard mask in the forward pass but\n"
    "    # let the gradient flow through the sigmoid in the backward pass. Without\n"
    "    # this the boundary term is non-differentiable and contributes no gradient.\n"
    "    pred_binary = pred_binary + (pred_mask - pred_mask.detach())\n"
    "    gt_binary = (gt_mask > 0.5).float()\n"
)

DIST_OLD = (
    "        # 简化实现：使用mask中心距离\n"
    "        # 实际应用中可以使用更精确的几何计算\n"
    "        tip_pixel = (tip_coord * torch.tensor([mask_w, mask_h], device=tip_coord.device)).long()\n"
    "        \n"
    "        # 找到皮带mask的中心\n"
    "        belt_y, belt_x = torch.where(belt_mask > 0.5)\n"
    "        if len(belt_y) == 0:\n"
    "            return torch.tensor(0.0, device=tip_coord.device)\n"
    "        \n"
    "        belt_center_y = belt_y.float().mean()\n"
    "        belt_center_x = belt_x.float().mean()\n"
    "        \n"
    "        # 简化距离计算\n"
    "        dist = torch.sqrt((tip_pixel[1].float() - belt_center_y) ** 2 + \n"
    "                         (tip_pixel[0].float() - belt_center_x) ** 2)\n"
    "        return dist\n"
)

DIST_NEW = (
    "        # Ground-truth distance: use the NEAREST belt-boundary pixel (mask -\n"
    "        # erosion), matching the predicted distance definition in\n"
    "        # _point_to_boundary_distance_pred, instead of the mask centroid used by\n"
    "        # the earlier simplified implementation.\n"
    "        tip_pixel = (tip_coord * torch.tensor([mask_w, mask_h], device=tip_coord.device)).long()\n"
    "        gt_boundary = self._extract_boundary(belt_mask)  # (mask_h, mask_w)\n"
    "        b_y, b_x = torch.where(gt_boundary > 0.5)\n"
    "        if len(b_y) == 0:\n"
    "            # fallback to the belt centroid if the boundary is empty\n"
    "            belt_y, belt_x = torch.where(belt_mask > 0.5)\n"
    "            if len(belt_y) == 0:\n"
    "                return torch.tensor(0.0, device=tip_coord.device)\n"
    "            b_y, b_x = belt_y, belt_x\n"
    "        dists = torch.sqrt((b_y.float() - tip_pixel[1].float()) ** 2 +\n"
    "                           (b_x.float() - tip_pixel[0].float()) ** 2)\n"
    "        return dists.min()\n"
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--loss-path", required=True)
    args = ap.parse_args()

    p = Path(args.loss_path)
    src = p.read_text(encoding="utf-8")

    report = []
    if BOUNDARY_OLD in src:
        src = src.replace(BOUNDARY_OLD, BOUNDARY_NEW, 1)
        report.append("boundary_loss STE: applied")
    else:
        report.append("boundary_loss STE: NOT FOUND (already patched or code changed)")

    if DIST_OLD in src:
        src = src.replace(DIST_OLD, DIST_NEW, 1)
        report.append("GT distance boundary: applied")
    else:
        report.append("GT distance boundary: NOT FOUND (already patched or code changed)")

    if "applied" not in " ".join(report):
        print("Nothing was applied; aborting without writing.")
        return 2

    bak = p.with_suffix(".py.bak")
    if not bak.exists():
        shutil.copy2(p, bak)
        report.append(f"backup written: {bak.name}")

    p.write_text(src, encoding="utf-8")
    report.append(f"patched: {p}")
    print("\n".join(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
