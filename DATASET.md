# Dataset Description / 数据集说明

## 1) Overview / 概述

**EN**  
This project uses a conveyor-belt industrial monitoring dataset collected from real-world environments (e.g., power plant / mining conveyor systems).  
The task is instance segmentation for belt-related objects and geometry-aware measurement for deviation monitoring.

**ZH**  
本项目使用真实工业场景（如电厂/矿山输送系统）采集的输送带监测数据集。  
任务为相关目标的实例分割，以及面向跑偏监测的几何测量。

---

## 2) Data Split / 数据划分

> Please update the numbers below to match your final manuscript.

- Train: **354** images  
- Val: **91** images  
- Test: **(optional, fill if available)**  

Paths used in this repository:

- `pro_case/images/train`
- `pro_case/images/val`
- `pro_case/labels/train`
- `pro_case/labels/val`
- `pro_case/data.yaml`

---

## 3) Classes / 类别定义

Current class names (from `pro_case/data.yaml`):

1. `belt`
2. `coal`
3. `tagb`
4. `tags`
5. `tagyel`
6. `roller`
7. `tagfm`

---

## 4) Annotation Format / 标注格式

Annotations follow **YOLO instance segmentation** format (`.txt`), one object per line:

```text
class_id x1 y1 x2 y2 ... xn yn
```

- Coordinates are normalized to `[0, 1]`.
- Polygon points are ordered along the object boundary.

---

## 5) Sample Images / 样例图

For transparency, we recommend providing a small sample set in:

- `dataset_samples/`

Include 5-10 representative images covering:

- no-load condition / 空载工况
- loaded condition / 带载工况
- low-light / dust interference / 光照不足与粉尘干扰
- different viewpoints / 不同拍摄视角

---

## 6) Availability Policy / 数据可获取性说明

Choose one option and keep only the corresponding paragraph:

### Option A: Public dataset / 完全公开

**EN**  
The dataset is publicly available at: **[URL or DOI]**.

**ZH**  
数据集已公开发布，下载地址：**[URL 或 DOI]**。

### Option B: Restricted access / 受限访问（推荐工业场景）

**EN**  
Due to industrial privacy and data-sharing constraints, the full raw dataset cannot be released publicly.  
A representative sample subset is provided in this repository.  
Additional data access is currently not available.

**ZH**  
由于工业现场隐私与数据共享限制，完整原始数据暂不公开。  
本仓库提供代表性样例子集。  
目前暂不提供额外数据访问。

---

## 7) Reproducibility Notes / 复现说明

- Use the provided `data.yaml` structure and class order.
- Keep the same split protocol for fair comparison.
- For paper-standard ablation/evaluation, follow commands in `README.md`.

