# GitHub 上传包说明（中文）

本目录 `github_release_package/` 已整理为可直接上传 GitHub 的复现包。

## 目录结构与用途

- `README.md`  
  项目主页说明（英文），包含环境、训练、评测、复现命令。

- `requirements.txt`  
  推荐安装依赖（精简版）。

- `requirements_from_venv.txt`  
  从本地环境导出的完整依赖（可选）。

- `.gitignore`  
  忽略大文件/训练产物/虚拟环境，避免误传。

- `scripts/`  
  训练与评测核心脚本，论文复现主要入口。

- `configs/pro_case/data.yaml`  
  数据集配置样例（路径可按你机器修改）。

- `results/paper_eval_ablation_A0_A4_paperstd/`  
  论文主消融输出（表格 + 图 A/B/C/D）。

- `ultralytics/`  
  **改动版 Ultralytics 代码（必须上传）**。  
  你的方法依赖自定义参数与模块（如 `lambda_*`、`use_belt_proto`、定制 loss/head），若不用该目录将无法复现。

## 上传建议

建议将 `github_release_package/` 作为新仓库根目录上传。

## 不建议上传的内容

以下内容已经在本包外，且通常不建议上传：

- 私有原始数据集图像/视频
- 大模型权重（`*.pt`、`*.onnx`、`*.rknn`）
- 训练过程目录（`runs/` 全量）
- 本地虚拟环境（`yolov8seg1-env/`）

## 给审稿人的复现提示（可放 README）

1. 安装依赖：`pip install -r requirements.txt`  
2. 使用本仓库自带 `ultralytics/`（不要替换官方原版）  
3. 按 README 中训练与 `paper_eval_suite.py` 命令执行  
4. 核对输出 `ablation_summary.csv` 与图 C 的数值量纲（HD95 单位为 px）

