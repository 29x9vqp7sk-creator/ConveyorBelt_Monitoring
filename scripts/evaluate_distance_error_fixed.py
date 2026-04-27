# evaluate_distance_error.py
# 箭头-皮带距离误差评估脚本（修复版）
# 修复：1. 尖点提取使用轮廓分析 2. 距离计算改为最近欧氏距离 3. 添加掩码可视化

import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# 添加本地代码路径
local_ultralytics_path = Path(__file__).parent
sys.path.insert(0, str(local_ultralytics_path))

import cv2
import numpy as np
import torch
from tqdm import tqdm
from collections import defaultdict
from ultralytics import YOLO
from ultralytics.utils import LOGGER
from ultralytics.data.utils import polygon2mask
try:
    import pandas as pd
except ImportError:
    pd = None
    LOGGER.warning("pandas未安装，CSV保存功能将不可用")


class DistanceEvaluator:
    """箭头-皮带距离误差评估器（修复版）"""
    
    def __init__(self, model_path: str, belt_class_id: int = 0, arrow_class_ids: list = None, 
                 scale_mm_per_pixel: float = 1.0):
        """
        初始化评估器
        
        Args:
            model_path: 模型权重路径
            belt_class_id: 皮带类别ID
            arrow_class_ids: 箭头类别ID列表（如 [2, 3, 4, 6]）
            scale_mm_per_pixel: 像素到毫米的转换比例
        """
        # 检查模型文件是否存在
        model_path_obj = Path(model_path)
        if not model_path_obj.exists():
            raise FileNotFoundError(
                f"模型文件不存在: {model_path}\n"
                f"请检查路径是否正确，或先训练模型生成权重文件。\n"
                f"模型文件应该是 .pt 格式，通常位于: runs/segment/train/weights/best.pt"
            )
        
        # 加载模型（如果文件存在，不会尝试从网络下载）
        try:
            self.model = YOLO(str(model_path))
        except Exception as e:
            if "timeout" in str(e).lower() or "connection" in str(e).lower():
                raise ConnectionError(
                    f"加载模型时网络连接失败。\n"
                    f"请检查:\n"
                    f"1. 模型文件路径是否正确: {model_path}\n"
                    f"2. 模型文件是否完整（.pt文件）\n"
                    f"3. 如果使用预训练模型，请手动下载后使用本地路径\n"
                    f"原始错误: {e}"
                )
            else:
                raise
        
        self.belt_class_id = belt_class_id
        self.arrow_class_ids = arrow_class_ids if arrow_class_ids is not None else [1]
        self.scale_mm_per_pixel = scale_mm_per_pixel
        
        # 调试统计
        self.debug_stats = defaultdict(int)
    
    def load_yolo_label(self, label_path: Path, img_shape: tuple):
        """
        加载YOLO格式的标签文件
        
        Returns:
            dict: {
                'cls': np.array([class_id, ...]),
                'segments': [polygon1, polygon2, ...],
                'masks': np.array([mask1, mask2, ...])  # (N, H, W)
            }
        """
        h, w = img_shape
        h_mask, w_mask = 640, 640  # YOLO内部mask尺寸
        
        cls_list = []
        segments_list = []
        masks_list = []
        
        if not label_path.exists():
            return {'cls': np.array([]), 'segments': [], 'masks': np.zeros((0, h_mask, w_mask))}
        
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 7:  # 至少需要class_id + 3个点（6个坐标值）
                    continue
                
                cls_id = int(parts[0])
                coords = [float(x) for x in parts[1:]]
                
                if len(coords) % 2 != 0:
                    continue
                
                # 归一化坐标转像素坐标
                polygon = []
                for i in range(0, len(coords), 2):
                    x_norm = coords[i]
                    y_norm = coords[i + 1]
                    x_pixel = int(x_norm * w_mask)
                    y_pixel = int(y_norm * h_mask)
                    polygon.append([x_pixel, y_pixel])
                
                polygon = np.array(polygon, dtype=np.int32)
                
                # 转换为mask
                mask = polygon2mask((h_mask, w_mask), polygon)
                
                cls_list.append(cls_id)
                segments_list.append(polygon)
                masks_list.append(mask)
        
        return {
            'cls': np.array(cls_list),
            'segments': segments_list,
            'masks': np.array(masks_list) if masks_list else np.zeros((0, h_mask, w_mask))
        }
    
    def extract_tip_from_mask(self, mask: np.ndarray, bbox: np.ndarray = None):
        """
        从箭头mask中提取尖点（使用轮廓分析找到最尖锐的点）
        
        Args:
            mask: 二值mask (H, W)
            bbox: 边界框 [x1, y1, x2, y2]（可选，用于方向判断）
        
        Returns:
            tuple: (tip_x, tip_y) 尖点坐标（mask坐标系）
        """
        # 确保mask是二值的
        if mask.dtype != np.uint8:
            mask_binary = (mask > 0.5).astype(np.uint8) * 255
        else:
            mask_binary = (mask > 0).astype(np.uint8) * 255
        
        # 使用轮廓分析找到尖点
        contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) == 0:
            return None
        
        # 选择最大的轮廓
        main_contour = max(contours, key=cv2.contourArea)
        if len(main_contour) < 3:
            return None
        
        # 计算轮廓中心
        M = cv2.moments(main_contour)
        if M["m00"] == 0:
            return None
        center_x = int(M["m10"] / M["m00"])
        center_y = int(M["m01"] / M["m00"])
        
        # 找到距离中心最远的点（但考虑方向）
        contour_points = main_contour.reshape(-1, 2)
        distances_to_center = np.sqrt((contour_points[:, 0] - center_x)**2 + (contour_points[:, 1] - center_y)**2)
        
        # 如果提供了bbox，根据方向选择尖点
        if bbox is not None:
            bbox_w = bbox[2] - bbox[0]
            bbox_h = bbox[3] - bbox[1]
            bbox_center_x = (bbox[0] + bbox[2]) / 2.0
            bbox_center_y = (bbox[1] + bbox[3]) / 2.0
            
            if bbox_w > bbox_h:
                # 水平箭头：选择x方向最远的点（向右或向左）
                x_distances = np.abs(contour_points[:, 0] - bbox_center_x)
                # 结合距离中心的距离，选择x最远且距离中心也较远的点
                combined_score = x_distances * 0.8 + distances_to_center * 0.2
                tip_idx = np.argmax(combined_score)
            else:
                # 垂直箭头：选择y方向最远的点（向上或向下）
                y_distances = np.abs(contour_points[:, 1] - bbox_center_y)
                combined_score = y_distances * 0.8 + distances_to_center * 0.2
                tip_idx = np.argmax(combined_score)
        else:
            # 没有bbox时，选择距离中心最远的点
            tip_idx = np.argmax(distances_to_center)
        
        tip_x, tip_y = contour_points[tip_idx]
        return (int(tip_x), int(tip_y))
    
    def extract_belt_edge_points(self, belt_mask: np.ndarray):
        """
        从皮带mask中提取边缘点（所有边缘像素的坐标）
        
        Args:
            belt_mask: 皮带mask (H, W)
        
        Returns:
            np.ndarray: (N, 2) 边缘点坐标数组，每行是 [x, y]
        """
        # 确保mask是二值的
        if belt_mask.dtype != np.uint8:
            belt_mask_binary = (belt_mask > 0.5).astype(np.uint8) * 255
        else:
            belt_mask_binary = (belt_mask > 0).astype(np.uint8) * 255
        
        # 使用形态学操作提取边缘
        kernel = np.ones((3, 3), np.uint8)
        eroded = cv2.erode(belt_mask_binary, kernel, iterations=1)
        edge_mask = belt_mask_binary - eroded
        
        # 找到所有边缘点
        ys, xs = np.where(edge_mask > 0)
        if len(xs) == 0:
            return np.array([], dtype=np.int32).reshape(0, 2)
        
        return np.column_stack([xs, ys])

    def _build_belt_list(self, masks: np.ndarray, indices: list, w: int, h: int):
        """
        根据多个皮带实例构建皮带列表（支持左右两条皮带）。
        
        Returns:
            list[dict]: 每个元素包含
                - 'edge_points': (N, 2) 边缘点
                - 'mask': (H, W) 掩码
                - 'center_x': float 皮带在图像中的大致水平中心
        """
        belts = []
        for idx in indices:
            belt_mask = masks[idx]
            # resize 到原图尺寸
            belt_mask_full = cv2.resize(
                belt_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
            )
            edge_points = self.extract_belt_edge_points(belt_mask_full)
            if edge_points.shape[0] == 0:
                continue
            center_x = float(edge_points[:, 0].mean())
            belts.append(
                {
                    "edge_points": edge_points,
                    "mask": belt_mask_full,
                    "center_x": center_x,
                }
            )
        return belts

    @staticmethod
    def _select_nearest_belt(tip_x: int, belts: list):
        """
        根据箭头尖点的x坐标，从多个皮带中选择最近的一条。
        """
        if not belts:
            return None
        distances = [abs(b["center_x"] - tip_x) for b in belts]
        best_idx = int(np.argmin(distances))
        return belts[best_idx]

    def _find_tip_and_edge_towards_belt(self, arrow_mask: np.ndarray, belt_edge_points: np.ndarray):
        """
        在给定皮带边缘的前提下，从箭头mask中找到“朝向皮带”的尖点：
        直接在轮廓上搜索到皮带边缘距离最近的点，作为尖点。
        
        Args:
            arrow_mask: 箭头mask (H, W)
            belt_edge_points: (N, 2) 皮带边缘点坐标
        
        Returns:
            (tip_x, tip_y), (edge_x, edge_y), min_distance
        """
        if arrow_mask.dtype != np.uint8:
            mask_binary = (arrow_mask > 0.5).astype(np.uint8) * 255
        else:
            mask_binary = (arrow_mask > 0).astype(np.uint8) * 255

        contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) == 0 or len(belt_edge_points) == 0:
            return None, None, None

        main_contour = max(contours, key=cv2.contourArea)
        if len(main_contour) < 3:
            return None, None, None

        contour_points = main_contour.reshape(-1, 2)

        best_tip = None
        best_edge = None
        best_dist = None

        # 遍历轮廓上的每个点，找到与皮带边缘最近的点
        for (x, y) in contour_points:
            x_i, y_i = int(x), int(y)
            dist, edge = self.calculate_distance_to_edge(x_i, y_i, belt_edge_points)
            if dist is None or edge is None:
                continue
            if best_dist is None or dist < best_dist:
                best_dist = dist
                best_tip = (x_i, y_i)
                best_edge = (int(edge[0]), int(edge[1]))

        return best_tip, best_edge, best_dist
    
    def calculate_distance_to_edge(self, tip_x: int, tip_y: int, belt_edge_points: np.ndarray):
        """
        计算箭头尖点到皮带边缘的最近欧氏距离
        
        Args:
            tip_x: 尖点x坐标
            tip_y: 尖点y坐标
            belt_edge_points: (N, 2) 皮带边缘点坐标数组，每行是 [x, y]
        
        Returns:
            tuple: (min_distance, nearest_edge_point) 
                min_distance: 最近距离（像素），如果无法计算返回None
                nearest_edge_point: (x, y) 最近的边缘点坐标
        """
        if len(belt_edge_points) == 0:
            return None, None
        
        # 计算尖点到所有边缘点的欧氏距离
        tip_point = np.array([tip_x, tip_y])
        distances = np.sqrt(np.sum((belt_edge_points - tip_point)**2, axis=1))
        
        # 找到最近的距离和对应的边缘点
        min_idx = np.argmin(distances)
        min_distance = distances[min_idx]
        nearest_edge_point = belt_edge_points[min_idx]
        
        return min_distance, nearest_edge_point
    
    def visualize_single_image(self, img_path: Path, label_path: Path = None, 
                               save_path: Path = None, show_gt: bool = True, 
                               show_pred: bool = True, show_masks: bool = True):
        """
        可视化单张图像的距离测量结果（修复版）
        
        Args:
            img_path: 图像路径
            label_path: 标签路径（可选，用于显示GT）
            save_path: 保存路径（可选）
            show_gt: 是否显示GT
            show_pred: 是否显示预测
            show_masks: 是否显示掩码
        """
        img = cv2.imread(str(img_path))
        if img is None:
            LOGGER.warning(f"无法读取图像: {img_path}")
            return
        
        h, w = img.shape[:2]
        vis_img = img.copy()
        
        # 添加图例说明（左上角）
        legend_y = 30
        cv2.rectangle(vis_img, (10, 10), (350, 140), (0, 0, 0), -1)  # 黑色背景
        cv2.rectangle(vis_img, (10, 10), (350, 140), (255, 255, 255), 2)  # 白色边框
        
        cv2.putText(vis_img, "Legend:", (20, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        legend_y += 25
        cv2.circle(vis_img, (20, legend_y), 5, (0, 255, 0), -1)
        cv2.putText(vis_img, "GT (Ground Truth)", (35, legend_y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        legend_y += 25
        cv2.circle(vis_img, (20, legend_y), 5, (0, 0, 255), -1)
        cv2.putText(vis_img, "Pred (Predicted)", (35, legend_y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        legend_y += 25
        cv2.line(vis_img, (15, legend_y), (35, legend_y), (0, 255, 0), 2)
        cv2.putText(vis_img, "Distance line", (40, legend_y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # 加载GT
        gt_belts = []
        gt_arrow_indices = []
        if show_gt and label_path is not None and label_path.exists():
            gt_labels = self.load_yolo_label(label_path, (h, w))
            gt_belt_indices = [i for i, c in enumerate(gt_labels['cls']) if c == self.belt_class_id]
            gt_arrow_indices = [i for i, c in enumerate(gt_labels['cls']) if c in self.arrow_class_ids]
            
            if len(gt_belt_indices) > 0:
                # 支持多条皮带（例如左右两条），分别构建
                gt_belts = self._build_belt_list(
                    gt_labels["masks"], gt_belt_indices, w=w, h=h
                )
                # 绘制GT皮带掩码（半透明绿色），不让整幅图变暗：
                # 在皮带区域用绿色覆盖，其他区域保持原图
                if show_masks and gt_belts:
                    overlay = vis_img.copy()
                    mask_colored = vis_img.copy()
                    for belt in gt_belts:
                        belt_mask_full = belt["mask"]
                        mask_colored[belt_mask_full > 0.5] = [0, 255, 0]
                    cv2.addWeighted(overlay, 0.7, mask_colored, 0.3, 0, vis_img)
        
        # 模型预测
        results = self.model.predict(
            source=str(img_path),
            imgsz=640,
            conf=0.25,
            iou=0.45,
            verbose=False,
            save=False,
        )
        
        if len(results) == 0 or results[0].masks is None:
            if save_path:
                cv2.imwrite(str(save_path), vis_img)
            return
        
        r = results[0]
        pred_boxes = r.boxes.xyxy.cpu().numpy()
        pred_cls = r.boxes.cls.cpu().numpy().astype(int)
        pred_masks = r.masks.data.cpu().numpy()
        
        # 调整mask尺寸到原图
        if pred_masks.shape[1] != h:
            pred_masks_full = []
            for m in pred_masks:
                m_full = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
                pred_masks_full.append(m_full > 0.5)
            pred_masks = np.array(pred_masks_full)
        else:
            pred_masks = (pred_masks > 0.5).astype(np.uint8)
        
        # 分离预测的皮带和箭头
        pred_belt_indices = [i for i, c in enumerate(pred_cls) if c == self.belt_class_id]
        pred_arrow_indices = [i for i, c in enumerate(pred_cls) if c in self.arrow_class_ids]
        
        if len(pred_belt_indices) == 0 or len(pred_arrow_indices) == 0:
            if save_path:
                cv2.imwrite(str(save_path), vis_img)
            return
        
        # 支持多条预测皮带
        pred_belts = self._build_belt_list(pred_masks, pred_belt_indices, w=w, h=h)
        
        # 绘制预测皮带掩码（半透明红色），避免整体变暗
        if show_masks and show_pred and pred_belts:
            overlay = vis_img.copy()
            mask_colored = vis_img.copy()
            for belt in pred_belts:
                belt_mask_full = belt["mask"]
                mask_colored[belt_mask_full > 0.5] = [0, 0, 255]
            cv2.addWeighted(overlay, 0.7, mask_colored, 0.3, 0, vis_img)
        
        # 绘制GT（绿色）
        if show_gt and len(gt_arrow_indices) > 0 and gt_belts:
            for arrow_idx in gt_arrow_indices:
                gt_arrow_mask_full = cv2.resize(
                    gt_labels['masks'][arrow_idx].astype(np.uint8),
                    (w, h),
                    interpolation=cv2.INTER_NEAREST
                )
                # 对每个GT箭头，遍历所有GT皮带，找到“距离最近的皮带边缘点”和对应的尖点
                best_tip = None
                best_edge = None
                best_dist = None
                for belt in gt_belts:
                    tip, edge, dist = self._find_tip_and_edge_towards_belt(
                        gt_arrow_mask_full, belt["edge_points"]
                    )
                    if tip is None or edge is None or dist is None:
                        continue
                    if best_dist is None or dist < best_dist:
                        best_dist = dist
                        best_tip = tip
                        best_edge = edge
                
                if best_tip is None or best_edge is None or best_dist is None:
                    continue
                
                tip_x, tip_y = best_tip
                edge_x, edge_y = best_edge
                dist_gt = best_dist
                
                if dist_gt is not None:
                    # 绘制GT距离线（绿色，从箭头尖点到皮带边缘）
                    cv2.line(vis_img, (tip_x, tip_y), (edge_x, edge_y), (0, 255, 0), 3)
                    
                    # 在皮带边缘处绘制标记点
                    cv2.circle(vis_img, (edge_x, edge_y), 4, (0, 255, 0), -1)
                    
                    # 标注GT距离（绿色文字，带背景）
                    dist_mm = dist_gt * self.scale_mm_per_pixel
                    text = f"GT: {dist_mm:.1f}mm"
                    
                    # 绘制文字背景（半透明绿色）
                    (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    mid_x = (tip_x + edge_x) // 2
                    mid_y = (tip_y + edge_y) // 2
                    
                    overlay = vis_img.copy()
                    cv2.rectangle(overlay, (mid_x - text_w // 2 - 5, mid_y - text_h - 5), 
                                (mid_x + text_w // 2 + 5, mid_y + 5), (0, 255, 0), -1)
                    cv2.addWeighted(overlay, 0.6, vis_img, 0.4, 0, vis_img)
                    
                    cv2.putText(
                        vis_img, text,
                        (mid_x - text_w // 2, mid_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2
                    )
                    
                    # 绘制GT尖点（绿色圆点，更大更明显）
                    cv2.circle(vis_img, (tip_x, tip_y), 8, (0, 255, 0), -1)
                    cv2.circle(vis_img, (tip_x, tip_y), 10, (0, 255, 0), 2)
                    cv2.putText(vis_img, "GT", (tip_x - 10, tip_y - 12), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
                # 绘制GT箭头掩码（半透明绿色），只在箭头区域着色
                if show_masks:
                    overlay = vis_img.copy()
                    mask_colored = vis_img.copy()
                    mask_colored[gt_arrow_mask_full > 0.5] = [0, 255, 0]
                    cv2.addWeighted(overlay, 0.7, mask_colored, 0.3, 0, vis_img)
        
        # 绘制预测（红色）
        if show_pred and pred_belts:
            for pred_arrow_idx in pred_arrow_indices:
                pred_arrow_mask = pred_masks[pred_arrow_idx]
                
                # 对每个预测箭头，遍历所有预测皮带，找到“距离最近的皮带边缘点”和对应的尖点
                best_tip = None
                best_edge = None
                best_dist = None
                for belt in pred_belts:
                    tip, edge, dist = self._find_tip_and_edge_towards_belt(
                        pred_arrow_mask, belt["edge_points"]
                    )
                    if tip is None or edge is None or dist is None:
                        continue
                    if best_dist is None or dist < best_dist:
                        best_dist = dist
                        best_tip = tip
                        best_edge = edge
                
                if best_tip is None or best_edge is None or best_dist is None:
                    continue
                
                pred_tip_x, pred_tip_y = best_tip
                edge_x, edge_y = best_edge
                dist_pred = best_dist
                
                if dist_pred is not None:
                    
                    # 绘制预测距离线（红色，从箭头尖点到皮带边缘）
                    cv2.line(vis_img, (pred_tip_x, pred_tip_y), (edge_x, edge_y), (0, 0, 255), 3)
                    
                    # 在皮带边缘处绘制标记点
                    cv2.circle(vis_img, (edge_x, edge_y), 4, (0, 0, 255), -1)
                    
                    # 标注预测距离（红色文字，带背景）
                    dist_mm = dist_pred * self.scale_mm_per_pixel
                    text = f"Pred: {dist_mm:.1f}mm"
                    
                    # 绘制文字背景（半透明红色）
                    (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    mid_x = (pred_tip_x + edge_x) // 2
                    mid_y = (pred_tip_y + edge_y) // 2
                    
                    overlay = vis_img.copy()
                    cv2.rectangle(overlay, (mid_x - text_w // 2 - 5, mid_y - text_h - 5), 
                                (mid_x + text_w // 2 + 5, mid_y + 5), (0, 0, 255), -1)
                    cv2.addWeighted(overlay, 0.6, vis_img, 0.4, 0, vis_img)
                    
                    cv2.putText(
                        vis_img, text,
                        (mid_x - text_w // 2, mid_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
                    )
                    
                    # 绘制预测尖点（红色圆点，更大更明显）
                    cv2.circle(vis_img, (pred_tip_x, pred_tip_y), 8, (0, 0, 255), -1)
                    cv2.circle(vis_img, (pred_tip_x, pred_tip_y), 10, (0, 0, 255), 2)
                    cv2.putText(vis_img, "Pred", (pred_tip_x - 15, pred_tip_y - 12), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                
                # 绘制预测箭头掩码（半透明红色），只在箭头区域着色
                if show_masks:
                    overlay = vis_img.copy()
                    mask_colored = vis_img.copy()
                    mask_colored[pred_arrow_mask > 0.5] = [0, 0, 255]
                    cv2.addWeighted(overlay, 0.7, mask_colored, 0.3, 0, vis_img)
        
        if save_path:
            cv2.imwrite(str(save_path), vis_img)
        
        return vis_img


if __name__ == "__main__":
    # 使用示例
    model_path = "D:/yolosegment/runs/segment/efficientrep_finetune_50ep2/weights/best.pt"  # 修改为你的模型路径
    evaluator = DistanceEvaluator(
        model_path=model_path,
        belt_class_id=0,
        arrow_class_ids=[2, 3, 4, 6],  # 根据你的类别修改
        scale_mm_per_pixel=1.0  # 根据实际情况修改
    )
    
    # 可视化单张图像
    img_path = Path("D:/yolosegment/pro_case/images/train/image_088.jpg")
    label_path = Path("D:/yolosegment/pro_case/labels/train/image_088.txt")
    save_path = Path("visualization88.jpg")
    
    evaluator.visualize_single_image(
        img_path=img_path,
        label_path=label_path,
        save_path=save_path,
        show_gt=True,
        show_pred=True,
        show_masks=True
    )

