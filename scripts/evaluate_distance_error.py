# evaluate_distance_error.py
# 箭头-皮带距离误差评估脚本
# 用于评估改进版YOLOv8-seg模型在距离测量任务上的效果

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
    """箭头-皮带距离误差评估器"""
    
    def __init__(
        self,
        model_path: str,
        data_yaml: str,
        class_names: list = None,
        belt_class_id: int = 0,
        arrow_class_ids: list = None,
        mask_ratio: int = 4,
        scale_mm_per_pixel: float = 1.0,  # 像素到毫米的换算系数（需要根据实际标定）
        device: str = "cuda:0",
    ):
        """
        Args:
            model_path: 模型权重路径（.pt文件）
            data_yaml: 数据配置文件路径
            belt_class_id: 皮带类别ID（默认0）
            arrow_class_ids: 箭头类别ID列表（默认[2,3,4,6]对应tagb,tags,tagyel,tagfm）
            mask_ratio: mask下采样比例（默认4，与训练时一致）
            scale_mm_per_pixel: 像素到毫米的换算系数（需要根据实际标定）
            device: 设备（cuda:0 或 cpu）
        """
        self.model = YOLO(model_path)
        self.model.to(device)
        self.device = device
        
        # 类别配置
        self.class_names = class_names or ['belt', 'coal', 'tagb', 'tags', 'tagyel', 'roller', 'tagfm']
        self.belt_class_id = belt_class_id
        self.arrow_class_ids = arrow_class_ids or [2, 3, 4, 6]  # tagb, tags, tagyel, tagfm
        self.mask_ratio = mask_ratio
        self.scale_mm_per_pixel = scale_mm_per_pixel
        
        # 从data.yaml读取路径
        import yaml
        with open(data_yaml, 'r', encoding='utf-8') as f:
            data_cfg = yaml.safe_load(f)
        self.val_img_dir = Path(data_cfg['val']) if isinstance(data_cfg['val'], str) else Path(data_cfg['val']).parent / 'images' / 'val'
        self.val_label_dir = self.val_img_dir.parent.parent / 'labels' / 'val'
        
        # 统计结果
        self.results = {
            'gt_distances': [],
            'pred_distances': [],
            'errors': [],
            'errors_top': [],  # 到上缘的距离误差
            'errors_bot': [],  # 到下缘的距离误差
            'per_image': [],   # 每张图的详细结果
        }
        
        # 调试统计
        self.debug_stats = {
            'total_images': 0,
            'images_with_gt_belt': 0,
            'images_with_gt_arrow': 0,
            'images_with_pred_belt': 0,
            'images_with_pred_arrow': 0,
            'images_with_both_gt': 0,
            'images_with_both_pred': 0,
            'total_gt_arrows': 0,
            'total_pred_arrows': 0,
            'matched_pairs': 0,
            'failed_tip_extraction': 0,
            'failed_boundary_extraction': 0,
            'failed_distance_calc': 0,
            'iou_too_low': 0,  # IoU匹配但阈值太低
            'no_pred_match': 0,  # 没有找到匹配的预测箭头
            'gt_tip_out_of_range': 0,  # GT尖点超出mask范围
            'pred_tip_out_of_range': 0,  # 预测尖点超出mask范围
        }
        # 记录没有预测的图片
        self.images_no_pred_belt = []  # 有GT皮带但没有预测皮带的图片
        self.images_no_pred_arrow = []  # 有GT箭头但没有预测箭头的图片
        
    def load_yolo_label(self, label_path: Path, img_shape: tuple):
        """
        加载YOLO格式的标注文件
        
        Args:
            label_path: 标注文件路径
            img_shape: 图像尺寸 (H, W)
        
        Returns:
            dict: {
                'cls': [N] 类别ID列表,
                'segments': [N] 多边形列表（每个是归一化的坐标）,
                'masks': [N, H//mask_ratio, W//mask_ratio] mask数组
            }
        """
        if not label_path.exists():
            return {'cls': [], 'segments': [], 'masks': []}
        
        h, w = img_shape
        h_mask, w_mask = h // self.mask_ratio, w // self.mask_ratio
        
        cls_list = []
        segments_list = []
        masks_list = []
        
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 7:  # 至少需要 class_id + 3个点（6个坐标）
                    continue
                
                cls_id = int(parts[0])
                coords = np.array([float(x) for x in parts[1:]], dtype=np.float32).reshape(-1, 2)
                
                # 反归一化
                coords[:, 0] *= w
                coords[:, 1] *= h
                
                # 转换为mask
                mask = polygon2mask((h_mask, w_mask), coords / self.mask_ratio, color=1)
                
                cls_list.append(cls_id)
                segments_list.append(coords)
                masks_list.append(mask)
        
        return {
            'cls': np.array(cls_list),
            'segments': segments_list,
            'masks': np.array(masks_list) if masks_list else np.zeros((0, h_mask, w_mask))
        }
    
    def extract_tip_from_mask(self, mask: np.ndarray, bbox: np.ndarray = None):
        """
        从箭头mask中提取尖点（改进版：使用距离中心最远的点）
        
        Args:
            mask: 二值mask (H, W)
            bbox: 边界框 [x1, y1, x2, y2]（可选，用于方向判断）
        
        Returns:
            tuple: (tip_x, tip_y) 尖点坐标（mask坐标系）
        """
        ys, xs = np.where(mask > 0.5)
        if len(xs) == 0:
            return None
        
        # 方法：找到距离mask中心最远的点作为尖点（更准确）
        # 计算mask的中心
        center_x = xs.mean()
        center_y = ys.mean()
        
        # 计算每个点到中心的距离
        distances = np.sqrt((xs - center_x)**2 + (ys - center_y)**2)
        
        # 如果提供了bbox，可以进一步优化方向判断
        if bbox is not None:
            bbox_w = bbox[2] - bbox[0]
            bbox_h = bbox[3] - bbox[1]
            bbox_center_x = (bbox[0] + bbox[2]) / 2.0
            bbox_center_y = (bbox[1] + bbox[3]) / 2.0
            
            # 对于水平箭头（宽>高），优先选择x方向最远的点
            if bbox_w > bbox_h:
                # 找到x方向最远的点（可能是尖点）
                x_distances = np.abs(xs - bbox_center_x)
                # 结合距离中心的距离，选择x最远且距离中心也较远的点
                combined_score = x_distances * 0.7 + distances * 0.3
                tip_idx = np.argmax(combined_score)
            else:
                # 垂直箭头，选择y方向最远的点
                y_distances = np.abs(ys - bbox_center_y)
                combined_score = y_distances * 0.7 + distances * 0.3
                tip_idx = np.argmax(combined_score)
        else:
            # 没有bbox时，直接选择距离中心最远的点
            tip_idx = np.argmax(distances)
        
        tip_x, tip_y = xs[tip_idx], ys[tip_idx]
        return (tip_x, tip_y)
    
    def extract_belt_boundaries(self, belt_mask: np.ndarray):
        """
        从皮带mask中提取上下边界
        
        Args:
            belt_mask: 皮带mask (H, W)，值应该是0或1（或0-1之间的浮点数）
        
        Returns:
            tuple: (y_top_array, y_bot_array) 
                y_top_array: [W] 每列的上边界y坐标（-1表示该列无皮带）
                y_bot_array: [W] 每列的下边界y坐标
        """
        h, w = belt_mask.shape
        y_top = np.full(w, -1, dtype=np.int32)
        y_bot = np.full(w, -1, dtype=np.int32)
        
        # 确保mask是二值的
        if belt_mask.dtype != np.uint8:
            belt_mask_binary = (belt_mask > 0.5).astype(np.uint8)
        else:
            belt_mask_binary = (belt_mask > 0).astype(np.uint8)
        
        for x in range(w):
            # 找到该列所有非零像素的y坐标
            col_mask = belt_mask_binary[:, x]
            ys = np.where(col_mask > 0)[0]
            if len(ys) > 0:
                y_top[x] = int(ys.min())
                y_bot[x] = int(ys.max())
        
        return y_top, y_bot
    
    def calculate_distance(self, tip_x: int, tip_y: int, y_top: np.ndarray, y_bot: np.ndarray):
        """
        计算箭头尖点到皮带上下边界的垂直距离
        
        Args:
            tip_x: 尖点x坐标（mask坐标系）
            tip_y: 尖点y坐标
            y_top: [W] 每列的上边界y坐标
            y_bot: [W] 每列的下边界y坐标
        
        Returns:
            tuple: (dist_top, dist_bot) 到上缘和下缘的距离（像素），如果无法计算返回None
        """
        # 检查x坐标范围
        if tip_x < 0 or tip_x >= len(y_top):
            return None, None
        
        y_top_val = y_top[tip_x]
        y_bot_val = y_bot[tip_x]
        
        # 如果该列没有皮带像素，尝试在附近查找
        if y_top_val < 0 or y_bot_val < 0:
            # 扩大搜索范围到±20像素，并优先查找最近的
            search_range = 20
            best_top_dist = float('inf')
            best_bot_dist = float('inf')
            best_top_val = -1
            best_bot_val = -1
            
            for offset in range(1, search_range + 1):
                # 向左查找
                x_left = tip_x - offset
                if x_left >= 0:
                    if y_top[x_left] >= 0 and offset < best_top_dist:
                        best_top_val = y_top[x_left]
                        best_top_dist = offset
                    if y_bot[x_left] >= 0 and offset < best_bot_dist:
                        best_bot_val = y_bot[x_left]
                        best_bot_dist = offset
                
                # 向右查找
                x_right = tip_x + offset
                if x_right < len(y_top):
                    if y_top[x_right] >= 0 and offset < best_top_dist:
                        best_top_val = y_top[x_right]
                        best_top_dist = offset
                    if y_bot[x_right] >= 0 and offset < best_bot_dist:
                        best_bot_val = y_bot[x_right]
                        best_bot_dist = offset
            
            # 如果找到了，使用找到的值
            if best_top_val >= 0:
                y_top_val = best_top_val
            if best_bot_val >= 0:
                y_bot_val = best_bot_val
            
            # 如果还是找不到，尝试在整个mask范围内查找最接近的列
            if y_top_val < 0 or y_bot_val < 0:
                # 找到所有有皮带像素的列
                valid_cols = np.where((y_top >= 0) & (y_bot >= 0))[0]
                if len(valid_cols) > 0:
                    # 找到距离tip_x最近的列
                    nearest_col_idx = np.argmin(np.abs(valid_cols - tip_x))
                    nearest_col = valid_cols[nearest_col_idx]
                    if y_top_val < 0:
                        y_top_val = y_top[nearest_col]
                    if y_bot_val < 0:
                        y_bot_val = y_bot[nearest_col]
                else:
                    # 如果整个mask都没有有效列，返回None
                    return None, None
        
        dist_top = abs(tip_y - y_top_val)
        dist_bot = abs(y_bot_val - tip_y)
        
        return dist_top, dist_bot
    
    def evaluate_single_image(self, img_path: Path, label_path: Path):
        """
        评估单张图像
        
        Returns:
            dict: {
                'gt_distances': [(dist_top_gt, dist_bot_gt), ...],
                'pred_distances': [(dist_top_pred, dist_bot_pred), ...],
                'errors': [error, ...],
                'errors_top': [error_top, ...],
                'errors_bot': [error_bot, ...],
                'num_arrows': int,
                'num_belts': int,
            }
        """
        # 读取图像
        img = cv2.imread(str(img_path))
        if img is None:
            return None
        
        h, w = img.shape[:2]
        h_mask, w_mask = h // self.mask_ratio, w // self.mask_ratio
        
        # 加载GT标注
        gt_labels = self.load_yolo_label(label_path, (h, w))
        
        # 分离GT的皮带和箭头
        gt_belt_indices = [i for i, c in enumerate(gt_labels['cls']) if c == self.belt_class_id]
        gt_arrow_indices = [i for i, c in enumerate(gt_labels['cls']) if c in self.arrow_class_ids]
        
        # 更新调试统计
        self.debug_stats['total_images'] += 1
        has_gt_belt = len(gt_belt_indices) > 0
        has_gt_arrow = len(gt_arrow_indices) > 0
        if has_gt_belt:
            self.debug_stats['images_with_gt_belt'] += 1
        if has_gt_arrow:
            self.debug_stats['images_with_gt_arrow'] += 1
        if has_gt_belt and has_gt_arrow:
            self.debug_stats['images_with_both_gt'] += 1
        self.debug_stats['total_gt_arrows'] += len(gt_arrow_indices)
        
        if len(gt_belt_indices) == 0 or len(gt_arrow_indices) == 0:
            return {'gt_distances': [], 'pred_distances': [], 'errors': [], 
                    'errors_top': [], 'errors_bot': [], 'num_arrows': len(gt_arrow_indices), 'num_belts': len(gt_belt_indices)}
        
        # 选择面积最大的皮带作为主皮带
        belt_areas = [gt_labels['masks'][i].sum() for i in gt_belt_indices]
        main_belt_idx = gt_belt_indices[np.argmax(belt_areas)]
        gt_belt_mask = gt_labels['masks'][main_belt_idx]  # (H_mask, W_mask)
        
        # 提取GT皮带边界
        gt_y_top, gt_y_bot = self.extract_belt_boundaries(gt_belt_mask)
        
        # 模型预测
        results = self.model.predict(
            source=str(img_path),
            imgsz=640,
            conf=0.25,
            iou=0.45,
            verbose=False,
            save=False,
        )
        
        if len(results) == 0:
            return {'gt_distances': [], 'pred_distances': [], 'errors': [], 
                    'errors_top': [], 'errors_bot': [], 'num_arrows': len(gt_arrow_indices), 'num_belts': 1}
        
        r = results[0]
        if r.masks is None:
            return {'gt_distances': [], 'pred_distances': [], 'errors': [], 
                    'errors_top': [], 'errors_bot': [], 'num_arrows': len(gt_arrow_indices), 'num_belts': 1}
        
        pred_boxes = r.boxes.xyxy.cpu().numpy()  # [N, 4]
        pred_cls = r.boxes.cls.cpu().numpy().astype(int)  # [N]
        pred_masks = r.masks.data.cpu().numpy()  # [N, H_mask, W_mask] 或 [N, H, W]
        
        # 如果mask是原图尺寸，需要下采样
        if pred_masks.shape[1] != h_mask:
            pred_masks_resized = []
            for m in pred_masks:
                m_resized = cv2.resize(m.astype(np.uint8), (w_mask, h_mask), interpolation=cv2.INTER_NEAREST)
                pred_masks_resized.append(m_resized > 0.5)
            pred_masks = np.array(pred_masks_resized)
        
        # 分离预测的皮带和箭头
        pred_belt_indices = [i for i, c in enumerate(pred_cls) if c == self.belt_class_id]
        pred_arrow_indices = [i for i, c in enumerate(pred_cls) if c in self.arrow_class_ids]
        
        # 更新预测统计
        has_pred_belt = len(pred_belt_indices) > 0
        has_pred_arrow = len(pred_arrow_indices) > 0
        if has_pred_belt:
            self.debug_stats['images_with_pred_belt'] += 1
        if has_pred_arrow:
            self.debug_stats['images_with_pred_arrow'] += 1
        if has_pred_belt and has_pred_arrow:
            self.debug_stats['images_with_both_pred'] += 1
        self.debug_stats['total_pred_arrows'] += len(pred_arrow_indices)
        
        # 记录没有预测的图片
        if has_gt_belt and not has_pred_belt:
            self.images_no_pred_belt.append(img_path.name)
        if has_gt_arrow and not has_pred_arrow:
            self.images_no_pred_arrow.append(img_path.name)
        
        if len(pred_belt_indices) == 0 or len(pred_arrow_indices) == 0:
            return {'gt_distances': [], 'pred_distances': [], 'errors': [], 
                    'errors_top': [], 'errors_bot': [], 'num_arrows': len(gt_arrow_indices), 'num_belts': 1}
        
        # 选择面积最大的预测皮带
        pred_belt_areas = [pred_masks[i].sum() for i in pred_belt_indices]
        main_pred_belt_idx = pred_belt_indices[np.argmax(pred_belt_areas)]
        pred_belt_mask = pred_masks[main_pred_belt_idx]
        
        # 确保mask是二值的
        if pred_belt_mask.dtype != bool:
            pred_belt_mask = (pred_belt_mask > 0.5).astype(np.uint8)
        else:
            pred_belt_mask = pred_belt_mask.astype(np.uint8)
        
        # 提取预测皮带边界
        pred_y_top, pred_y_bot = self.extract_belt_boundaries(pred_belt_mask)
        
        # 计算GT距离和预测距离
        gt_distances = []
        pred_distances = []
        errors = []
        errors_top = []
        errors_bot = []
        
        # 对每个GT箭头，计算GT距离
        for arrow_idx in gt_arrow_indices:
            gt_arrow_mask = gt_labels['masks'][arrow_idx]
            # 确保mask是二值的
            if gt_arrow_mask.dtype != bool:
                gt_arrow_mask = (gt_arrow_mask > 0.5).astype(np.uint8)
            else:
                gt_arrow_mask = gt_arrow_mask.astype(np.uint8)
            
            gt_tip = self.extract_tip_from_mask(gt_arrow_mask)
            if gt_tip is None:
                self.debug_stats['failed_tip_extraction'] += 1
                continue
            
            tip_x, tip_y = gt_tip
            # 检查tip_x是否在有效范围内
            if tip_x < 0 or tip_x >= len(gt_y_top):
                self.debug_stats['gt_tip_out_of_range'] += 1
                self.debug_stats['failed_boundary_extraction'] += 1
                continue
            dist_top_gt, dist_bot_gt = self.calculate_distance(tip_x, tip_y, gt_y_top, gt_y_bot)
            if dist_top_gt is None or dist_bot_gt is None:
                self.debug_stats['failed_boundary_extraction'] += 1
                continue
            
            gt_distances.append((dist_top_gt, dist_bot_gt))
            
            # 找到最匹配的预测箭头（用IoU匹配）
            best_pred_idx = None
            best_iou = 0.0
            for pred_arrow_idx in pred_arrow_indices:
                pred_arrow_mask = pred_masks[pred_arrow_idx]
                # 确保两个mask尺寸一致
                if pred_arrow_mask.shape != gt_arrow_mask.shape:
                    # 调整预测mask尺寸以匹配GT
                    pred_arrow_mask_resized = cv2.resize(
                        pred_arrow_mask.astype(np.uint8), 
                        (gt_arrow_mask.shape[1], gt_arrow_mask.shape[0]), 
                        interpolation=cv2.INTER_NEAREST
                    ) > 0.5
                else:
                    pred_arrow_mask_resized = (pred_arrow_mask > 0.5) if pred_arrow_mask.dtype != bool else pred_arrow_mask
                
                intersection = (gt_arrow_mask.astype(bool) & pred_arrow_mask_resized.astype(bool)).sum()
                union = (gt_arrow_mask.astype(bool) | pred_arrow_mask_resized.astype(bool)).sum()
                if union > 0:
                    iou = intersection / union
                    if iou > best_iou:
                        best_iou = iou
                        best_pred_idx = pred_arrow_idx
            
            if best_pred_idx is None:
                self.debug_stats['no_pred_match'] += 1
                continue
            
            if best_iou < 0.15:  # IoU阈值（降低到0.15以提高匹配率）
                self.debug_stats['iou_too_low'] += 1
                continue
            
            # 使用原始预测mask（未调整尺寸）提取尖点
            pred_arrow_mask_orig = pred_masks[best_pred_idx]
            if pred_arrow_mask_orig.dtype != bool:
                pred_arrow_mask_orig_binary = (pred_arrow_mask_orig > 0.5).astype(np.uint8)
            else:
                pred_arrow_mask_orig_binary = pred_arrow_mask_orig.astype(np.uint8)
            
            pred_tip = self.extract_tip_from_mask(pred_arrow_mask_orig_binary, pred_boxes[best_pred_idx])
            if pred_tip is not None:
                pred_tip_x, pred_tip_y = pred_tip
                # 检查pred_tip_x是否在有效范围内
                if pred_tip_x < 0 or pred_tip_x >= len(pred_y_top):
                    self.debug_stats['pred_tip_out_of_range'] += 1
                    self.debug_stats['failed_boundary_extraction'] += 1
                    continue
                dist_top_pred, dist_bot_pred = self.calculate_distance(
                    pred_tip_x, pred_tip_y, pred_y_top, pred_y_bot
                )
                if dist_top_pred is not None and dist_bot_pred is not None:
                    pred_distances.append((dist_top_pred, dist_bot_pred))
                    
                    # 计算误差（像素）
                    error_top = abs(dist_top_pred - dist_top_gt)
                    error_bot = abs(dist_bot_pred - dist_bot_gt)
                    error_avg = (error_top + error_bot) / 2.0
                    
                    errors.append(error_avg)
                    errors_top.append(error_top)
                    errors_bot.append(error_bot)
                    self.debug_stats['matched_pairs'] += 1
                else:
                    self.debug_stats['failed_distance_calc'] += 1
            else:
                self.debug_stats['failed_tip_extraction'] += 1
        
        return {
            'gt_distances': gt_distances,
            'pred_distances': pred_distances,
            'errors': errors,
            'errors_top': errors_top,
            'errors_bot': errors_bot,
            'num_arrows': len(gt_arrow_indices),
            'num_belts': 1,
        }
    
    def evaluate_dataset(self, max_images: int = None, save_vis: bool = True, vis_dir: str = "distance_vis"):
        """
        评估整个数据集
        
        Args:
            max_images: 最大评估图像数（None表示全部）
            save_vis: 是否保存可视化结果
            vis_dir: 可视化结果保存目录
        """
        # 获取所有测试图像
        img_files = sorted(list(self.val_img_dir.glob("*.jpg")) + list(self.val_img_dir.glob("*.png")))
        if max_images:
            img_files = img_files[:max_images]
        
        LOGGER.info(f"开始评估，共 {len(img_files)} 张图像...")
        
        vis_dir_path = Path(vis_dir)
        if save_vis:
            vis_dir_path.mkdir(parents=True, exist_ok=True)
        
        # 逐张评估
        for img_path in tqdm(img_files, desc="评估中"):
            label_path = self.val_label_dir / img_path.with_suffix('.txt').name
            
            result = self.evaluate_single_image(img_path, label_path)
            if result is None:
                continue
            
            # 累积结果
            self.results['gt_distances'].extend(result['gt_distances'])
            self.results['pred_distances'].extend(result['pred_distances'])
            self.results['errors'].extend(result['errors'])
            self.results['errors_top'].extend(result['errors_top'])
            self.results['errors_bot'].extend(result['errors_bot'])
            self.results['per_image'].append({
                'img_path': str(img_path),
                'num_arrows': result['num_arrows'],
                'num_belts': result['num_belts'],
                'num_matched': len(result['errors']),
            })
            
            # 保存可视化（可选）
            if save_vis and len(result['errors']) > 0:
                self.visualize_single_image(
                    img_path, label_path,
                    save_path=vis_dir_path / img_path.name,
                    show_gt=True,
                    show_pred=True,
                )
        
        # 打印调试信息
        self.print_debug_info()
        
        # 打印统计结果
        self.print_statistics()
    
    def print_debug_info(self):
        """打印调试信息，帮助定位问题"""
        stats = self.debug_stats
        print("\n" + "="*80)
        print("调试信息（帮助定位问题）")
        print("="*80)
        print(f"总图像数: {stats['total_images']}")
        print(f"\nGT标注统计:")
        print(f"  有GT皮带的图像: {stats['images_with_gt_belt']} / {stats['total_images']}")
        print(f"  有GT箭头的图像: {stats['images_with_gt_arrow']} / {stats['total_images']}")
        print(f"  同时有GT皮带和箭头的图像: {stats['images_with_both_gt']} / {stats['total_images']}")
        print(f"  GT箭头总数: {stats['total_gt_arrows']}")
        print(f"\n预测结果统计:")
        print(f"  有预测皮带的图像: {stats['images_with_pred_belt']} / {stats['total_images']}")
        print(f"  有预测箭头的图像: {stats['images_with_pred_arrow']} / {stats['total_images']}")
        print(f"  同时有预测皮带和箭头的图像: {stats['images_with_both_pred']} / {stats['total_images']}")
        print(f"  预测箭头总数: {stats['total_pred_arrows']}")
        
        # 显示没有预测的图片
        if len(self.images_no_pred_belt) > 0:
            print(f"\n⚠️ 有GT皮带但没有预测皮带的图片 ({len(self.images_no_pred_belt)}张):")
            for img_name in self.images_no_pred_belt[:10]:  # 只显示前10张
                print(f"   - {img_name}")
            if len(self.images_no_pred_belt) > 10:
                print(f"   ... 还有{len(self.images_no_pred_belt) - 10}张")
        
        if len(self.images_no_pred_arrow) > 0:
            print(f"\n⚠️ 有GT箭头但没有预测箭头的图片 ({len(self.images_no_pred_arrow)}张):")
            for img_name in self.images_no_pred_arrow[:10]:  # 只显示前10张
                print(f"   - {img_name}")
            if len(self.images_no_pred_arrow) > 10:
                print(f"   ... 还有{len(self.images_no_pred_arrow) - 10}张")
        
        print(f"\n匹配和计算统计:")
        print(f"  成功匹配的箭头-皮带对: {stats['matched_pairs']}")
        print(f"  尖点提取失败次数: {stats['failed_tip_extraction']}")
        print(f"  边界提取失败次数: {stats['failed_boundary_extraction']}")
        print(f"  距离计算失败次数: {stats['failed_distance_calc']}")
        print(f"  IoU太低（<0.15）: {stats['iou_too_low']}")
        print(f"  没有匹配的预测箭头: {stats['no_pred_match']}")
        print(f"  GT尖点超出范围: {stats['gt_tip_out_of_range']}")
        print(f"  预测尖点超出范围: {stats['pred_tip_out_of_range']}")
        print("="*80)
        
        # 给出诊断建议
        if stats['images_with_both_gt'] == 0:
            print("\n⚠️ 诊断: 没有图像同时包含GT皮带和箭头，请检查标注文件！")
        elif stats['images_with_both_pred'] == 0:
            print("\n⚠️ 诊断: 模型没有预测出同时包含皮带和箭头，可能是:")
            print("   1. 模型置信度阈值太高（当前conf=0.25），尝试降低")
            print("   2. 模型训练不充分")
            print("   3. 测试集与训练集分布差异大")
        elif stats['matched_pairs'] == 0:
            print("\n⚠️ 诊断: 有预测结果但匹配失败，可能是:")
            if stats['iou_too_low'] > 0:
                print(f"   1. IoU阈值太高（当前0.15），有{stats['iou_too_low']}个箭头IoU<0.15，建议进一步降低阈值到0.1")
            if stats['no_pred_match'] > 0:
                print(f"   2. 有{stats['no_pred_match']}个GT箭头没有找到匹配的预测箭头，可能是预测质量差或类别不匹配")
            if stats['gt_tip_out_of_range'] > 0:
                print(f"   3. 有{stats['gt_tip_out_of_range']}个GT尖点超出mask范围，可能是mask尺寸问题")
            if stats['pred_tip_out_of_range'] > 0:
                print(f"   4. 有{stats['pred_tip_out_of_range']}个预测尖点超出mask范围，可能是mask尺寸问题")
            if stats['failed_boundary_extraction'] > 0:
                print(f"   5. 有{stats['failed_boundary_extraction']}次边界提取失败，可能是皮带mask不连续或尖点坐标问题")
            if stats['iou_too_low'] == 0 and stats['no_pred_match'] == 0:
                print("   1. IoU阈值太高（当前0.3），预测质量不够")
                print("   2. 类别ID不匹配，检查arrow_class_ids配置")
                print("   3. 预测框/ mask质量差")
        print()
    
    def print_statistics(self):
        """打印统计结果"""
        errors = np.array(self.results['errors'])
        errors_top = np.array(self.results['errors_top'])
        errors_bot = np.array(self.results['errors_bot'])
        
        if len(errors) == 0:
            LOGGER.warning("⚠️ 没有有效的距离误差数据！")
            return
        
        # 转换为毫米
        errors_mm = errors * self.scale_mm_per_pixel
        errors_top_mm = errors_top * self.scale_mm_per_pixel
        errors_bot_mm = errors_bot * self.scale_mm_per_pixel
        
        print("\n" + "="*80)
        print("距离误差评估结果")
        print("="*80)
        print(f"总评估样本数: {len(errors)} 个箭头-皮带对")
        print(f"总图像数: {len(self.results['per_image'])} 张")
        print(f"\n平均距离误差 (MDE):")
        print(f"  平均误差: {errors_mm.mean():.2f} mm")
        print(f"  中位数误差: {np.median(errors_mm):.2f} mm")
        print(f"  95%分位数误差: {np.percentile(errors_mm, 95):.2f} mm")
        print(f"  最大误差: {errors_mm.max():.2f} mm")
        print(f"\n到上缘距离误差:")
        print(f"  平均: {errors_top_mm.mean():.2f} mm")
        print(f"  95%分位数: {np.percentile(errors_top_mm, 95):.2f} mm")
        print(f"\n到下缘距离误差:")
        print(f"  平均: {errors_bot_mm.mean():.2f} mm")
        print(f"  95%分位数: {np.percentile(errors_bot_mm, 95):.2f} mm")
        print(f"\n精度统计:")
        print(f"  误差 < 5mm: {(errors_mm < 5).sum()} / {len(errors_mm)} ({100*(errors_mm < 5).mean():.1f}%)")
        print(f"  误差 < 10mm: {(errors_mm < 10).sum()} / {len(errors_mm)} ({100*(errors_mm < 10).mean():.1f}%)")
        print(f"  误差 < 20mm: {(errors_mm < 20).sum()} / {len(errors_mm)} ({100*(errors_mm < 20).mean():.1f}%)")
        print("="*80)
        
        # 保存详细结果到CSV（包含GT距离、预测距离和误差）
        if pd is not None:
            # 提取GT距离和预测距离（转换为毫米）
            gt_distances_mm = []
            pred_distances_mm = []
            gt_dist_top_mm = []
            gt_dist_bot_mm = []
            pred_dist_top_mm = []
            pred_dist_bot_mm = []
            
            for gt_dist, pred_dist in zip(self.results['gt_distances'], self.results['pred_distances']):
                if gt_dist and pred_dist:
                    dist_top_gt, dist_bot_gt = gt_dist
                    dist_top_pred, dist_bot_pred = pred_dist
                    # 转换为毫米
                    gt_dist_top_mm.append(dist_top_gt * self.scale_mm_per_pixel)
                    gt_dist_bot_mm.append(dist_bot_gt * self.scale_mm_per_pixel)
                    pred_dist_top_mm.append(dist_top_pred * self.scale_mm_per_pixel)
                    pred_dist_bot_mm.append(dist_bot_pred * self.scale_mm_per_pixel)
                    # 平均距离（上下缘的平均）
                    gt_distances_mm.append((dist_top_gt + dist_bot_gt) / 2.0 * self.scale_mm_per_pixel)
                    pred_distances_mm.append((dist_top_pred + dist_bot_pred) / 2.0 * self.scale_mm_per_pixel)
            
            df = pd.DataFrame({
                'gt_dist_top_mm': gt_dist_top_mm,
                'gt_dist_bot_mm': gt_dist_bot_mm,
                'gt_dist_avg_mm': gt_distances_mm,
                'pred_dist_top_mm': pred_dist_top_mm,
                'pred_dist_bot_mm': pred_dist_bot_mm,
                'pred_dist_avg_mm': pred_distances_mm,
                'error_top_mm': errors_top_mm,
                'error_bot_mm': errors_bot_mm,
                'error_avg_mm': errors_mm,
                'error_pixel': errors,
            })
            csv_path = 'distance_error_results.csv'
            df.to_csv(csv_path, index=False, encoding='utf-8-sig')  # 使用utf-8-sig以支持Excel打开
            print(f"\n详细结果已保存到: {csv_path}")
            print(f"  - 包含 {len(df)} 条记录")
            print(f"  - 列：GT距离（上/下/平均）、预测距离（上/下/平均）、误差（上/下/平均）")
            print(f"  - 可用Excel打开查看")
        else:
            print(f"\n提示: 安装pandas可保存详细结果到CSV: pip install pandas")
    
    def visualize_result(self, img_path: Path, result: dict, save_path: Path):
        """
        可视化单张图像的结果：画出箭头、皮带、距离线和标注
        
        注意：这个函数需要完整的预测结果，需要在evaluate_single_image中保存更多信息
        这里提供一个简化版本，实际使用时需要传入完整的预测结果
        """
        pass
    
    def visualize_single_image(
        self,
        img_path: Path,
        label_path: Path,
        save_path: Path = None,
        show_gt: bool = True,
        show_pred: bool = True,
    ):
        """
        可视化单张图像的完整结果（包括GT和预测）
        
        Args:
            img_path: 图像路径
            label_path: 标注路径
            save_path: 保存路径（如果为None，则显示）
            show_gt: 是否显示GT
            show_pred: 是否显示预测
        """
        # 读取图像
        img = cv2.imread(str(img_path))
        if img is None:
            return
        
        h, w = img.shape[:2]
        h_mask, w_mask = h // self.mask_ratio, w // self.mask_ratio
        
        # 创建可视化图像
        vis_img = img.copy()
        
        # 添加图例说明（左上角）
        legend_y = 30
        cv2.rectangle(vis_img, (10, 10), (300, 120), (0, 0, 0), -1)  # 黑色背景
        cv2.rectangle(vis_img, (10, 10), (300, 120), (255, 255, 255), 2)  # 白色边框
        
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
        gt_labels = self.load_yolo_label(label_path, (h, w))
        gt_belt_indices = [i for i, c in enumerate(gt_labels['cls']) if c == self.belt_class_id]
        gt_arrow_indices = [i for i, c in enumerate(gt_labels['cls']) if c in self.arrow_class_ids]
        
        if len(gt_belt_indices) == 0 or len(gt_arrow_indices) == 0:
            return
        
        # 选择主皮带
        belt_areas = [gt_labels['masks'][i].sum() for i in gt_belt_indices]
        main_belt_idx = gt_belt_indices[np.argmax(belt_areas)]
        gt_belt_mask = gt_labels['masks'][main_belt_idx]
        
        # 提取GT皮带边界（原图尺寸）
        gt_belt_mask_full = cv2.resize(gt_belt_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        gt_y_top_full, gt_y_bot_full = self.extract_belt_boundaries(gt_belt_mask_full)
        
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
            return
        
        # 选择主预测皮带
        pred_belt_areas = [pred_masks[i].sum() for i in pred_belt_indices]
        main_pred_belt_idx = pred_belt_indices[np.argmax(pred_belt_areas)]
        pred_belt_mask = pred_masks[main_pred_belt_idx]
        
        # 提取预测皮带边界
        pred_y_top_full, pred_y_bot_full = self.extract_belt_boundaries(pred_belt_mask)
        
        # 绘制GT（绿色）
        if show_gt:
            for arrow_idx in gt_arrow_indices:
                gt_arrow_mask_full = cv2.resize(
                    gt_labels['masks'][arrow_idx].astype(np.uint8),
                    (w, h),
                    interpolation=cv2.INTER_NEAREST
                )
                gt_tip = self.extract_tip_from_mask(gt_arrow_mask_full)
                if gt_tip is None:
                    continue
                
                tip_x, tip_y = gt_tip
                dist_top_gt, dist_bot_gt = self.calculate_distance(
                    tip_x, tip_y, gt_y_top_full, gt_y_bot_full
                )
                
                if dist_top_gt is not None and dist_bot_gt is not None:
                    # 获取边界y坐标（如果当前列没有，使用附近查找的结果）
                    y_top_val = gt_y_top_full[tip_x] if tip_x < len(gt_y_top_full) and gt_y_top_full[tip_x] >= 0 else None
                    y_bot_val = gt_y_bot_full[tip_x] if tip_x < len(gt_y_bot_full) and gt_y_bot_full[tip_x] >= 0 else None
                    
                    # 如果当前列没有边界，尝试查找
                    if y_top_val is None or y_bot_val is None:
                        valid_cols = np.where((gt_y_top_full >= 0) & (gt_y_bot_full >= 0))[0]
                        if len(valid_cols) > 0:
                            nearest_col = valid_cols[np.argmin(np.abs(valid_cols - tip_x))]
                            y_top_val = gt_y_top_full[nearest_col]
                            y_bot_val = gt_y_bot_full[nearest_col]
                            # 更新tip_x为最近的列，以便线条正确连接
                            tip_x_for_line = nearest_col
                        else:
                            continue
                    else:
                        tip_x_for_line = tip_x
                    
                    # 绘制GT距离线（绿色，从箭头尖点到皮带边界）
                    # 上缘距离线
                    cv2.line(vis_img, (tip_x_for_line, tip_y), (tip_x_for_line, y_top_val), (0, 255, 0), 3)
                    # 下缘距离线
                    cv2.line(vis_img, (tip_x_for_line, tip_y), (tip_x_for_line, y_bot_val), (0, 255, 0), 3)
                    
                    # 在皮带边界处绘制标记点
                    cv2.circle(vis_img, (tip_x_for_line, y_top_val), 4, (0, 255, 0), -1)
                    cv2.circle(vis_img, (tip_x_for_line, y_bot_val), 4, (0, 255, 0), -1)
                    
                    # 标注GT距离（绿色文字，带背景）
                    dist_top_mm = dist_top_gt * self.scale_mm_per_pixel
                    dist_bot_mm = dist_bot_gt * self.scale_mm_per_pixel
                    
                    text_top = f"GT: {dist_top_mm:.1f}mm (上缘)"
                    text_bot = f"GT: {dist_bot_mm:.1f}mm (下缘)"
                    
                    # 绘制文字背景（半透明绿色）
                    (text_w_top, text_h_top), _ = cv2.getTextSize(text_top, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    (text_w_bot, text_h_bot), _ = cv2.getTextSize(text_bot, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    
                    overlay = vis_img.copy()
                    cv2.rectangle(overlay, (tip_x_for_line + 3, y_top_val - text_h_top - 8), 
                                (tip_x_for_line + text_w_top + 8, y_top_val - 2), (0, 255, 0), -1)
                    cv2.rectangle(overlay, (tip_x_for_line + 3, y_bot_val + 2), 
                                (tip_x_for_line + text_w_bot + 8, y_bot_val + text_h_bot + 7), (0, 255, 0), -1)
                    cv2.addWeighted(overlay, 0.6, vis_img, 0.4, 0, vis_img)
                    
                    cv2.putText(
                        vis_img, text_top,
                        (tip_x_for_line + 5, y_top_val - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2
                    )
                    cv2.putText(
                        vis_img, text_bot,
                        (tip_x_for_line + 5, y_bot_val + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2
                    )
                    
                    # 绘制GT尖点（绿色圆点，更大更明显）
                    cv2.circle(vis_img, (tip_x, tip_y), 8, (0, 255, 0), -1)
                    cv2.circle(vis_img, (tip_x, tip_y), 10, (0, 255, 0), 2)
                    cv2.putText(vis_img, "GT", (tip_x - 10, tip_y - 12), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # 绘制预测（红色/蓝色）
        if show_pred:
            for pred_arrow_idx in pred_arrow_indices:
                pred_arrow_mask = pred_masks[pred_arrow_idx]
                pred_tip = self.extract_tip_from_mask(pred_arrow_mask, pred_boxes[pred_arrow_idx])
                if pred_tip is None:
                    continue
                
                pred_tip_x, pred_tip_y = pred_tip
                # 检查pred_tip_x是否在有效范围内
                if pred_tip_x < 0 or pred_tip_x >= len(pred_y_top_full):
                    continue
                    
                dist_top_pred, dist_bot_pred = self.calculate_distance(
                    pred_tip_x, pred_tip_y, pred_y_top_full, pred_y_bot_full
                )
                
                if dist_top_pred is not None and dist_bot_pred is not None:
                    # 获取边界y坐标
                    y_top_val = pred_y_top_full[pred_tip_x] if pred_y_top_full[pred_tip_x] >= 0 else None
                    y_bot_val = pred_y_bot_full[pred_tip_x] if pred_y_bot_full[pred_tip_x] >= 0 else None
                    
                    # 如果当前列没有边界，尝试查找
                    if y_top_val is None or y_bot_val is None:
                        valid_cols = np.where((pred_y_top_full >= 0) & (pred_y_bot_full >= 0))[0]
                        if len(valid_cols) > 0:
                            nearest_col = valid_cols[np.argmin(np.abs(valid_cols - pred_tip_x))]
                            y_top_val = pred_y_top_full[nearest_col]
                            y_bot_val = pred_y_bot_full[nearest_col]
                            # 更新pred_tip_x为最近的列，以便线条正确连接
                            pred_tip_x_for_line = nearest_col
                        else:
                            continue
                    else:
                        pred_tip_x_for_line = pred_tip_x
                    
                    # 绘制预测距离线（红色，从箭头尖点到皮带边界）
                    # 上缘距离线
                    cv2.line(vis_img, (pred_tip_x_for_line, pred_tip_y), (pred_tip_x_for_line, y_top_val), (0, 0, 255), 3)
                    # 下缘距离线
                    cv2.line(vis_img, (pred_tip_x_for_line, pred_tip_y), (pred_tip_x_for_line, y_bot_val), (255, 0, 0), 3)
                    
                    # 在皮带边界处绘制标记点
                    cv2.circle(vis_img, (pred_tip_x_for_line, y_top_val), 4, (0, 0, 255), -1)
                    cv2.circle(vis_img, (pred_tip_x_for_line, y_bot_val), 4, (255, 0, 0), -1)
                    
                    # 标注预测距离（红色/蓝色文字，带背景）
                    dist_top_mm = dist_top_pred * self.scale_mm_per_pixel
                    dist_bot_mm = dist_bot_pred * self.scale_mm_per_pixel
                    
                    text_top = f"Pred: {dist_top_mm:.1f}mm (上缘)"
                    text_bot = f"Pred: {dist_bot_mm:.1f}mm (下缘)"
                    
                    # 绘制文字背景（半透明红色/蓝色）
                    (text_w_top, text_h_top), _ = cv2.getTextSize(text_top, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    (text_w_bot, text_h_bot), _ = cv2.getTextSize(text_bot, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    
                    overlay = vis_img.copy()
                    cv2.rectangle(overlay, (pred_tip_x_for_line + 3, y_top_val - text_h_top - 8), 
                                (pred_tip_x_for_line + text_w_top + 8, y_top_val - 2), (0, 0, 255), -1)
                    cv2.rectangle(overlay, (pred_tip_x_for_line + 3, y_bot_val + 2), 
                                (pred_tip_x_for_line + text_w_bot + 8, y_bot_val + text_h_bot + 7), (255, 0, 0), -1)
                    cv2.addWeighted(overlay, 0.6, vis_img, 0.4, 0, vis_img)
                    
                    cv2.putText(
                        vis_img, text_top,
                        (pred_tip_x_for_line + 5, y_top_val - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
                    )
                    cv2.putText(
                        vis_img, text_bot,
                        (pred_tip_x_for_line + 5, y_bot_val + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
                    )
                    
                    # 绘制预测尖点（红色圆点，更大更明显）
                    cv2.circle(vis_img, (pred_tip_x, pred_tip_y), 8, (0, 0, 255), -1)
                    cv2.circle(vis_img, (pred_tip_x, pred_tip_y), 10, (0, 0, 255), 2)
                    cv2.putText(vis_img, "Pred", (pred_tip_x - 15, pred_tip_y - 12), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        
        # 保存或显示
        if save_path:
            cv2.imwrite(str(save_path), vis_img)
        else:
            cv2.imshow("Distance Visualization", vis_img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()


def quick_check_single_image(img_path: str, label_path: str, model_path: str, data_yaml: str):
    """
    快速检查单张图像，用于调试
    
    Usage:
        quick_check_single_image(
            "path/to/image.jpg",
            "path/to/label.txt",
            "path/to/model.pt",
            "path/to/data.yaml"
        )
    """
    evaluator = DistanceEvaluator(
        model_path=model_path,
        data_yaml=data_yaml,
        belt_class_id=0,
        arrow_class_ids=[2, 3, 4, 6],
        scale_mm_per_pixel=0.5,
        device="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    
    result = evaluator.evaluate_single_image(Path(img_path), Path(label_path))
    print("\n单张图像检查结果:")
    print(f"  GT箭头数: {result['num_arrows']}")
    print(f"  GT皮带数: {result['num_belts']}")
    print(f"  成功匹配对数: {len(result['errors'])}")
    if len(result['errors']) > 0:
        print(f"  距离误差: {np.array(result['errors']) * evaluator.scale_mm_per_pixel}")
    
    # 可视化
    evaluator.visualize_single_image(
        Path(img_path),
        Path(label_path),
        save_path=Path("debug_vis.jpg"),
        show_gt=True,
        show_pred=True,
    )
    print("\n可视化结果已保存到: debug_vis.jpg")


if __name__ == "__main__":
    # ========== 配置参数 ==========
    MODEL_PATH = "D:/yolosegment/runs/segment/efficientrep_finetune_50ep2/weights/best.pt"  # 修改为你的模型路径
    DATA_YAML = r"D:/yolosegment/pro_case/data.yaml"  # 修改为你的数据配置文件路径
    SCALE_MM_PER_PIXEL = 0.5  # ⚠️ 重要：需要根据实际标定设置！这是像素到毫米的换算系数
    
    # ========== 创建评估器 ==========
    evaluator = DistanceEvaluator(
        model_path=MODEL_PATH,
        data_yaml=DATA_YAML,
        belt_class_id=0,  # belt
        arrow_class_ids=[2, 3, 4, 6],  # tagb, tags, tagyel, tagfm
        scale_mm_per_pixel=SCALE_MM_PER_PIXEL,
        device="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    
    # ========== 开始评估 ==========
    evaluator.evaluate_dataset(
        max_images=None,  # None表示评估全部，也可以设置如100来快速测试
        save_vis=True,   # 是否保存可视化结果
        vis_dir="distance_visualization",  # 可视化结果保存目录
    )

