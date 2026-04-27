# train_with_improvements.py
# 使用改进版YOLOv8-seg训练脚本（Dice+Boundary损失、尖点偏移回归、皮带专用proto、距离感知损失）
import sys
from pathlib import Path

# 添加本地代码路径到Python路径的最前面
# 替换为你的实际项目路径
local_ultralytics_path = Path(__file__).parent  # 项目根目录
sys.path.insert(0, str(local_ultralytics_path))

import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO


if __name__ == "__main__":   
    # ⚠️ 重要：必须使用YAML配置文件，而不是.pt文件
    # 使用YAML会创建新的模型结构，会使用我们修改后的Segment模块（包含尖点偏移和皮带专用proto）
    # 如果使用.pt文件，模型结构是固定的，不会使用新的模块
    
    # ========== 使用改进版YOLOv8-seg模型 ==========
    # 使用YAML配置文件创建模型（会使用新的Segment模块）
    model = YOLO('cfg/models/v8/yolov8-seg.yaml')
    # 或者使用EfficientRep版本（如果已修改）
    # model = YOLO('D:/yolosegment/ultralytics/cfg/models/v8/yolov8-efficientrep.yaml')
    
    # ========== 配置类别信息和损失权重（重要！）==========
    # 这些参数会在train()调用时传递给trainer，trainer会设置model.args
    # 根据你的数据集类别：['belt', 'coal', 'tagb', 'tags', 'tagyel', 'roller', 'tagfm']
    # 注意：这些参数会通过train()的kwargs传递，最终设置到model.args中
    custom_args = {
        # 类别配置
        'belt_class_name': "belt",  # 皮带类别名称
        'arrow_class_names': ["tagb", "tags", "tagyel", "tagfm"],  # 所有tag类别（箭头类别）
        
        # 损失权重配置（可根据需要调整）
        'lambda_seg': 1.0,      # 分割损失权重
        'lambda_dice': 0.5,     # Dice损失权重
        'lambda_boundary': 0.3, # Boundary损失权重
        'lambda_tip': 0.5,      # 尖点偏移损失权重
        'lambda_dist': 0.2,     # 距离感知损失权重
    }
    
    print("=" * 60)
    print("配置信息：")
    print(f"  皮带类别: {custom_args['belt_class_name']}")
    print(f"  箭头类别: {custom_args['arrow_class_names']}")
    print(f"  损失权重: lambda_seg={custom_args['lambda_seg']}, lambda_dice={custom_args['lambda_dice']}, "
          f"lambda_boundary={custom_args['lambda_boundary']}, lambda_tip={custom_args['lambda_tip']}, "
          f"lambda_dist={custom_args['lambda_dist']}")
    print("=" * 60)
    
    # ========== 加载预训练权重（推荐）==========
    # 加载预训练权重，系统会自动匹配能匹配的层
    # 注意：
    # - Segment模块结构改变了（添加了尖点偏移分支和皮带专用proto），但大部分层可以匹配
    # - 系统会自动匹配所有Conv层、BatchNorm层等能匹配的层
    # - 新增的层（尖点偏移分支、皮带专用proto）会随机初始化
    
    # ========== 预训练权重选择建议 ==========
    # yolov8n-seg.pt (推荐)：
    #   - 参数量：3.2M，FLOPs：12.6G
    #   - 速度快，适合实时部署（RK3588上可达20+ FPS）
    #   - 适合你的需求：保持实时性 + 精度提升
    # 
    # yolov8s-seg.pt：
    #   - 参数量：11.8M，FLOPs：42.6G
    #   - 精度更高，但速度较慢（RK3588上可能只有10-15 FPS）
    #   - 如果对精度要求极高且不介意速度，可以考虑
    #
    # 建议：使用yolov8n-seg.pt，因为：
    #   1. 你需要保持实时性（20 FPS）
    #   2. 你的改进（Dice+Boundary损失、尖点回归等）已经能显著提升精度
    #   3. nano版本配合改进，可以在保持速度的同时获得更好的精度
    
    print("正在加载预训练权重...")
    try:
        # 推荐使用yolov8n-seg.pt（保持实时性）
        model.load('yolov8n-seg.pt')
        print("✅ 预训练权重加载完成（yolov8n-seg.pt）！")
        print("   系统已自动匹配能匹配的层。")
        print("   新增的尖点偏移分支和皮带专用proto分支将随机初始化。")
        print("   💡 提示：使用nano版本可以保持实时性（~20 FPS），配合改进可获得更好的精度。")
    except Exception as e:
        print(f"⚠️ 预训练权重加载失败: {e}")
        print("将从头开始训练...")
        print("💡 如果yolov8n-seg.pt不存在，可以尝试：")
        print("   - 下载：https://github.com/ultralytics/assets/releases")
        print("   - 或使用yolov8s-seg.pt（精度更高但速度较慢）")
    
    # ========== 备选：在train()中使用pretrained参数 ==========
    # 如果你不想手动加载，也可以在train()中指定pretrained参数
    # model.train(
    #     data=r"D:/yolosegment/pro_case/data.yaml",
    #     pretrained='yolov8n-seg.pt',  # 推荐：保持实时性
    #     # pretrained='yolov8s-seg.pt',  # 备选：更高精度但速度较慢
    #     ...
    # )
    
    # ========== 如果想尝试yolov8s-seg.pt ==========
    # 如果对精度要求极高且不介意速度，可以取消下面的注释：
    # try:
    #     model.load('yolov8s-seg.pt')
    #     print("✅ 使用yolov8s-seg.pt（更高精度，但速度较慢）")
    # except:
    #     print("⚠️ yolov8s-seg.pt不存在，使用yolov8n-seg.pt")
    #     model.load('yolov8n-seg.pt')
    
    # ========== 开始训练 ==========
    # 将所有自定义参数合并到train()的参数中
    train_args = {
        'data': r"D:/yolosegment/pro_case/data.yaml",
        'epochs': 150,
        'imgsz': 640,
        'batch': 8,
        'device': 0,
        'name': "yolov8_seg_improved_dice_boundary_tip_dist",  # 修改名称以区分改进版本
        'workers': 0,
        'cache': False,
        'lr0': 0.001,
        'weight_decay': 0.0005,

        # === 数据增强参数（每个只写一次）===
        'fliplr': 0.5,  # 水平翻转
        'flipud': 0.0,  # 垂直翻转
        'mosaic': 1.0,  # Mosaic 概率（建议保留 1.0）
        'mixup': 0.2,  # MixUp 概率（0～0.2 足够）
        'hsv_h': 0.015,  # 色调
        'hsv_s': 0.7,  # 饱和度
        'hsv_v': 0.4,  # 亮度
        'degrees': 10.0,  # 旋转 ±10°
        'translate': 0.1,  # 平移 10%
        'scale': 0.5,  # 缩放 0.5～1.5x
        'shear': 0.0,  # 剪切（一般不用）
        'perspective': 0.0,  # 透视（一般不用）
        'verbose': True,
        'plots': True,
    }
    
    # 合并自定义参数
    train_args.update(custom_args)
    
    # 开始训练
    model.train(**train_args)
    
    print("✅ 训练完成！")
    print("   模型已使用以下改进：")
    print("   - Dice损失 + Boundary损失（提升分割边界精度）")
    print("   - 箭头尖点偏移回归分支（直接优化尖点定位）")
    print("   - 皮带专用proto分支（提升皮带mask质量）")
    print("   - 距离感知损失（端到端优化距离误差）")

