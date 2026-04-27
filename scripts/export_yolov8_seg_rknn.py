# export_yolov8_seg_rknn.py
import os
from rknn.api import RKNN

ONNX_MODEL = 'best.onnx'          # 确保这是你导出的 ONNX 文件
RKNN_MODEL = 'yolov8n-seg.rknn'
DATASET = 'dataset.txt'         # 用于校准的图像路径列表

def main():
    rknn = RKNN(verbose=True)

    print('--> Config model')
    # 针对 RK3588 + YOLOv8-seg 的推荐配置
    rknn.config(
        mean_values=[[0, 0, 0]],
        std_values=[[255, 255, 255]],
        target_platform='rk3588',           # 必须指定为 rk3588
        optimization_level=3,               # 最高优化
        quantize_algorithm='mmse',          # 更稳定的量化算法
        quant_img_RGB2BGR=True,             # OpenCV 是 BGR，ONNX 输入是 RGB，需转换
        input_size_list=[[3, 640, 640]],    # 显式指定输入 shape（避免 auto 推断错误）
        model_pruning=True                  # 启用剪枝（可选，通常提升 NPU 效率）
    )
    print('done')

    # Load ONNX model
    print('--> Loading ONNX model')
    ret = rknn.load_onnx(model=ONNX_MODEL)
    if ret != 0:
        print('Load ONNX failed!')
        exit(ret)
    print('done')

    # Build RKNN model
    print('--> Building RKNN model')
    ret = rknn.build(
        do_quantization=True,   # 启用 INT8 量化（大幅提升 RK3588 性能）
        dataset=DATASET,        # 必须提供，否则无法量化
        pre_compile=False       # 不预编译，保持通用性
    )
    if ret != 0:
        print('Build RKNN failed!')
        exit(ret)
    print('done')

    # Export RKNN model
    print('--> Exporting RKNN model')
    ret = rknn.export_rknn(RKNN_MODEL)
    if ret != 0:
        print('Export RKNN failed!')
        exit(ret)
    print(f'done. Model saved as {RKNN_MODEL}')

    rknn.release()

if __name__ == '__main__':
    main()