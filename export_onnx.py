# 此脚本需在 YOLOv5 官方仓库目录下运行，或确保 yolov5 模块可导入
import torch
import sys
import os
import shutil

# 如果脚本在 yolov5 同级目录，则加入路径
if os.path.exists('./yolov5'):
    sys.path.append('./yolov5')

# 使用 ultralytics 包导出 YOLOv5 到 ONNX
from ultralytics import YOLO

model = None

# 方案二：使用 ultralytics 加载（首选）
try:
    print("尝试方案二：使用 ultralytics 加载模型...")
    model = YOLO('yolov5s.pt')
    print("方案二加载成功！")
except Exception as e:
    print(f"方案二加载失败：{e}")
    
    # 方案三：使用 torch.hub 加载（备选）
    try:
        print("尝试方案三：使用 torch.hub 加载模型...")
        model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)
        print("方案三加载成功！")
    except Exception as e2:
        print(f"方案三加载失败：{e2}")

# 如果两种方案都失败，提示手动下载
if model is None:
    print("\n自动下载失败，请手动下载 yolov5s.pt 权重文件:")
    print("1. 访问：https://gitee.com/mirrors/yolov5/releases/download/v7.0/yolov5s.pt")
    print("2. 保存到当前目录：C:\\Users\\JZD\\Desktop\\YoloLearn\\python\\yolov5s.pt")
    print("3. 重新运行此脚本")
    exit(1)

# 使用 ultralytics 内置的 export 方法导出为 ONNX
try:
    results = model.export(format='onnx', opset=12, dynamic=True)
    print(f"ONNX 模型已导出：{results}")
except Exception as e:
    print(f"模型导出失败：{e}")
    exit(1)

# 【修复点】提前定义 src_path，确保在 else 分支中也可访问
src_path = results if isinstance(results, str) else str(results)

# 新增：自动复制到 C# 程序目录
csharp_output_dir = r"c:\Users\JZD\Desktop\YoloLearn\csharp\YoloCsharpInference\bin\Debug\net10.0"

if os.path.exists(csharp_output_dir):
    dst_path = os.path.join(csharp_output_dir, "yolov5s.onnx")
    # 增加源文件存在性检查
    if os.path.exists(src_path):
        shutil.copy2(src_path, dst_path)
        print(f"\n✓ 模型已自动复制到 C# 程序目录：{dst_path}")
    else:
        print(f"\n⚠ 源模型文件不存在：{src_path}")
else:
    print(f"\n⚠ 未找到 C# 输出目录，请手动复制模型文件")
    print(f"   从：{src_path}")
    print(f"   到：{csharp_output_dir}")