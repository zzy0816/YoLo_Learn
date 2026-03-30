using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Microsoft.ML.OnnxRuntime;
using OpenCvSharp;

namespace YoloCsharpInference
{
    class Program
    {
        static void Main(string[] args)
        {
            // 获取程序运行目录（编译输出目录）
            string baseDir = AppDomain.CurrentDomain.BaseDirectory;

            // 动态查找 YoloLearn 根目录（与之前相同）
            string projectRoot = baseDir;
            bool foundRoot = false;
            for (int i = 0; i < 10; i++)
            {
                if (Path.GetFileName(projectRoot) == "YoloLearn")
                {
                    foundRoot = true;
                    break;
                }
                string? parent = Path.GetDirectoryName(projectRoot);
                if (parent == null) break;
                projectRoot = parent;
            }
            if (!foundRoot)
            {
                Console.WriteLine("[警告] 未自动找到项目根目录，使用程序运行目录。");
                projectRoot = @"C:\Users\JZD\Desktop\YoloLearn";
            }

            string modelPath = Path.Combine(projectRoot, "csharp", "YoloCsharpInference", "yolov5su.onnx");
            string imagePath = Path.Combine(projectRoot, @"test_images\bus.jpg");

            // 检查文件是否存在
            if (!File.Exists(modelPath))
            {
                Console.WriteLine("========================================");
                Console.WriteLine("错误：模型文件不存在！");
                Console.WriteLine($"期望路径：{modelPath}");
                Console.WriteLine($"\n当前程序目录：{baseDir}");
                Console.WriteLine($"\n项目根目录：{projectRoot}");
                Console.WriteLine($"\n请运行 Python 导出脚本生成模型文件。");
                Console.WriteLine("========================================");
                Console.Read();
                return;
            }

            if (!File.Exists(imagePath))
            {
                Console.WriteLine("========================================");
                Console.WriteLine("错误：图像文件不存在！");
                Console.WriteLine($"期望路径：{imagePath}");
                Console.Read();
                return;
            }

            // 1. 加载 ONNX 模型
            using var session = new InferenceSession(modelPath);

            // 2. 读取图像并预处理
            using var src = Cv2.ImRead(imagePath);
            var (inputTensor, originalWidth, originalHeight, scale, padW, padH) = ImageUtils.Preprocess(src);

            // 3. 准备输入
            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("images", inputTensor)
            };

            // 4. 运行推理
            using var results = session.Run(inputs);
            var output = results.First().AsTensor<float>();

            // 5. 解析输出
            float confThreshold = 0.25f;
            float nmsThreshold = 0.45f;
            var detections = YoloParser.ParseOutput(output, originalWidth, originalHeight, scale, padW, padH, confThreshold, nmsThreshold);
            Console.WriteLine($"检测到 {detections.Count} 个目标");

            // 6. 绘制结果并保存
            ImageUtils.DrawDetections(src, detections);
            Cv2.ImWrite("result.jpg", src);
            Console.WriteLine("检测完成，结果已保存为 result.jpg");

            foreach (var d in detections)
            {
                Console.WriteLine($"类别：{d.ClassId}, 置信度：{d.Confidence:F2}, 边界框：[{d.Box.X}, {d.Box.Y}, {d.Box.Width}, {d.Box.Height}]");
            }

            Console.WriteLine("\n按任意键退出程序...");
            Console.Read();
        }
    }
}
