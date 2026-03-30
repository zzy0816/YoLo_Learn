// using System;
// using System.Collections.Generic;
// using System.IO;
// using System.Linq;
// using System.Runtime.InteropServices;
// using Microsoft.ML.OnnxRuntime;
// using Microsoft.ML.OnnxRuntime.Tensors;
// using OpenCvSharp;

// namespace YoloCsharpInference
// {
//     class Program
//     {
//         static void Main(string[] args)
//         {
//             // 获取程序运行目录（编译输出目录）
//             string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            
//             // 2. 动态查找 YoloLearn 根目录
//             string projectRoot = baseDir;
//             bool foundRoot = false;

//             // 向上回溯查找，最多回溯 10 层
//             for (int i = 0; i < 10; i++)
//             {
//                 // 检测是否到达 YoloLearn 目录
//                 if (Path.GetFileName(projectRoot) == "YoloLearn")
//                 {
//                     foundRoot = true;
//                     break;
//                 }

//                 string? parent = Path.GetDirectoryName(projectRoot);
//                 if (parent == null) break; // 到达磁盘根目录
                
//                 projectRoot = parent;
//             }

//             // 如果查找失败，保留原始 baseDir 或手动指定（此处保留动态查找结果）
//             if (!foundRoot)
//             {
//                 Console.WriteLine("[警告] 未自动找到项目根目录，使用程序运行目录。");
//                 // 若自动查找失败，可在此处硬编码 fallback 路径
//                 projectRoot = @"C:\Users\JZD\Desktop\YoloLearn"; 
//             }
            
//             // 修正后的路径配置（移除多余的 csharp 前缀）
//             string modelPath = Path.Combine(projectRoot, "csharp", "YoloCsharpInference", "yolov5su.onnx");
//             string imagePath = Path.Combine(projectRoot, @"test_images\bus.jpg");

//             // 增强版文件存在性检查
//             if (!File.Exists(modelPath))
//             {
//                 Console.WriteLine("========================================");
//                 Console.WriteLine("错误：模型文件不存在！");
//                 Console.WriteLine("========================================");
//                 Console.WriteLine($"期望路径：{modelPath}");
//                 Console.WriteLine($"\n当前程序目录：{baseDir}");
//                 Console.WriteLine($"\n项目根目录：{projectRoot}");
//                 Console.WriteLine($"\n请按以下步骤解决：");
//                 Console.WriteLine($"1. 运行 Python 导出脚本（已支持自动复制）：");
//                 Console.WriteLine($"   cd {Path.Combine(projectRoot, "python")}");
//                 Console.WriteLine($"   python export_onnx.py");
//                 Console.WriteLine($"\n2. 如果未自动复制，请手动复制模型文件：");
//                 Console.WriteLine($"   从：{Path.Combine(projectRoot, "python\\yolov5su.onnx")}");
//                 Console.WriteLine($"   到：{modelPath}");
//                 Console.WriteLine($"\n3. 确保 C# 项目已编译，输出目录存在");
//                 Console.WriteLine($"\n当前 python 目录下模型文件检查：");
//                 string pythonModelPath = Path.Combine(projectRoot, @"python\yolov5su.onnx");
//                 Console.WriteLine($"   {pythonModelPath} - 存在：{File.Exists(pythonModelPath)}");
//                 Console.WriteLine($"========================================");
//                 Console.WriteLine($"\n按任意键退出程序，然后关闭此窗口以释放文件锁");
//                 Console.Read();
//                 return;
//             }

//             // 检查图像文件是否存在
//             if (!File.Exists(imagePath))
//             {
//                 Console.WriteLine("========================================");
//                 Console.WriteLine("错误：图像文件不存在！");
//                 Console.WriteLine("========================================");
//                 Console.WriteLine($"期望路径：{imagePath}");
//                 Console.WriteLine($"\n项目根目录：{projectRoot}");
//                 Console.WriteLine($"\ntest_images 文件夹应位于：");
//                 Console.WriteLine($"   {Path.Combine(projectRoot, "test_images")}");
//                 Console.WriteLine($"\n按任意键退出程序，然后关闭此窗口以释放文件锁");
//                 Console.Read();
//                 return;
//             }

//             // 1. 加载 ONNX 模型
//             using var session = new InferenceSession(modelPath);

//             // 2. 读取图像并预处理
//             using var src = Cv2.ImRead(imagePath);
//             var (inputTensor, originalWidth, originalHeight, scale, padW, padH) = Preprocess(src);

//             // 3. 准备输入
//             var inputs = new List<NamedOnnxValue>
//             {
//                 NamedOnnxValue.CreateFromTensor("images", inputTensor)
//             };

//             // 4. 运行推理
//             using var results = session.Run(inputs);
//             var output = results.First().AsTensor<float>();
            
//             // 调试：打印输出张量形状
//             Console.WriteLine($"输出张量形状：[{string.Join(", ", output.Dimensions.ToArray())}]");
//             Console.WriteLine($"输出张量总元素数：{output.Length}");

//             // 5. 解析输出
//             // 降低阈值便于调试
//             float confThreshold = 0.25f;
//             float nmsThreshold = 0.45f;
//             Console.WriteLine($"使用置信度阈值：{confThreshold}, NMS 阈值：{nmsThreshold}");
//             var detections = ParseOutput(output, originalWidth, originalHeight, scale, padW, padH, confThreshold, nmsThreshold);
//             Console.WriteLine($"检测到 {detections.Count} 个目标");

//             // 6. 绘制结果并保存
//             DrawDetections(src, detections);
//             Cv2.ImWrite("result.jpg", src);
//             Console.WriteLine("检测完成，结果已保存为 result.jpg");

//             foreach (var d in detections)
//             {
//                 Console.WriteLine($"类别：{d.ClassId}, 置信度：{d.Confidence:F2}, 边界框：[{d.Box.X}, {d.Box.Y}, {d.Box.Width}, {d.Box.Height}]");
//             }
            
//             Console.WriteLine("\n按任意键退出程序，然后关闭此窗口以释放文件锁");
//             Console.Read();
//         }

//         /// <summary>
//         /// 图像预处理：resize + letterbox + 归一化 + 转为 Tensor
//         /// 返回缩放比例和填充值以便后续还原坐标
//         /// </summary>
//         static (Tensor<float> tensor, int originalWidth, int originalHeight, float scale, int padW, int padH) Preprocess(Mat img)
//         {
//             int targetSize = 640;
//             int originalWidth = img.Width;
//             int originalHeight = img.Height;

//             // 计算缩放比例
//             float scale = Math.Min((float)targetSize / originalWidth, (float)targetSize / originalHeight);
//             int newWidth = (int)(originalWidth * scale);
//             int newHeight = (int)(originalHeight * scale);

//             // Resize
//             var resized = new Mat();
//             Cv2.Resize(img, resized, new OpenCvSharp.Size(newWidth, newHeight));

//             // Letterbox 填充
//             var canvas = new Mat(new OpenCvSharp.Size(targetSize, targetSize), MatType.CV_8UC3, new Scalar(114, 114, 114));
//             int padW = (targetSize - newWidth) / 2;
//             int padH = (targetSize - newHeight) / 2;
//             var roi = new Rect(padW, padH, newWidth, newHeight);
//             resized.CopyTo(canvas[roi]);

//             // 归一化并转为 CHW 格式
//             var tensor = new DenseTensor<float>(new[] { 1, 3, targetSize, targetSize });
//             byte[] data = new byte[canvas.Total() * 3];
//             Marshal.Copy(canvas.Data, data, 0, data.Length);

//             for (int y = 0; y < targetSize; y++)
//             {
//                 for (int x = 0; x < targetSize; x++)
//                 {
//                     int pixelIndex = (y * targetSize + x) * 3;
//                     tensor[0, 0, y, x] = data[pixelIndex + 2] / 255.0f; // R
//                     tensor[0, 1, y, x] = data[pixelIndex + 1] / 255.0f; // G
//                     tensor[0, 2, y, x] = data[pixelIndex + 0] / 255.0f; // B
//                 }
//             }

//             return (tensor, originalWidth, originalHeight, scale, padW, padH);
//         }

//         /// <summary>
//         /// 解析 YOLOv5/YOLOv8 输出
//         /// </summary>
//         static List<Detection> ParseOutput(Tensor<float> output, int originalWidth, int originalHeight, float scale, int padW, int padH, float confThreshold, float nmsThreshold)
//         {
//             var detections = new List<Detection>();
            
//             // 获取输出张量的实际维度
//             var dimensions = output.Dimensions.ToArray();
//             if (dimensions.Length < 3)
//             {
//                 Console.WriteLine($"[错误] 输出张量维度不足，实际维度：[{string.Join(", ", dimensions)}]");
//                 return detections;
//             }
            
//             // 根据实际维度确定索引顺序
//             // YOLOv5 输出可能是 [1, 25200, 85] 或 [1, 85, 25200]
//             // YOLOv8 输出通常是 [1, 84, 8400]
//             int dim0 = dimensions[0];
//             int dim1 = dimensions[1];
//             int dim2 = dimensions[2];
            
//             int numAnchors, numValuesPerAnchor, batchIndex, anchorIndex, valueIndex;
            
//             // 判断维度顺序：如果第二维是 25200 或 8400 左右，则是 [batch, anchors, values]
//             if (dim1 >= 8400 || dim1 > dim2)
//             {
//                 // 格式：[1, 25200, 85] 或 [1, 8400, 84]
//                 batchIndex = 0;
//                 anchorIndex = 1;
//                 valueIndex = 2;
//                 numAnchors = dim1;
//                 numValuesPerAnchor = dim2;
//             }
//             else
//             {
//                 // 格式：[1, 85, 25200] 或 [1, 84, 8400]
//                 batchIndex = 0;
//                 anchorIndex = 2;
//                 valueIndex = 1;
//                 numAnchors = dim2;
//                 numValuesPerAnchor = dim1;
//             }
            
//             Console.WriteLine($"解析配置：anchors={numAnchors}, values_per_anchor={numValuesPerAnchor}");
            
//             // 动态判断模型类型并计算类别数
//             // YOLOv5: 85 = 4 坐标 + 1 对象置信度 + 80 类别
//             // YOLOv8: 84 = 4 坐标 + 80 类别 (没有对象置信度)
//             bool isYoloV8 = (numValuesPerAnchor == 84 || numValuesPerAnchor == 116); // 84=coco80, 116=coco91+4
//             int numClasses = isYoloV8 ? numValuesPerAnchor - 4 : numValuesPerAnchor - 5;
            
//             Console.WriteLine($"模型类型：{(isYoloV8 ? "YOLOv8" : "YOLOv5")}, 类别数：{numClasses}");

//             // 调试：统计置信度分布
//             int highConfCount = 0;
//             float maxConfFound = 0;
            
//             for (int i = 0; i < numAnchors; i++)
//             {
//                 // 边界检查：确保索引不越界
//                 if (valueIndex >= dimensions.Length || anchorIndex >= dimensions.Length)
//                 {
//                     Console.WriteLine($"[错误] 维度索引越界");
//                     break;
//                 }
                
//                 // 安全访问：先检查范围再读取
//                 float objConf = 0;
//                 try
//                 {
//                     if (valueIndex == 2)
//                     {
//                         // 格式 [1, 25200, 85] 或 [1, 8400, 84]
//                         if (isYoloV8)
//                         {
//                             // YOLOv8: 直接取最大类别置信度
//                             objConf = 0;
//                             for (int c = 4; c < 4 + numClasses; c++)
//                             {
//                                 float conf = output[batchIndex, i, c];
//                                 if (conf > objConf) objConf = conf;
//                             }
//                         }
//                         else
//                         {
//                             // YOLOv5: 对象置信度在索引 4
//                             objConf = output[batchIndex, i, 4];
//                         }
//                     }
//                     else
//                     {
//                         // 格式 [1, 85, 25200] 或 [1, 84, 8400]
//                         if (isYoloV8)
//                         {
//                             // YOLOv8: 直接取最大类别置信度
//                             objConf = 0;
//                             for (int c = 4; c < 4 + numClasses; c++)
//                             {
//                                 float conf = output[batchIndex, c, i];
//                                 if (conf > objConf) objConf = conf;
//                             }
//                         }
//                         else
//                         {
//                             // YOLOv5: 对象置信度在索引 4
//                             objConf = output[batchIndex, 4, i];
//                         }
//                     }
//                 }
//                 catch (IndexOutOfRangeException ex)
//                 {
//                     Console.WriteLine($"[错误] 访问对象置信度时越界：{ex.Message}");
//                     Console.WriteLine($"当前索引：i={i}, 维度：[{string.Join(", ", dimensions)}]");
//                     break;
//                 }
                
//                 // 记录最大置信度用于调试
//                 if (objConf > maxConfFound) maxConfFound = objConf;
//                 if (objConf >= confThreshold) highConfCount++;
                
//                 if (objConf < confThreshold) continue;

//                 float maxClassConf = 0;
//                 int maxClassId = -1;
//                 for (int j = isYoloV8 ? 4 : 5; j < (isYoloV8 ? 4 : 5) + numClasses; j++)
//                 {
//                     // 边界检查
//                     if (j >= numValuesPerAnchor) break;
                    
//                     float classConf = 0;
//                     try
//                     {
//                         if (valueIndex == 2)
//                         {
//                             classConf = output[batchIndex, i, j];
//                         }
//                         else
//                         {
//                             classConf = output[batchIndex, j, i];
//                         }
//                     }
//                     catch (IndexOutOfRangeException)
//                     {
//                         break;
//                     }
                    
//                     if (classConf > maxClassConf)
//                     {
//                         maxClassConf = classConf;
//                         maxClassId = j - (isYoloV8 ? 4 : 5);
//                     }
//                 }

//                 float confidence = isYoloV8 ? maxClassConf : objConf * maxClassConf;
//                 if (confidence < confThreshold) continue;

//                 // 还原坐标到原始图像
//                 float cx, cy, w, h;
//                 try
//                 {
//                     if (valueIndex == 2)
//                     {
//                         cx = output[batchIndex, i, 0];
//                         cy = output[batchIndex, i, 1];
//                         w = output[batchIndex, i, 2];
//                         h = output[batchIndex, i, 3];
//                     }
//                     else
//                     {
//                         cx = output[batchIndex, 0, i];
//                         cy = output[batchIndex, 1, i];
//                         w = output[batchIndex, 2, i];
//                         h = output[batchIndex, 3, i];
//                     }
//                 }
//                 catch (IndexOutOfRangeException ex)
//                 {
//                     Console.WriteLine($"[错误] 访问坐标时越界：{ex.Message}");
//                     Console.WriteLine($"当前索引：i={i}, 维度：[{string.Join(", ", dimensions)}]");
//                     continue;
//                 }

//                 // 先还原到 letterbox 前的 640x640 有效区域，再映射回原图
//                 float left = (cx - w / 2 - padW) / scale;
//                 float top = (cy - h / 2 - padH) / scale;
//                 float right = (cx + w / 2 - padW) / scale;
//                 float bottom = (cy + h / 2 - padH) / scale;

//                 var box = new Rect(
//                     (int)Math.Max(0, left),
//                     (int)Math.Max(0, top),
//                     (int)(right - left),
//                     (int)(bottom - top)
//                 );

//                 detections.Add(new Detection
//                 {
//                     ClassId = maxClassId,
//                     Confidence = confidence,
//                     Box = box
//                 });
//             }

//             Console.WriteLine($"[调试] 最大置信度：{maxConfFound:F4}, 超过阈值的锚点数：{highConfCount}, NMS 前检测数：{detections.Count}");
//             return NMS(detections, nmsThreshold);
//         }

//         static List<Detection> NMS(List<Detection> detections, float nmsThreshold)
//         {
//             var result = new List<Detection>();
//             // 防御性检查：避免空列表报错
//             if (detections == null || detections.Count == 0) return result;

//             detections = detections.OrderByDescending(d => d.Confidence).ToList();

//             while (detections.Count > 0)
//             {
//                 var best = detections[0];
//                 result.Add(best);
//                 detections.RemoveAt(0);

//                 detections = detections.Where(d => ComputeIoU(best.Box, d.Box) <= nmsThreshold).ToList();
//             }
//             return result;
//         }

//         static float ComputeIoU(Rect rect1, Rect rect2)
//         {
//             int x1 = Math.Max(rect1.X, rect2.X);
//             int y1 = Math.Max(rect1.Y, rect2.Y);
//             int x2 = Math.Min(rect1.X + rect1.Width, rect2.X + rect2.Width);
//             int y2 = Math.Min(rect1.Y + rect1.Height, rect2.Y + rect2.Height);
//             int interArea = Math.Max(0, x2 - x1) * Math.Max(0, y2 - y1);
//             int unionArea = rect1.Width * rect1.Height + rect2.Width * rect2.Height - interArea;
//             return unionArea == 0 ? 0 : (float)interArea / unionArea;
//         }

//         static void DrawDetections(Mat image, List<Detection> detections)
//         {
//             // 扩展类别名称以支持更多类别
//             string[] classNames = { 
//                 "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", 
//                 "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", 
//                 "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", 
//                 "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", 
//                 "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", 
//                 "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", 
//                 "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", 
//                 "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", 
//                 "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", 
//                 "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
//             };
//             foreach (var d in detections)
//             {
//                 if (d.ClassId < 0 || d.ClassId >= classNames.Length) 
//                 {
//                     Console.WriteLine($"[警告] 类别 ID 超出范围：{d.ClassId}");
//                     continue;
//                 }
//                 var box = d.Box;
                
//                 // 边界检查
//                 if (box.X < 0 || box.Y < 0 || box.X >= image.Width || box.Y >= image.Height)
//                 {
//                     Console.WriteLine($"[警告] 边界框超出图像范围：[{box.X}, {box.Y}, {box.Width}, {box.Height}]");
//                     continue;
//                 }
                
//                 Cv2.Rectangle(image, box, Scalar.Red, 2);
//                 string label = $"{classNames[d.ClassId]}: {d.Confidence:F2}";
//                 Cv2.PutText(image, label, new Point(box.X, box.Y - 5), HersheyFonts.HersheySimplex, 0.5, Scalar.Red, 1);
//             }
//         }

//         class Detection
//         {
//             public int ClassId { get; set; }
//             public float Confidence { get; set; }
//             public Rect Box { get; set; }
//         }
//     }
// }