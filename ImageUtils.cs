using System;
using System.Runtime.InteropServices;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;

namespace YoloCsharpInference
{
    public static class ImageUtils
    {
        /// <summary>
        /// 图像预处理：resize + letterbox + 归一化 + 转为 Tensor
        /// 返回缩放比例和填充值以便后续还原坐标
        /// </summary>
        public static (Tensor<float> tensor, int originalWidth, int originalHeight, float scale, int padW, int padH) Preprocess(Mat img, int targetSize = 640)
        {
            int originalWidth = img.Width;
            int originalHeight = img.Height;

            // 计算缩放比例
            float scale = Math.Min((float)targetSize / originalWidth, (float)targetSize / originalHeight);
            int newWidth = (int)(originalWidth * scale);
            int newHeight = (int)(originalHeight * scale);

            // Resize
            var resized = new Mat();
            Cv2.Resize(img, resized, new OpenCvSharp.Size(newWidth, newHeight));

            // Letterbox 填充
            var canvas = new Mat(new OpenCvSharp.Size(targetSize, targetSize), MatType.CV_8UC3, new Scalar(114, 114, 114));
            int padW = (targetSize - newWidth) / 2;
            int padH = (targetSize - newHeight) / 2;
            var roi = new Rect(padW, padH, newWidth, newHeight);
            resized.CopyTo(canvas[roi]);

            // 归一化并转为 CHW 格式
            var tensor = new DenseTensor<float>(new[] { 1, 3, targetSize, targetSize });
            byte[] data = new byte[canvas.Total() * 3];
            Marshal.Copy(canvas.Data, data, 0, data.Length);

            for (int y = 0; y < targetSize; y++)
            {
                for (int x = 0; x < targetSize; x++)
                {
                    int pixelIndex = (y * targetSize + x) * 3;
                    tensor[0, 0, y, x] = data[pixelIndex + 2] / 255.0f; // R
                    tensor[0, 1, y, x] = data[pixelIndex + 1] / 255.0f; // G
                    tensor[0, 2, y, x] = data[pixelIndex + 0] / 255.0f; // B
                }
            }

            return (tensor, originalWidth, originalHeight, scale, padW, padH);
        }

        /// <summary>
        /// 在图像上绘制检测结果
        /// </summary>
        public static void DrawDetections(Mat image, List<Detection> detections)
        {
            // COCO 类别名称（共80类，按需扩展）
            string[] classNames = { 
                "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", 
                "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", 
                "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", 
                "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", 
                "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", 
                "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", 
                "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", 
                "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", 
                "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", 
                "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
            };

            foreach (var d in detections)
            {
                if (d.ClassId < 0 || d.ClassId >= classNames.Length) 
                {
                    Console.WriteLine($"[警告] 类别 ID 超出范围：{d.ClassId}");
                    continue;
                }
                var box = d.Box;

                // 边界检查
                if (box.X < 0 || box.Y < 0 || box.X >= image.Width || box.Y >= image.Height)
                {
                    Console.WriteLine($"[警告] 边界框超出图像范围：[{box.X}, {box.Y}, {box.Width}, {box.Height}]");
                    continue;
                }

                Cv2.Rectangle(image, box, Scalar.Red, 2);
                string label = $"{classNames[d.ClassId]}: {d.Confidence:F2}";
                Cv2.PutText(image, label, new Point(box.X, box.Y - 5), HersheyFonts.HersheySimplex, 0.5, Scalar.Red, 1);
            }
        }
    }
}