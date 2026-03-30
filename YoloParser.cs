using System;
using System.Collections.Generic;
using System.Linq;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;

namespace YoloCsharpInference
{
    public static class YoloParser
    {
        /// <summary>
        /// 解析 YOLOv5/YOLOv8 输出
        /// </summary>
        public static List<Detection> ParseOutput(Tensor<float> output, int originalWidth, int originalHeight, float scale, int padW, int padH, float confThreshold, float nmsThreshold)
        {
            var detections = new List<Detection>();

            // 获取输出张量的实际维度
            var dimensions = output.Dimensions.ToArray();
            if (dimensions.Length < 3)
            {
                Console.WriteLine($"[错误] 输出张量维度不足，实际维度：[{string.Join(", ", dimensions)}]");
                return detections;
            }

            // 移除未使用的 dim0
            int dim1 = dimensions[1];
            int dim2 = dimensions[2];

            int numAnchors, numValuesPerAnchor, batchIndex, valueIndex;

            // 判断维度顺序
            if (dim1 >= 8400 || dim1 > dim2)
            {
                // 格式：[1, 25200, 85] 或 [1, 8400, 84]
                batchIndex = 0;
                // 移除未使用的 anchorIndex = 1;
                valueIndex = 2;
                numAnchors = dim1;
                numValuesPerAnchor = dim2;
            }
            else
            {
                // 格式：[1, 85, 25200] 或 [1, 84, 8400]
                batchIndex = 0;
                // 移除未使用的 anchorIndex = 2;
                valueIndex = 1;
                numAnchors = dim2;
                numValuesPerAnchor = dim1;
            }

            Console.WriteLine($"解析配置：anchors={numAnchors}, values_per_anchor={numValuesPerAnchor}");

            // 动态判断模型类型
            bool isYoloV8 = (numValuesPerAnchor == 84 || numValuesPerAnchor == 116);
            int numClasses = isYoloV8 ? numValuesPerAnchor - 4 : numValuesPerAnchor - 5;

            Console.WriteLine($"模型类型：{(isYoloV8 ? "YOLOv8" : "YOLOv5")}, 类别数：{numClasses}");

            int highConfCount = 0;
            float maxConfFound = 0;

            for (int i = 0; i < numAnchors; i++)
            {
                // 获取目标置信度（或 YOLOv8 的最大类别置信度）
                float objConf = 0;
                try
                {
                    if (valueIndex == 2)
                    {
                        if (isYoloV8)
                        {
                            objConf = 0;
                            for (int c = 4; c < 4 + numClasses; c++)
                            {
                                float conf = output[batchIndex, i, c];
                                if (conf > objConf) objConf = conf;
                            }
                        }
                        else
                        {
                            objConf = output[batchIndex, i, 4];
                        }
                    }
                    else
                    {
                        if (isYoloV8)
                        {
                            objConf = 0;
                            for (int c = 4; c < 4 + numClasses; c++)
                            {
                                float conf = output[batchIndex, c, i];
                                if (conf > objConf) objConf = conf;
                            }
                        }
                        else
                        {
                            objConf = output[batchIndex, 4, i];
                        }
                    }
                }
                catch (IndexOutOfRangeException ex)
                {
                    Console.WriteLine($"[错误] 访问对象置信度时越界：{ex.Message}");
                    break;
                }

                if (objConf > maxConfFound) maxConfFound = objConf;
                if (objConf >= confThreshold) highConfCount++;

                if (objConf < confThreshold) continue;

                // 获取最大类别置信度
                float maxClassConf = 0;
                int maxClassId = -1;
                for (int j = isYoloV8 ? 4 : 5; j < (isYoloV8 ? 4 : 5) + numClasses; j++)
                {
                    if (j >= numValuesPerAnchor) break;

                    float classConf = 0;
                    try
                    {
                        if (valueIndex == 2)
                            classConf = output[batchIndex, i, j];
                        else
                            classConf = output[batchIndex, j, i];
                    }
                    catch (IndexOutOfRangeException)
                    {
                        break;
                    }

                    if (classConf > maxClassConf)
                    {
                        maxClassConf = classConf;
                        maxClassId = j - (isYoloV8 ? 4 : 5);
                    }
                }

                float confidence = isYoloV8 ? maxClassConf : objConf * maxClassConf;
                if (confidence < confThreshold) continue;

                // 提取坐标
                float cx, cy, w, h;
                try
                {
                    if (valueIndex == 2)
                    {
                        cx = output[batchIndex, i, 0];
                        cy = output[batchIndex, i, 1];
                        w = output[batchIndex, i, 2];
                        h = output[batchIndex, i, 3];
                    }
                    else
                    {
                        cx = output[batchIndex, 0, i];
                        cy = output[batchIndex, 1, i];
                        w = output[batchIndex, 2, i];
                        h = output[batchIndex, 3, i];
                    }
                }
                catch (IndexOutOfRangeException ex)
                {
                    Console.WriteLine($"[错误] 访问坐标时越界：{ex.Message}");
                    continue;
                }

                // 还原到原图坐标
                float left = (cx - w / 2 - padW) / scale;
                float top = (cy - h / 2 - padH) / scale;
                float right = (cx + w / 2 - padW) / scale;
                float bottom = (cy + h / 2 - padH) / scale;

                var box = new Rect(
                    (int)Math.Max(0, left),
                    (int)Math.Max(0, top),
                    (int)(right - left),
                    (int)(bottom - top)
                );

                detections.Add(new Detection
                {
                    ClassId = maxClassId,
                    Confidence = confidence,
                    Box = box
                });
            }

            Console.WriteLine($"[调试] 最大置信度：{maxConfFound:F4}, 超过阈值的锚点数：{highConfCount}, NMS 前检测数：{detections.Count}");
            return NonMaximumSuppression(detections, nmsThreshold);
        }

        /// <summary>
        /// 非极大值抑制 (NMS)
        /// </summary>
        private static List<Detection> NonMaximumSuppression(List<Detection> detections, float nmsThreshold)
        {
            var result = new List<Detection>();
            if (detections == null || detections.Count == 0) return result;

            detections = detections.OrderByDescending(d => d.Confidence).ToList();

            while (detections.Count > 0)
            {
                var best = detections[0];
                result.Add(best);
                detections.RemoveAt(0);

                detections = detections.Where(d => ComputeIoU(best.Box, d.Box) <= nmsThreshold).ToList();
            }
            return result;
        }

        /// <summary>
        /// 计算两个矩形的 IoU
        /// </summary>
        private static float ComputeIoU(Rect rect1, Rect rect2)
        {
            int x1 = Math.Max(rect1.X, rect2.X);
            int y1 = Math.Max(rect1.Y, rect2.Y);
            int x2 = Math.Min(rect1.X + rect1.Width, rect2.X + rect2.Width);
            int y2 = Math.Min(rect1.Y + rect1.Height, rect2.Y + rect2.Height);
            int interArea = Math.Max(0, x2 - x1) * Math.Max(0, y2 - y1);
            int unionArea = rect1.Width * rect1.Height + rect2.Width * rect2.Height - interArea;
            return unionArea == 0 ? 0 : (float)interArea / unionArea;
        }
    }
}
