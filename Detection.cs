using OpenCvSharp;

namespace YoloCsharpInference
{
    /// <summary>
    /// 表示一个检测到的目标
    /// </summary>
    public class Detection
    {
        public int ClassId { get; set; }
        public float Confidence { get; set; }
        public Rect Box { get; set; }
    }
}