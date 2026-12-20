"""Gradio 网页前端：基于训练好的 YOLOv8-IPS 模型进行工业零件检测。

运行：
    python app_gradio.py
浏览器打开终端显示的 http://127.0.0.1:7860 即可。
"""
import argparse

import cv2
import gradio as gr

from core.detector import Detector
from core.alarm import AlarmRule
from core.database import DetectionDB

DEFAULT_WEIGHTS = "runs/ips/formal/weights/best.pt"


def parse_expected(text: str) -> dict:
    """解析 'BoltGood:2,ScrewGood:2' 这样的期望数量字符串。"""
    result = {}
    for item in (text or "").split(","):
        item = item.strip()
        if ":" in item:
            name, num = item.split(":", 1)
            try:
                result[name.strip()] = int(num)
            except ValueError:
                pass
    return result


def build_interface(weights: str):
    detector = Detector(weights)          # 内部会自动注册自定义模块
    alarm = AlarmRule({})
    db = DetectionDB()
    history = []

    def detect(img, conf, iou, expected_text):
        if img is None:
            return None, "请先上传一张图片。", []
        detector.set_params(conf=conf, iou=iou)
        alarm.set_expected(parse_expected(expected_text))

        vis, dets = detector.detect(img, draw=True)     # vis 为 BGR
        state = alarm.evaluate(dets)
        db.add_frame(dets, source="gradio", alarms=state.messages)

        vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        lines = [f"检测到目标：{len(dets)} 个"]
        for d in dets:
            lines.append(f"  - {d.class_name}  置信度 {d.confidence:.2f}  位置 {[int(x) for x in d.bbox]}")
        if state.messages:
            lines.append("")
            lines.append("【告警】")
            lines.extend("⚠ " + m for m in state.messages)
        else:
            lines.append("")
            lines.append("无告警")

        rows = [[d.class_name, round(float(d.confidence), 3),
                 [round(float(v), 1) for v in d.bbox]] for d in dets]
        return vis_rgb, "\n".join(lines), rows

    def show_history():
        records = db.query(limit=50)
        return [[r.get("timestamp", ""), r.get("class_name", ""),
                 r.get("confidence", ""), r.get("alarm", "")] for r in records]

    with gr.Blocks(title="工业零件小目标检测系统") as demo:
        gr.Markdown("# 基于改进 YOLOv8 的工业零件小目标检测系统")
        gr.Markdown("上传工业零件图片，点击「开始检测」查看识别结果与告警信息。")

        with gr.Row():
            with gr.Column(scale=1):
                inp = gr.Image(type="numpy", label="上传零件图片")
                with gr.Row():
                    conf = gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="置信度阈值")
                    iou = gr.Slider(0.10, 0.90, value=0.50, step=0.05, label="IoU 阈值")
                expected = gr.Textbox(
                    value="BoltGood:2,ScrewGood:2",
                    label="期望数量（用于缺件告警，格式 类别:数量，逗号分隔）",
                )
                btn = gr.Button("开始检测", variant="primary")
            with gr.Column(scale=1):
                out = gr.Image(type="numpy", label="检测结果")
                summary = gr.Textbox(label="检测信息与告警", lines=10)
                result_table = gr.Dataframe(
                    headers=["类别", "置信度", "边界框 [x1,y1,x2,y2]"],
                    label="检测结果明细",
                    interactive=False,
                )

        btn.click(
            fn=detect,
            inputs=[inp, conf, iou, expected],
            outputs=[out, summary, result_table],
        )

        with gr.Accordion("历史检测记录（最近 50 条）", open=False):
            history_btn = gr.Button("刷新记录")
            history_table = gr.Dataframe(
                headers=["时间", "类别", "置信度", "告警"],
                label="历史记录",
                interactive=False,
            )
            history_btn.click(fn=show_history, outputs=history_table)

    return demo


def main():
    ap = argparse.ArgumentParser(description="工业零件检测 Gradio 网页前端")
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS, help="模型权重路径")
    ap.add_argument("--share", action="store_true", help="生成公网可访问链接")
    args = ap.parse_args()
    demo = build_interface(args.weights)
    demo.launch(share=args.share, server_name="127.0.0.1", server_port=7860)


if __name__ == "__main__":
    main()
