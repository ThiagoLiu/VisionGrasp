"""标定页（M4 阶段开发）。"""
from ui.pages.placeholder import PlaceholderPage


class CalibPage(PlaceholderPage):
    def __init__(self):
        super().__init__("标定", "M4", [
            "选择标定板型号（Mech-Eye API 支持的 10 种）",
            "自动生成 15~20 个标定姿态并自动走位、拍照、识别标定板",
            "调用 Mech-Eye API 计算相机到机械臂基座的变换",
            "TCP 显示、精度验证（点哪去哪）",
        ])
