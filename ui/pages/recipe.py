"""配方页（M5 阶段开发）。"""
from ui.pages.placeholder import PlaceholderPage


class RecipePage(PlaceholderPage):
    def __init__(self):
        super().__init__("配方", "M5", [
            "6 种工件的配方管理",
            "CAD 导入建模（STEP / STL）",
            "拍照建模向导：拍正面 → 翻面拍反面 → 自动去底面 → 合并",
            "抓取点编辑（在 3D 视图里点选）",
            "A / B 放置位示教、放置补偿 dx / dy / dz / drz",
            "运动参数、相机参数组、倾角上限",
            "测试识别：单步执行并显示中间结果",
        ])
