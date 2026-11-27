"""尚未开发的页面：显示该页将包含的功能和所属里程碑。"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget


class PlaceholderPage(QWidget):
    def __init__(self, title: str, milestone: str, items: list[str]):
        super().__init__()
        text = f"<h2>{title}</h2><p style='color:#9aa4b2'>将在 {milestone} 阶段开发，包括：</p><ul>"
        text += "".join(f"<li>{i}</li>" for i in items) + "</ul>"
        lb = QLabel(text)
        lb.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        lb.setWordWrap(True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(30, 20, 30, 20)
        lay.addWidget(lb)
