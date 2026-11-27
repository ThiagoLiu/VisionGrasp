"""记录页：当前报警、历史报警（含可能原因和处理步骤）。产量统计在 M7 阶段加入。"""
from __future__ import annotations

import time

from PySide6.QtWidgets import (QAbstractItemView, QGroupBox, QHeaderView, QPushButton, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from core.alarms import alarms
from ui import style

LEVEL_COLORS = {"I": style.BLUE, "W": style.YELLOW, "E": style.RED, "F": style.RED}
COLUMNS = ["时间", "报警码", "等级", "名称", "详情", "可能原因", "处理步骤"]


def _table() -> QTableWidget:
    t = QTableWidget(0, len(COLUMNS))
    t.setHorizontalHeaderLabels(COLUMNS)
    t.setEditTriggers(QAbstractItemView.NoEditTriggers)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
    t.horizontalHeader().setStretchLastSection(True)
    t.verticalHeader().setVisible(False)
    return t


class RecordsPage(QWidget):
    def __init__(self):
        super().__init__()
        lay = QVBoxLayout(self)
        box_a = QGroupBox("当前报警")
        va = QVBoxLayout(box_a)
        self.active = _table()
        btn = QPushButton("复位报警")
        btn.clicked.connect(alarms.reset)
        va.addWidget(self.active)
        va.addWidget(btn)
        box_h = QGroupBox("历史报警")
        vh = QVBoxLayout(box_h)
        self.history = _table()
        vh.addWidget(self.history)
        lay.addWidget(box_a, 1)
        lay.addWidget(box_h, 2)

    def refresh_status(self) -> None:
        self._fill(self.active, list(alarms.active.values()))
        self._fill(self.history, list(reversed(alarms.history[-500:])))

    @staticmethod
    def _fill(table: QTableWidget, rows) -> None:
        table.setRowCount(len(rows))
        for r, a in enumerate(rows):
            d = a.definition
            vals = [time.strftime("%m-%d %H:%M:%S", time.localtime(a.time)), d.code, d.level, d.name,
                    a.detail, d.cause, d.action]
            for c, v in enumerate(vals):
                item = QTableWidgetItem(v)
                if c == 2:
                    item.setForeground(_color(LEVEL_COLORS[d.level]))
                table.setItem(r, c, item)


def _color(hex_color: str):
    from PySide6.QtGui import QColor
    return QColor(hex_color)
