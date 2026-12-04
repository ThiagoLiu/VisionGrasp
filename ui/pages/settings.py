"""设置页：界面语言、启动来源。改了立即生效并保存到 config/local.yaml。

机械臂、相机的方式和 IP 在“设备”页设置。
"""
from __future__ import annotations

from PySide6.QtWidgets import QComboBox, QFormLayout, QGroupBox, QVBoxLayout, QWidget

from app.config import cfg, save_local
from ui import i18n


class SettingsPage(QWidget):
    def __init__(self):
        super().__init__()
        box = QGroupBox("通用")
        f = QFormLayout(box)
        self.language = QComboBox()
        self.language.setProperty("i18n_skip", True)       # 语言名本身不翻译
        for code, name in i18n.LANGUAGES.items():
            self.language.addItem(name, code)
        self.start_source = QComboBox()
        self.start_source.addItem("界面按钮", "hmi")
        self.start_source.addItem("PLC 下发", "plc")
        f.addRow("界面语言 / Language", self.language)
        f.addRow("启动来源", self.start_source)
        lay = QVBoxLayout(self)
        lay.addWidget(box)
        lay.addStretch(1)
        self._load()
        self.language.currentIndexChanged.connect(self._set_language)
        self.start_source.currentIndexChanged.connect(
            lambda: save_local({"start_source": self.start_source.currentData()}))

    def _load(self) -> None:
        self.language.setCurrentIndex(max(self.language.findData(i18n.language()), 0))
        self.start_source.setCurrentIndex(max(self.start_source.findData(cfg["start_source"]), 0))

    def _set_language(self) -> None:
        lang = self.language.currentData()
        if lang == i18n.language():
            return
        i18n.set_language(lang)
        save_local({"ui": {"language": lang}})
        self.window().refresh_status()     # 状态栏文字按新语言重新生成
