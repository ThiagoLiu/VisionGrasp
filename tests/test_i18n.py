"""界面中英文切换：查表、词组替换、切回中文还原。"""
import json

import pytest
from PySide6.QtWidgets import QApplication, QComboBox, QLabel, QPushButton, QWidget, QVBoxLayout

from app.config import RESOURCE_DIR
from ui import i18n


@pytest.fixture(scope="module")
def app():
    a = QApplication.instance() or QApplication([])
    i18n.install(a, "zh")
    yield a
    i18n.load("zh")


def test_json_valid():
    table = json.loads((RESOURCE_DIR / "i18n" / "en.json").read_text(encoding="utf-8"))
    assert table["主监控"] == "Monitor"


def test_tr(app):
    i18n.load("en")
    assert i18n.tr("停止") == "Stop"                                  # 整句
    assert i18n.tr("当前报警 3 条") == "Active alarms: 3"              # 拼出来的句子按词组替换
    assert i18n.tr("机械臂: 已连接") == "Robot: Connected"
    assert i18n.tr("192.168.1.200") == "192.168.1.200"                # 不含中文原样返回
    i18n.load("zh")
    assert i18n.tr("停止") == "停止"


def test_switch_round_trip(app):
    w = QWidget()
    lay = QVBoxLayout(w)
    lb, btn, combo = QLabel("无报警"), QPushButton("启动"), QComboBox()
    combo.addItems(["逐点（每点停）", "连续（交融不停）"])
    user = QComboBox()
    user.setProperty("i18n_skip", True)          # 用户数据不翻译
    user.addItems(["停止"])
    for x in (lb, btn, combo, user):
        lay.addWidget(x)
    i18n.set_language("en")
    assert (lb.text(), btn.text(), combo.itemText(1)) == ("No alarms", "Start", "Continuous")
    assert user.itemText(0) == "停止"
    lb.setText("当前报警 2 条")                    # 英文模式下程序里改文字也自动翻译
    assert lb.text() == "Active alarms: 2"
    i18n.set_language("zh")
    assert (lb.text(), btn.text(), combo.itemText(1)) == ("当前报警 2 条", "启动", "连续（交融不停）")
