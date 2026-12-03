"""界面中英文切换（方案 v0.23）。

做法（轻量，不用 Qt 的 .ts/.qm 工具链）：
- 界面代码照常写中文；英文写在 resources/i18n/en.json 里，格式就是 {"中文": "English"}。
- 翻译一句话：先整句查表；查不到，就把句子里认识的词组逐个替换（长的优先），
  所以 f"机械臂: {状态}" 这种拼出来的句子也能翻。表里没有的中文原样显示，补进 JSON 即可，不用改代码。
- 不用在每个字符串外面包 tr()：
  1) 控件第一次显示（Show 事件）时翻译它自己的文字；
  2) 给 setText、setTitle 等几个常用方法套一层，程序运行中改的文字也自动翻译；
  3) 切换语言时把所有控件再走一遍。
- 显示用户数据的控件（场景名、文件名等）设属性 i18n_skip=True，不翻译。

用法::
    from ui import i18n
    i18n.install(app, "en")       # 程序启动时调用一次
    i18n.set_language("zh")       # 切换语言
    i18n.tr("保存")                # 少数要自己翻译的地方
"""
from __future__ import annotations

import json
import re

from PySide6.QtCore import QEvent, QObject
from PySide6.QtWidgets import (QAbstractButton, QApplication, QComboBox, QDoubleSpinBox, QFileDialog, QGroupBox,
                               QLabel, QLineEdit, QListWidget, QSpinBox, QStatusBar, QTableWidget,
                               QTableWidgetItem, QTabWidget, QWidget)

from app.config import RESOURCE_DIR

LANGUAGES = {"zh": "中文", "en": "English"}
_CJK = re.compile(r"[　-〿一-鿿＀-￯]")   # 汉字和中文标点
_lang = "zh"
_table: dict[str, str] = {}      # 中文 → 英文
_pattern: re.Pattern | None = None
_cache: dict[str, str] = {}      # 翻译结果缓存
_back: dict[str, str] = {}       # 英文 → 中文原文（切回中文时用）
_listeners = []                  # 切换语言后要调用的函数


def language() -> str:
    return _lang


def load(lang: str) -> None:
    """读入语言表。中文不需要表。"""
    global _lang, _table, _pattern
    _lang = lang if lang in LANGUAGES else "zh"
    _table, _pattern = {}, None
    _cache.clear()
    if _lang == "zh":
        return
    with open(RESOURCE_DIR / "i18n" / f"{_lang}.json", encoding="utf-8") as f:
        _table = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
    keys = sorted(_table, key=len, reverse=True)       # 长的词组优先匹配
    _pattern = re.compile("|".join(map(re.escape, keys)))


def tr(text: str) -> str:
    """把中文翻译成当前语言。不是中文、或者当前就是中文时原样返回。"""
    if _lang == "zh" or not text or not isinstance(text, str) or not _CJK.search(text):
        return text
    out = _cache.get(text)
    if out is None:
        out = _table.get(text)
        if out is None:
            out = _translate_phrases(text)
        if len(_cache) > 5000:          # 动态文字（带数字的状态）很多，定期清掉
            _cache.clear()
            _back.clear()
        _cache[text] = out
        _back[out] = text
    return out


def _translate_phrases(text: str) -> str:
    """逐个替换认识的词组；相邻两段都是字母数字时中间补一个空格。"""
    pieces, pos = [], 0
    for m in _pattern.finditer(text) if _pattern else ():
        if m.start() > pos:
            pieces.append(text[pos:m.start()])
        pieces.append(_table[m.group()])
        pos = m.end()
    pieces.append(text[pos:])
    out = ""
    for p in pieces:
        if out and p and (out[-1].isalnum() or out[-1] in ")%") and (p[0].isalnum() or p[0] == "("):
            out += " "
        out += p
    return out


def _again(text: str) -> str:
    """控件上现有的文字按当前语言重新翻译（如果它是之前翻出来的英文，先还原成中文原文）。"""
    return tr(_back.get(text, text))


def _skip(w) -> bool:
    return bool(w.property("i18n_skip"))


# ---------- 翻译一个控件 ----------

def _fix(get, put) -> None:
    old = get()
    if old:
        new = _again(old)
        if new != old:
            put(new)


def retranslate(w: QWidget) -> None:
    """按当前语言重新设置控件自己的文字（不含子控件）。"""
    if _skip(w):
        return
    if isinstance(w, QLabel):
        _fix(w.text, lambda t: _orig["label"](w, t))
    elif isinstance(w, QAbstractButton):
        _fix(w.text, lambda t: _orig["button"](w, t))
    elif isinstance(w, QGroupBox):
        _fix(w.title, lambda t: _orig["group"](w, t))
    elif isinstance(w, QLineEdit):
        _fix(w.placeholderText, w.setPlaceholderText)
    elif isinstance(w, (QSpinBox, QDoubleSpinBox)):
        _fix(w.suffix, w.setSuffix)
        _fix(w.prefix, w.setPrefix)
        _fix(w.specialValueText, w.setSpecialValueText)
    elif isinstance(w, QTabWidget):
        for i in range(w.count()):
            _fix(lambda: w.tabText(i), lambda t: _orig["tab"](w, i, t))
    elif isinstance(w, QComboBox):
        for i in range(w.count()):
            _fix(lambda: w.itemText(i), lambda t: _orig["combo_set"](w, i, t))
    elif isinstance(w, QListWidget):
        for i in range(w.count()):
            it = w.item(i)
            _fix(it.text, it.setText)
    elif isinstance(w, QTableWidget):
        for c in range(w.columnCount()):
            it = w.horizontalHeaderItem(c)
            if it:
                _fix(it.text, lambda t: _orig["item"](it, t))
            for r in range(w.rowCount()):
                it = w.item(r, c)
                if it:
                    _fix(it.text, lambda t: _orig["item"](it, t))
    if w.isWindow():
        _fix(w.windowTitle, lambda t: _orig["title"](w, t))
    _fix(w.toolTip, lambda t: _orig["tip"](w, t))


def set_language(lang: str) -> None:
    """切换语言：重新读表，所有控件（包括没显示的页面）重新翻译，再通知关心的地方。"""
    load(lang)
    for w in QApplication.allWidgets():
        retranslate(w)
    for f in _listeners:
        f()


def on_change(func) -> None:
    """登记切换语言后要调用的函数（比如重新生成状态栏文字）。"""
    _listeners.append(func)


# ---------- 自动翻译：Show 事件 + 常用方法套一层 ----------

class _ShowFilter(QObject):
    def eventFilter(self, obj, event):
        if _lang != "zh" and event.type() == QEvent.Show and isinstance(obj, QWidget):
            retranslate(obj)
        return False


_orig: dict = {}


def _wrap_text(cls, name, key, arg=0):
    """把 cls.name(self, ..., 文字, ...) 套一层：第 arg 个参数是字符串时先翻译。"""
    f = getattr(cls, name)
    _orig[key] = f

    def wrapper(self, *args, **kw):
        if _lang != "zh" and len(args) > arg and isinstance(args[arg], str) and not _skip_obj(self):
            args = args[:arg] + (tr(args[arg]),) + args[arg + 1:]
        return f(self, *args, **kw)
    setattr(cls, name, wrapper)


def _skip_obj(obj) -> bool:
    return isinstance(obj, QObject) and _skip(obj)


def _patch() -> None:
    if _orig:
        return
    _wrap_text(QLabel, "setText", "label")
    _wrap_text(QAbstractButton, "setText", "button")
    _wrap_text(QGroupBox, "setTitle", "group")
    _wrap_text(QWidget, "setToolTip", "tip")
    _wrap_text(QWidget, "setWindowTitle", "title")
    _wrap_text(QStatusBar, "showMessage", "status")
    _wrap_text(QTabWidget, "setTabText", "tab", 1)
    _wrap_text(QComboBox, "setItemText", "combo_set", 1)
    _wrap_text(QTableWidgetItem, "setText", "item")

    # 表格放进新单元格、列表/下拉框加新项：放进去之后翻译
    set_item = QTableWidget.setItem

    def table_set_item(self, row, col, item):
        set_item(self, row, col, item)
        if _lang != "zh" and item is not None and not _skip(self):
            _fix(item.text, lambda t: _orig["item"](item, t))
    QTableWidget.setItem = table_set_item

    for cls, names in ((QListWidget, ("addItem", "addItems", "insertItem", "insertItems")),
                       (QComboBox, ("addItem", "addItems", "insertItem", "insertItems"))):
        for name in names:
            _after_add(cls, name)

    # 系统文件对话框不是 Qt 控件，标题和文件类型要在调用时翻译
    for name in ("getOpenFileName", "getOpenFileNames", "getSaveFileName", "getExistingDirectory"):
        _wrap_dialog(name)


def _after_add(cls, name):
    f = getattr(cls, name)

    def wrapper(self, *args, **kw):
        out = f(self, *args, **kw)
        if _lang != "zh" and not _skip(self):
            retranslate(self)
        return out
    setattr(cls, name, wrapper)


def _wrap_dialog(name):
    f = getattr(QFileDialog, name)

    def wrapper(*args, **kw):
        args = tuple(tr(a) if isinstance(a, str) else a for a in args)
        if "filter" in kw:
            kw["filter"] = tr(kw["filter"])
        return f(*args, **kw)
    setattr(QFileDialog, name, staticmethod(wrapper))


def install(app: QApplication, lang: str = "zh") -> None:
    """程序启动时调用一次（在创建主窗口之前）。"""
    _patch()
    load(lang)
    app._i18n_filter = _ShowFilter(app)       # 存起来，免得被回收
    app.installEventFilter(app._i18n_filter)
