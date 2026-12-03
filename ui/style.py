"""界面统一样式（深色主题）。"""

RED = "#e5484d"
GREEN = "#46a758"
YELLOW = "#f5a524"
BLUE = "#4a90d9"

QSS = """
QWidget { background: #23272e; color: #e6e8eb; font-family: "Microsoft YaHei"; font-size: 14px; }
QListWidget { background: #1b1e23; border: none; padding-top: 8px; }
QListWidget::item { height: 48px; padding-left: 18px; }
QListWidget::item:selected { background: #2f6fbf; color: white; }
QGroupBox { border: 1px solid #3a404a; border-radius: 6px; margin-top: 14px; padding: 8px; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #9aa4b2; }
QPushButton { background: #343a44; border: 1px solid #4a525e; border-radius: 4px; padding: 6px 14px; }
QPushButton:hover { background: #3f4652; }
QPushButton:pressed { background: #2f6fbf; }
QPushButton:disabled { color: #6b7380; }
QPushButton#primary { background: #2f6fbf; border-color: #2f6fbf; }
QPushButton#lang { background: #1b1e23; border: none; border-top: 1px solid #3a404a; border-radius: 0;
    padding: 10px; color: #9aa4b2; }
QPushButton#lang:hover { color: white; }
QPushButton#danger { background: #a8333a; border-color: #a8333a; }
QLineEdit, QComboBox, QDoubleSpinBox, QSpinBox { background: #1b1e23; border: 1px solid #4a525e;
    border-radius: 4px; padding: 4px; }
QTableWidget { background: #1b1e23; gridline-color: #3a404a; }
QHeaderView::section { background: #2c323b; border: none; padding: 4px; }
QStatusBar { background: #1b1e23; }
QTabWidget::pane { border: 1px solid #3a404a; border-radius: 4px; top: -1px; }
QTabBar::tab { background: #2c323b; color: #9aa4b2; padding: 6px 18px; border: 1px solid #3a404a;
    border-bottom: none; border-top-left-radius: 4px; border-top-right-radius: 4px; }
QTabBar::tab:selected { background: #2f6fbf; color: white; }
"""
