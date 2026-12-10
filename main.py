"""VisionGrasp 程序入口。

为了启动快（目标：主界面 ≤ 3 秒出现），这里只导入 Qt 和主窗口；
3D 视图（VTK）、点云算法（Open3D）、相机 SDK 都在窗口显示之后再加载。
"""
import sys
import time

T0 = time.perf_counter()


def main() -> int:
    from pathlib import Path
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    from app import log as applog
    applog.setup()

    if sys.platform == "win32":
        # 让任务栏显示本程序图标，而不是 python.exe 的图标
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("VisionGrasp")

    app = QApplication(sys.argv)
    app.setApplicationName("VisionGrasp")
    app.setWindowIcon(QIcon(str(Path(__file__).parent / "resources" / "logo" / "logo.ico")))

    from app.config import cfg
    from ui import i18n
    i18n.install(app, cfg.get("ui", {}).get("language", "zh"))   # 中英文切换，见 ui/i18n.py

    from ui.main_window import MainWindow
    win = MainWindow(startup_t0=T0)
    win.showMaximized()            # 打开就铺满屏幕（点“还原”是屏幕的 90%、居中）
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
