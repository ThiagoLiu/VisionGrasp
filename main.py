"""VisionGrasp 程序入口。

为了启动快（目标：主界面 ≤ 3 秒出现），这里只导入 Qt 和主窗口；
3D 视图（VTK）、点云算法（Open3D）、相机 SDK 都在窗口显示之后再加载。
"""
import sys
import time

T0 = time.perf_counter()


def main() -> int:
    from PySide6.QtWidgets import QApplication

    from app import log as applog
    applog.setup()

    app = QApplication(sys.argv)
    app.setApplicationName("VisionGrasp")

    from ui.main_window import MainWindow
    win = MainWindow(startup_t0=T0)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
