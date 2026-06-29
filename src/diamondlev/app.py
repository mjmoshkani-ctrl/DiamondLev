import sys

from PyQt6.QtWidgets import QApplication

from diamondlev.gui.main_window import DiamondLevMainWindow


def main() -> int:
    app = QApplication(sys.argv)
    win = DiamondLevMainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

