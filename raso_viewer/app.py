# -*- coding: utf-8 -*-
"""
CLI-вход RaSo-viewer: разбор аргументов + запуск QApplication.

Режимы:
  python viewer.py session.lsf                      — окно просмотра;
  python viewer.py session.lsf --save out.png       — сохранить PNG (без окна);
  python viewer.py session.lsf --palette hot --x-step 4 --vmin -100.

PNG через --save — сам снимок полного разрешения (fft_size/x_step пикселей
в ширину), без осей. Экспорт «как на экране» (с осями) — Ctrl+S в окне.
"""

import argparse
import sys

from . import __version__
from .lsf import LsfError, open_lsf
from .palettes import PALETTES, apply_palette_chunked, rgb_to_qimage
from .render import to_display_matrix


def build_parser():
    ap = argparse.ArgumentParser(
        prog="viewer.py",
        description="RaSo-viewer: снимок водопада из LSF v1 (PyQt5)")
    ap.add_argument("lsf_file", nargs="?", help="файл .lsf")
    ap.add_argument("--save", metavar="PNG",
                    help="сохранить PNG снимка (полное разрешение, без осей) "
                         "и выйти (без окна)")
    ap.add_argument("--palette", default="viridis",
                    choices=sorted(PALETTES),
                    help="палитра (по умолчанию viridis)")
    ap.add_argument("--x-step", type=int, default=1, metavar="K",
                    help="в окне: стартовый зум (K бинов в пиксель, блочный "
                         "max); иначе x-step подбирается автоматически. "
                         "С --save: сжатие PNG (по умолчанию 1 — без сжатия)")
    ap.add_argument("--vmin", type=float, default=None,
                    help="нижний уровень дБ (по умолчанию — минимум данных)")
    ap.add_argument("--version", action="version",
                    version="RaSo-viewer {}".format(__version__))
    return ap


def save_offscreen(lsf_path, out_path, palette, x_step, vmin):
    """Отрендерить снимок и сохранить PNG без окна. 0 — успех."""
    try:
        lsf = open_lsf(lsf_path)
    except LsfError as e:
        print("Ошибка: {}".format(e), file=sys.stderr)
        return 2
    if lsf.rows_total == 0:
        print("Ошибка: в файле нет ни одной строки спектра", file=sys.stderr)
        return 2

    print(lsf.summary())
    for w in lsf.warnings:
        print("  ВНИМАНИЕ: {}".format(w), file=sys.stderr)

    # построчно (нормализация + палитра по блокам): memmap не копируется
    # целиком в ОЗУ, float64-временные массивы не создаются
    if x_step > 1:
        mat = to_display_matrix(lsf.data, x_step)
        rgb = apply_palette_chunked(mat, vmin, palette)
    else:
        rgb = apply_palette_chunked(lsf.data, vmin, palette)
    # rgb должен жить до записи QImage — держим ссылку локально
    img = rgb_to_qimage(rgb)
    if not img.save(out_path, "PNG"):
        print("Ошибка: не удалось сохранить {}".format(out_path),
              file=sys.stderr)
        return 2
    print("Сохранено: {} ({}x{})".format(out_path, img.width(), img.height()))
    return 0


def main(argv=None):
    args = build_parser().parse_args(argv)

    if args.x_step < 1:
        print("Ошибка: --x-step должен быть >= 1 (получено {})".format(
            args.x_step), file=sys.stderr)
        return 2

    if args.save:
        if not args.lsf_file:
            print("Ошибка: для --save нужен файл .lsf", file=sys.stderr)
            return 2
        return save_offscreen(args.lsf_file, args.save,
                              args.palette, args.x_step, args.vmin)

    from PyQt5.QtWidgets import QApplication
    from .main_window import MainWindow

    app = QApplication(sys.argv[:1])
    app.setApplicationName("RaSo-viewer")

    # --x-step в оконном режиме — стартовый зум (иначе x-step подбирается
    # автоматически: весь спектр в ширину виджета)
    win = MainWindow(initial_x_step=args.x_step if args.x_step > 1 else None)
    win.combo_palette.setCurrentText(args.palette)
    if args.vmin is not None:
        win.chk_vmin.setChecked(True)
        win.spin_vmin.setValue(args.vmin)
    # показать до загрузки: fit-шаг считается по реальной ширине виджета
    win.show()
    if args.lsf_file:
        win.open_file(args.lsf_file)
    return app.exec_()