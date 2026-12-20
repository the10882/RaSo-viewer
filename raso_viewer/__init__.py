# -*- coding: utf-8 -*-
"""
RaSo-viewer — просмотрщик спектральных сессий в формате LSF v1 (PyQt5).

Модули пакета:
  lsf.py          — парсер бинарного формата LSF v1 (numpy + stdlib);
  palettes.py     — палитры (0..1 -> RGB) и конвертация numpy -> QImage;
  render.py       — чистые функции рендера: сжатие по X (срез/полный
                    рендер), нормализация, деления;
  widgets.py      — WaterfallView (QWidget: зум через x-step и увеличением
                    размера пикселя при x-step = 1, панорама, оси);
  main_window.py  — главное окно (тулбар, drag&drop, статус-бар);
  app.py          — CLI-вход: argparse + QApplication.
"""

__version__ = "0.5.0"