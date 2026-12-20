# -*- coding: utf-8 -*-
"""
WaterfallView — отображение снимка водопада.

Масштабирование — НЕ пиксельное (трансформации Qt исключены), а через
перерисовку с другим x-step: виджет хранит состояние «центр обзора в бинах
+ текущий x-step» и по зуму/панораме эмитит render_needed(x_step, center) —
MainWindow перерисовывает видимый срез данных (быстро: из memmap читаются
только нужные колонки). Изображение рисуется 1:1 по X, по Y растянуто на
высоту вьюпорта; по Y доступен зум (Ctrl + колесо или перетаскивание ПКМ) —
по умолчанию видна вся сессия.

Управление:
  колесо мыши        — зум: x_step меняется на ZOOM_STEP, точка под
                        курсором остаётся на месте; при x_step = 1
                        зум продолжается увеличением размера пикселей
                        (до MAX_ZOOM_PX, nearest-neighbour — без размытия);
  Ctrl + колесо      — зум по Y (времени): число видимых строк
                        увеличивается/уменьшается вокруг точки под
                        курсором (до MAX_ZOOM_Y);
  перетаскивание ЛКМ — панорама: по X в пределах отрендеренного запаса
                        (RENDER_MARGIN), при исчерпании запаса —
                        re-render вокруг нового центра; по Y — вместе
                        с X (при зуме по Y), без модификаторов;
  перетаскивание ПКМ — зум по Y перетаскиванием (вверх — приблизить);
  перетаскивание СКМ  — панорама только по Y (при зуме по Y;
                        альтернатива — Shift+ЛКМ): содержимое следует
                        за курсором, границы данных не выходят
                        за вьюпорт;
  reset_view()       — вписать весь спектр (запрос re-render с
                        x_step = ceil(fft_size / ширина)); сбрасывает
                        и зум по Y.

info — словарь с параметрами для осей:
    rows        — число строк (высота снимка);
    acc_s       — окно накопления, с;
    start_time_unix_ms — время начала записи, мс (ось времени — ЧЧ:ММ);
    f_left_mhz / f_right_mhz — границы полосы, МГц (fftshift);
    vmin / vmax — нормализация, дБ;
    palette     — имя палитры (для цветовой шкалы);
    fft_size    — бинов в спектре;
    x_step      — текущее сжатие (бинов на пиксель снимка);
    x_lo_bin    — левая граница отрендеренного окна, бины.
"""

import math

from PyQt5.QtCore import QPoint, QRect, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QPainter, QPen
from PyQt5.QtWidgets import QWidget

from .palettes import gradient_bar, rgb_to_qimage
from .render import freq_ticks, time_axis_marks

_WHITE = QColor(220, 220, 220)
_GRAY = QColor(150, 150, 150)
_BG_SEMI = QColor(16, 16, 16, 180)

# Запас рендера по краям обзора (доля ширины вьюпорта на каждую сторону):
# позволяет тащить картинку без перерисовки.
RENDER_MARGIN = 0.25


class WaterfallView(QWidget):
    """Виджет водопада: зум через x-step, панорама, оси поверх снимка."""

    ZOOM_STEP = 1.25
    MIN_X_STEP = 1
    MAX_X_STEP = 4096          # потолок зума/спиннера — совпадают
    MAX_ZOOM_PX = 64           # потолок увеличения пикселя при x_step = 1
    MAX_ZOOM_Y = 64            # потолок зума по Y (число «экранов» строк)

    # (x_step, центр в бинах) — просьба к MainWindow перерисовать срез
    render_needed = pyqtSignal(int, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._image = None       # QImage-источник (или None — пусто)
        self._rgb_ref = None     # удержание numpy-буфера QImage
        self.info = None         # dict с параметрами осей (см. docstring)
        self._dx = 0.0           # смещение снимка по X, px (панорама)
        self._keep = None        # якорь (бин, px): остаться на месте при re-render
        self._zoom_px = 1.0      # увеличение размера пикселя (при x_step = 1)
        self._zoom_y = 1.0       # зум по Y (времени): во столько раз видимых
        self._y_top = 0.0        # строк меньше общего числа; строка сверху
        self._drag_pos = QPoint()
        self._drag_y = False     # зажат ПКМ — перетаскивание = зум по Y
        self._bar_cache = None   # ((ключ), QImage) — кэш цветовой шкалы
        self._label_font = QFont("Arial", 8)

    # ------------------------------------------------------------------ API

    def has_waterfall(self):
        return self._image is not None

    def set_waterfall(self, rgb, info):
        """Показать снимок: rgb — uint8 (H, W, 3); info — параметры осей.

        Позиция сохраняется по якорю (_place_image): бин, находившийся под
        курсором при зуме/панораме, остаётся под курсором и после
        перерисовки — вид не «прыгает» в центр."""
        self._rgb_ref = rgb          # QImage разделяет память — держим ссылку
        # без copy(): QImage прямо на буфере rgb (ссылка выше гарантирует
        # его живучесть до следующей замены снимка); copy() на полном
        # снимке — лишние сотни МБ и время на каждый рендер
        self._image = rgb_to_qimage(rgb)
        self._bar_cache = None
        self.info = info
        self._place_image()
        self.update()

    def _place_image(self):
        """Куда поставить снимок: якорный бин — на место якоря (px), без
        якоря — центрирование; затем ограничить границами вьюпорта."""
        w = self._image.width() * self._zoom_px
        if self._keep is not None and self.info:
            step = self.info["x_step"]
            self._dx = self._keep[1] - \
                (self._keep[0] - self.info["x_lo_bin"]) / step * self._zoom_px
        else:
            self._dx = (self.width() - w) / 2.0
        lo, hi = self._dx_bounds()
        self._dx = min(max(self._dx, lo), hi)

    def grab_widget(self):
        """Снимок виджета целиком (с осями) — для экспорта PNG."""
        return self.grab()

    def reset_view(self):
        """Вписать весь спектр: запросить re-render с fit-шагом."""
        self.clear_anchor()
        if self._image is None or not self.info:
            return
        self.render_needed.emit(self.fit_x_step(),
                                self.info["fft_size"] / 2.0)

    def clear_anchor(self):
        """Сбросить якорь позиции, увеличение пикселя и зум по Y (другой
        файл, «Вписать»)."""
        self._keep = None
        self._zoom_px = 1.0
        self._zoom_y = 1.0
        self._y_top = 0.0

    def fit_x_step(self, fft_size=None):
        """x_step, вписывающий весь спектр в ширину вьюпорта."""
        if fft_size is None:
            fft_size = self.info["fft_size"] if self.info else 0
        if not fft_size:
            return self.MIN_X_STEP
        return max(self.MIN_X_STEP,
                   int(math.ceil(fft_size / max(1, self.width()))))

    def center_bin(self):
        """Бин в центре вьюпорта (для MainWindow). 1 px снимка = x_step бинов
        (при увеличении пикселя — x_step/zoom_px): пиксели переводятся в бины
        умножением на шаг и делением на увеличение."""
        if not self.info:
            return 0.0
        return self.info["x_lo_bin"] + \
            (self.width() / 2.0 - self._dx) * self.info["x_step"] / self._zoom_px

    def set_x_step(self, step):
        """Ручной x-step (спиннер тулбара): re-render вокруг текущего центра;
        увеличение пикселя сбрасывается к 1:1. Сверху ограничен fit-шагом —
        так же, как зум-аут мышью: x-step больше fit-шага сжал бы весь спектр
        в узкую полоску по центру виджета."""
        if self._image is None:
            return
        center = self.center_bin()
        self._zoom_px = 1.0
        step = max(self.MIN_X_STEP,
                   min(int(step), self.fit_x_step(), self.MAX_X_STEP))
        self.render_needed.emit(step, center)

    # ---------------------------------------------------------- зум/панора

    def wheelEvent(self, event):
        if self._image is None or not self.info:
            return
        zoom_in = event.angleDelta().y() > 0
        if event.modifiers() & Qt.ControlModifier:
            # Ctrl + колесо — зум по Y (времени) вокруг точки под курсором
            self._zoom_y_at(self._zoom_y * (self.ZOOM_STEP if zoom_in
                                            else 1.0 / self.ZOOM_STEP),
                            event.pos().y())
            event.accept()
            return
        step = self.info["x_step"]
        if zoom_in and step <= self.MIN_X_STEP:
            # x_step = 1: сжимать больше нечего — увеличиваем размер пикселя
            self._zoom_px_at(min(self.MAX_ZOOM_PX,
                                 self._zoom_px * self.ZOOM_STEP),
                             event.pos().x())
            event.accept()
            return
        if not zoom_in and self._zoom_px > 1.0:
            # сначала уменьшаем пиксели обратно к 1:1
            self._zoom_px_at(max(1.0, self._zoom_px / self.ZOOM_STEP),
                             event.pos().x())
            event.accept()
            return
        if zoom_in:                                          # приблизить (x-step)
            new_step = max(self.MIN_X_STEP, int(step / self.ZOOM_STEP))
        else:                                                # отдалить (x-step)
            # зум-аут не уходит дальше «всего спектра в ширину окна» —
            # иначе снимок превращается в полоску
            limit = self.fit_x_step()
            new_step = min(limit,
                           max(step + 1, int(round(step * self.ZOOM_STEP))))
        if new_step == step:
            event.accept()
            return
        # точка под курсором остаётся на месте (якорь для _place_image)
        bin_at = self._px_to_bin(event.pos().x())
        center = self.center_bin()
        new_center = bin_at + (center - bin_at) * (new_step / step)
        self._keep = (bin_at, float(event.pos().x()))
        self.render_needed.emit(new_step, new_center)
        event.accept()

    def _zoom_px_at(self, new_zoom, anchor_px):
        """Увеличение/уменьшение размера пикселей вокруг якоря (px): бин под
        курсором остаётся под курсором. Re-render не нужен — это чисто
        визуальный зум уже отрендеренного снимка."""
        if abs(new_zoom - self._zoom_px) < 1e-9:
            return
        bin_at = self._px_to_bin(anchor_px)
        self._zoom_px = new_zoom
        self._dx = anchor_px - \
            (bin_at - self.info["x_lo_bin"]) / self.info["x_step"] * new_zoom
        lo, hi = self._dx_bounds()
        self._dx = min(max(self._dx, lo), hi)
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._drag_pos = event.pos()
            event.accept()
        elif event.button() == Qt.RightButton:
            self._drag_pos = event.pos()
            self._drag_y = True      # перетаскивание ПКМ — зум по Y
            event.accept()
        elif event.button() == Qt.MiddleButton:
            self._drag_pos = event.pos()
            event.accept()           # перетаскивание СКМ — панорама по Y

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.RightButton:
            self._drag_y = False
            event.accept()

    def mouseMoveEvent(self, event):
        if self._image is None or not self.info:
            return
        # панорама по Y: СКМ или Shift+ЛКМ (при зуме по Y); содержимое
        # следует за курсором
        if (event.buttons() & Qt.MiddleButton) or \
                ((event.buttons() & Qt.LeftButton) and
                 (event.modifiers() & Qt.ShiftModifier)):
            d = event.pos().y() - self._drag_pos.y()
            self._drag_pos = event.pos()
            if d != 0 and self._zoom_y > 1.0:
                self._y_top -= d * self._vis_rows() / max(1, self.height())
                self._clamp_y()
                self.update()
            event.accept()
            return
        if self._drag_y:
            if not (event.buttons() & Qt.RightButton):
                self._drag_y = False     # кнопка отпущена вне виджета
                return
            d = self._drag_pos.y() - event.pos().y()   # вверх — приблизить
            self._drag_pos = event.pos()
            if d != 0:
                self._zoom_y_at(self._zoom_y * self.ZOOM_STEP ** (d / 50.0),
                                event.pos().y())
            event.accept()
            return
        if not (event.buttons() & Qt.LeftButton):
            return
        d = event.pos() - self._drag_pos
        self._drag_pos = event.pos()
        # по Y — панорама вместе с X (без модификаторов): содержимое
        # следует за курсором и по вертикали, пока есть зум по Y
        if d.y() != 0 and self._zoom_y > 1.0:
            self._y_top -= d.y() * self._vis_rows() / max(1, self.height())
            self._clamp_y()
            self.update()
        if d.x() == 0:
            return
        if self._image.width() * self._zoom_px <= self.width():
            return      # весь спектр виден — панорама не нужна
        lo, hi = self._dx_bounds()
        nd = self._dx + d.x()            # содержимое следует за курсором
        if lo <= nd <= hi:
            self._dx = nd
            self.update()
            return
        # запас отрендеренного окна исчерпан — re-render вокруг нового центра.
        # Якорь: бин под курсором останется под курсором после перерисовки,
        # поэтому при отпуске мыши вид не прыгает в центр.
        step = self.info["x_step"]
        if nd < lo:
            over, sign = lo - nd, 1.0
        else:
            over, sign = nd - hi, -1.0
        self._keep = (self._px_to_bin(event.pos().x()),
                      float(event.pos().x()))
        self._dx = lo if nd < lo else hi
        # px запаса -> бины: 1 px = x_step/zoom_px бинов
        new_center = self.center_bin() + sign * over * step / self._zoom_px
        self.render_needed.emit(step, new_center)
        event.accept()

    def resizeEvent(self, event):
        if self._image is not None:
            self._place_image()
        self.update()
        super().resizeEvent(event)

    def _dx_bounds(self):
        """Допустимые смещения _dx: снимок (с учётом увеличения пикселя)
        перекрывает вьюпорт (если может)."""
        vp = self.width()
        w = self._image.width() * self._zoom_px
        if w <= vp:
            c = (vp - w) / 2.0
            return c, c
        return float(vp - w), 0.0

    # ------------------------------------------------------------ зум по Y
    def _vis_rows(self):
        """Число строк, видимых в вьюпорте при текущем зуме по Y."""
        return max(1.0, self.info["rows"] / self._zoom_y)

    def _row_to_py(self, r):
        """Строка снимка -> пиксель вьюпорта по Y (с учётом _y_top)."""
        return (r - self._y_top) * max(1, self.height()) / self._vis_rows()

    def _py_to_row(self, py):
        """Пиксель вьюпорта по Y -> строка снимка."""
        return self._y_top + py * self._vis_rows() / max(1, self.height())

    def _clamp_y(self):
        """Удержать _y_top в границах данных (при _zoom_y >= 1 запас есть)."""
        self._y_top = min(max(self._y_top, 0.0),
                          max(0.0, self.info["rows"] - self._vis_rows()))

    def _zoom_y_at(self, new_zoom, anchor_py):
        """Зум по Y вокруг точки (px вьюпорта): строка под курсором
        остаётся под курсором (аналог _zoom_px_at по X)."""
        new_zoom = min(self.MAX_ZOOM_Y, max(1.0, new_zoom))
        if abs(new_zoom - self._zoom_y) < 1e-9:
            return
        anchor_row = self._py_to_row(anchor_py)
        self._zoom_y = new_zoom
        self._y_top = anchor_row - \
            anchor_py * self._vis_rows() / max(1, self.height())
        self._clamp_y()
        self.update()

    # ------------------------------------------------------------ отрисовка

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#101010"))
        if self._image is None or self.info is None:
            return

        vp_w, vp_h = self.width(), self.height()
        # по X — пиксели снимка, увеличенные в _zoom_px раз (nearest
        # neighbour — без размытия), по Y — снимок высотой vp_h * _zoom_y
        # (зум по Y), верх снимка смещён на строку _y_top
        painter.setRenderHint(QPainter.Antialiasing, False)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, False)
        painter.setClipRect(self.rect())
        top_px = -self._y_top * vp_h / self._vis_rows()
        painter.drawImage(QRectF(self._dx, top_px,
                                 float(self._image.width()) * self._zoom_px,
                                 float(vp_h) * self._zoom_y),
                          self._image)
        painter.setRenderHint(QPainter.Antialiasing, True)

        self._draw_freq_axis(painter)
        self._draw_time_axis(painter)
        self._draw_colorbar(painter)
        if self._zoom_px > 1.0:
            # индикатор: пиксели увеличены сильнее 1:1 (x_step = 1)
            self._draw_label(painter,
                             "{:g}x".format(round(self._zoom_px, 2)),
                             vp_w - 8, vp_h - 46, Qt.AlignRight)
        if self._zoom_y > 1.0:
            # индикатор: зум по Y (строк видно во столько раз меньше)
            self._draw_label(painter,
                             "Y {:g}x".format(round(self._zoom_y, 2)),
                             vp_w - 8, vp_h - 62, Qt.AlignRight)

    def _bin_to_px(self, b):
        return self._dx + (b - self.info["x_lo_bin"]) / self.info["x_step"] \
            * self._zoom_px

    def _px_to_bin(self, px):
        # 1 px снимка = x_step бинов (при увеличении — x_step/zoom_px):
        # пиксели -> бины умножением на шаг и делением на увеличение
        return self.info["x_lo_bin"] + \
            (px - self._dx) * self.info["x_step"] / self._zoom_px

    def _draw_label(self, painter, text, cx, cy, halign):
        """Подпись с тёмной подложкой; (cx, cy) — центр, halign — Qt.Align*."""
        painter.setFont(self._label_font)
        fm = painter.fontMetrics()
        tw = fm.horizontalAdvance(text)
        th = fm.height()
        if halign & Qt.AlignHCenter:
            x = cx - tw // 2
        elif halign & Qt.AlignRight:
            x = cx - tw
        else:
            x = cx
        y = cy - th // 2
        painter.fillRect(QRect(x - 1, y, tw + 2, th + 1), _BG_SEMI)
        painter.setPen(_WHITE)
        painter.drawText(QRect(x, y, tw + 2, th + 1),
                         Qt.AlignLeft | Qt.AlignVCenter, text)

    def _draw_freq_axis(self, painter):
        """Ось X: абсолютная частота, МГц. Деления адаптивны к видимому
        диапазону бинов. Позиции бинов — раздел 6.2 LSF_SPEC."""
        info = self.info
        vp_w = self.width()
        vp_h = self.height()
        n = float(info["fft_size"])
        f_left = info["f_left_mhz"]
        span = info["f_right_mhz"] - f_left
        if span <= 0 or n <= 0:
            return
        b0 = max(0.0, min(n, self._px_to_bin(0)))
        b1 = max(0.0, min(n, self._px_to_bin(vp_w)))
        if b1 <= b0:
            return
        f0 = f_left + b0 / n * span
        f1 = f_left + b1 / n * span
        for mhz, decimals in freq_ticks(f0, f1, vp_w):
            px = self._bin_to_px((mhz - f_left) / span * n)
            if px < -60 or px > vp_w + 60:
                continue
            painter.setPen(QPen(_GRAY, 1))
            painter.drawLine(int(px), vp_h - 5, int(px), vp_h)
            label = "{:.{d}f}".format(mhz, d=decimals)
            self._draw_label(painter, label, int(px), vp_h - 14,
                             Qt.AlignHCenter)
        self._draw_label(painter, "Частота, МГц", vp_w // 2, vp_h - 30,
                         Qt.AlignHCenter)

    def _draw_time_axis(self, painter):
        """Ось Y: реальное время записи — местные ЧЧ:ММ по start_time_unix_ms
        из заголовка LSF (деления выровнены по круглым минутам/часам);
        если время начала неизвестно (0) — секунды от начала сессии.

        Деления масштабируются под ВИДИМОЕ окно (зум по Y): шаг выбирается
        по видимой длительности, границы — по видимому диапазону строк."""
        info = self.info
        vp_h = self.height()
        acc_s = info["acc_s"]
        if acc_s <= 0:
            return
        # видимое окно: [_y_top, _y_top + видимые строки] в секундах
        t_vis = self._y_top * acc_s
        dur_vis = self._vis_rows() * acc_s
        marks, title = time_axis_marks(info.get("start_time_unix_ms", 0),
                                       dur_vis, vp_h, t_start_s=t_vis)
        for t_from_start, label in marks:
            # строка снимка -> py с учётом зума по Y; деления вне вида
            # (выше/ниже текущей полосы) отсекаются
            py = int(self._row_to_py(t_from_start / acc_s))
            if py < 0 or py > vp_h:
                continue
            painter.setPen(QPen(_GRAY, 1))
            painter.drawLine(0, py, 5, py)
            self._draw_label(painter, label, 8, py, Qt.AlignLeft)
        self._draw_label(painter, title, 8, 10, Qt.AlignLeft)

    def _draw_colorbar(self, painter):
        """Цветовая шкала дБ: фиксированная полоска в правом верхнем углу."""
        info = self.info
        vp_w = self.width()
        vp_h = self.height()
        bar_w, bar_h = 16, 180
        bar_h = min(bar_h, max(40, vp_h - 60))
        x = vp_w - bar_w - 14
        y = 12
        key = (info["palette"], info["vmin"], info["vmax"], bar_h)
        if self._bar_cache is None or self._bar_cache[0] != key:
            rgb = gradient_bar(info["palette"], bar_h, bar_w)
            self._bar_cache = (key, rgb_to_qimage(rgb).copy())
        painter.drawImage(QRect(x, y, bar_w, bar_h), self._bar_cache[1])
        painter.setPen(QPen(_GRAY, 1))
        painter.drawRect(QRect(x, y, bar_w, bar_h))
        vmin, vmax = info["vmin"], info["vmax"]
        for k in range(6):
            frac = k / 5.0
            ty = y + int(frac * (bar_h - 1))
            painter.drawLine(x + bar_w, ty, x + bar_w + 3, ty)
            db = vmax - frac * (vmax - vmin)
            self._draw_label(painter, "{:.0f}".format(db),
                             x + bar_w + 6, ty, Qt.AlignLeft)
        self._draw_label(painter, "дБ", x, y + bar_h + 12, Qt.AlignLeft)