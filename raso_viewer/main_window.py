# -*- coding: utf-8 -*-
"""
MainWindow — главное окно RaSo-viewer.

Масштабирование — через x-step: зум/панорама в виджете порождают запрос
render_needed(x_step, center), окно дебаунсит запросы (QTimer) и перерисовывает
только видимый срез данных (to_display_window читает из memmap лишь нужные
колонки — открытие и зум не зависят от полного размера файла).

Тулбар: открыть файл, палитра, x-step (синхронизирован с зумом), нижний
уровень дБ (vmin), вписать в вид, сохранить PNG (панорама / поле зрения).
Поддерживается drag&drop файла .lsf; горячие клавиши Ctrl+O / Ctrl+S.
"""

import os

from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import (QAction, QCheckBox, QComboBox, QDoubleSpinBox,
                             QFileDialog, QLabel, QMainWindow, QMessageBox,
                             QSpinBox, QToolBar)

from . import __version__
from .lsf import LsfError, open_lsf
from .palettes import (PALETTES, apply_palette, apply_palette_chunked,
                       rgb_to_qimage)
from .render import normalize_db, to_display_window
from .widgets import RENDER_MARGIN, WaterfallView

LSF_FILTER = "LSF сессии (*.lsf);;Все файлы (*)"


class MainWindow(QMainWindow):
    def __init__(self, initial_x_step=None):
        super().__init__()
        self.setWindowTitle("RaSo-viewer {}".format(__version__))
        self.resize(1280, 800)

        self.lsf = None            # LsfFile или None
        self._path = None          # путь открытого файла
        self._initial_x_step = initial_x_step   # --x-step: стартовый зум
        self._pending_render = None              # отложенный (x_step, center)

        self.view = WaterfallView(self)
        self.setCentralWidget(self.view)
        self.view.render_needed.connect(self._on_render_needed)
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(60)       # склейка событий зума/панорамы
        self._render_timer.timeout.connect(self._render_pending)

        self._build_toolbar()
        self.setStatusBar(self.statusBar())
        self.statusBar().showMessage(
            "Откройте LSF-файл (Ctrl+O) или перетащите его в окно")

        self.setAcceptDrops(True)

    # ------------------------------------------------------------- тулбар

    def _build_toolbar(self):
        tb = QToolBar("Главная", self)
        tb.setMovable(False)
        self.addToolBar(tb)

        act_open = QAction("Открыть…", self)
        act_open.setShortcut("Ctrl+O")
        act_open.setToolTip("Открыть файл сессии .lsf")
        act_open.triggered.connect(self.choose_file)
        tb.addAction(act_open)

        act_save_pan = QAction("Сохранить панораму…", self)
        act_save_pan.setShortcut("Ctrl+S")
        act_save_pan.setToolTip("Сохранить весь снимок при x-step = 1 "
                                "(полное разрешение, без осей)")
        act_save_pan.triggered.connect(self.save_panorama)
        tb.addAction(act_save_pan)

        act_save_view = QAction("Сохранить поле зрения…", self)
        act_save_view.setShortcut("Ctrl+Shift+S")
        act_save_view.setToolTip("Сохранить текущий вид виджета "
                                 "(с осями и подписями)")
        act_save_view.triggered.connect(self.save_view)
        tb.addAction(act_save_view)

        act_fit = QAction("Вписать", self)
        act_fit.setToolTip("Вписать изображение в виджет")
        act_fit.triggered.connect(self.view.reset_view)
        tb.addAction(act_fit)

        tb.addSeparator()

        tb.addWidget(QLabel(" палитра ", self))
        self.combo_palette = QComboBox(self)
        self.combo_palette.addItems(sorted(PALETTES))
        self.combo_palette.setCurrentText("viridis")
        self.combo_palette.currentIndexChanged.connect(self.refresh)
        tb.addWidget(self.combo_palette)

        tb.addWidget(QLabel(" x-step ", self))
        self.spin_xstep = QSpinBox(self)
        self.spin_xstep.setRange(1, 4096)
        self.spin_xstep.setValue(1)
        self.spin_xstep.setToolTip(
            "Сжатие по X: K бинов в один пиксель (блочный max).\n"
            "Синхронизирован с зумом: колесо мыши меняет x-step, "
            "здесь можно задать вручную")
        self.spin_xstep.valueChanged.connect(self._on_xstep_spin)
        tb.addWidget(self.spin_xstep)

        self.chk_vmin = QCheckBox("vmin, дБ ", self)
        self.chk_vmin.setToolTip("Зафиксировать нижний уровень; "
                                 "снято — минимум данных")
        self.chk_vmin.toggled.connect(self._on_vmin_toggled)
        tb.addWidget(self.chk_vmin)

        self.spin_vmin = QDoubleSpinBox(self)
        self.spin_vmin.setRange(-200.0, 50.0)
        self.spin_vmin.setDecimals(1)
        self.spin_vmin.setValue(-100.0)
        self.spin_vmin.setEnabled(False)
        self.spin_vmin.valueChanged.connect(self.refresh)
        tb.addWidget(self.spin_vmin)

    def _on_vmin_toggled(self, checked):
        """Галка vmin: разблокировать/заблокировать спиннер и перерисовать
        (галка на — фиксированный нижний уровень; снята — минимум данных)."""
        self.spin_vmin.setEnabled(checked)
        self.refresh()

    # ---------------------------------------------------------- открытие

    def choose_file(self):
        start = os.path.dirname(self._path) if self._path else ""
        path, _flt = QFileDialog.getOpenFileName(self, "Открыть LSF-сессию",
                                                 start, LSF_FILTER)
        if path:
            self.open_file(path)

    def open_file(self, path):
        """Разобрать LSF и показать снимок; возвращает True при успехе."""
        try:
            lsf = open_lsf(path)
        except (LsfError, OSError) as e:
            QMessageBox.critical(self, "RaSo-viewer",
                                 "Ошибка разбора:\n{}".format(e))
            self.statusBar().showMessage("Ошибка: {}".format(e))
            return False
        if lsf.rows_total == 0:
            QMessageBox.critical(self, "RaSo-viewer",
                                 "В файле нет ни одной строки спектра")
            return False

        self.lsf = lsf
        self._path = lsf.path
        for w in lsf.warnings:
            print("ВНИМАНИЕ: {}".format(w))

        # стартовый рендер: fit-шаг (весь спектр в ширину вьюпорта) или --x-step
        self.view.clear_anchor()
        n = lsf.header.fft_size
        step = self._initial_x_step or self.view.fit_x_step(n)
        self._render_at(step, n / 2.0)
        if lsf.warnings:
            QMessageBox.warning(self, "RaSo-viewer",
                                "Предупреждения при разборе:\n- " +
                                "\n- ".join(lsf.warnings))
        return True

    # ------------------------------------------------------------- рендер

    def refresh(self):
        """Перерисовать текущий вид (смена палитры / vmin)."""
        if self.lsf is None or not self.view.has_waterfall():
            return
        self._render_at(self.view.info["x_step"], self.view.center_bin())

    def _on_render_needed(self, x_step, center):
        """Запрос от виджета (зум/панорама/spin): дебаунс — рендерим не чаще,
        чем раз в 60 мс, склеивая серию событий в последнее состояние."""
        self._pending_render = (int(x_step), float(center))
        if not self._render_timer.isActive():
            self._render_timer.start()

    def _render_pending(self):
        if self._pending_render is None:
            return
        x_step, center = self._pending_render
        self._pending_render = None
        self._render_at(x_step, center)

    def _render_at(self, x_step, center):
        """Отрендерить видимый срез [center ± обзор/2 с запасом] при x_step
        и показать. Читает из memmap только нужные колонки — быстро."""
        if self.lsf is None or x_step < 1:
            return
        n = self.lsf.header.fft_size
        x_step = min(int(x_step), n)
        palette = self.combo_palette.currentText()
        vmin_arg = self.spin_vmin.value() if self.chk_vmin.isChecked() else None
        vp = max(1, self.view.width())
        # обзор = ширина вьюпорта при данном x-step, плюс запас RENDER_MARGIN
        total = int(vp * x_step * (1.0 + 2.0 * RENDER_MARGIN)) + x_step
        x0 = max(0, min(int(center - total / 2.0), n - 1))
        x1 = min(n, x0 + total)
        # правую границу — по сетке блоков, чтобы не появилось
        # «полуширокий» пиксель посреди обзора
        x1 = min(n, ((x1 + x_step - 1) // x_step) * x_step)
        try:
            mat = to_display_window(self.lsf.data, x0, x1, x_step)
            norm, vmin, vmax = normalize_db(mat, vmin_arg)
            rgb = apply_palette(norm, palette)
        except (ValueError, MemoryError) as e:
            QMessageBox.critical(self, "RaSo-viewer",
                                 "Ошибка рендера:\n{}".format(e))
            return

        h = self.lsf.header
        info = {
            "rows": self.lsf.rows_total,
            "acc_s": h.accumulation_ms / 1000.0,
            "start_time_unix_ms": h.start_time_unix_ms,
            "f_left_mhz": (h.center_freq_hz - h.sample_rate_hz / 2.0) / 1e6,
            "f_right_mhz": (h.center_freq_hz + h.sample_rate_hz / 2.0) / 1e6,
            "vmin": vmin,
            "vmax": vmax,
            "palette": palette,
            "fft_size": n,
            "x_step": x_step,
            "x_lo_bin": (x0 // x_step) * x_step,
        }
        self.view.set_waterfall(rgb, info)
        self._sync_xstep_spin(x_step)

        self.statusBar().showMessage(
            "{}  —  {} строк × {} бинов   x-step={} ({} px)   "
            "dt={:.3f} с   df={:.2f} Гц   cf={:.3f} МГц   fs={:.3f} МГц   "
            "agg={}{}".format(
                os.path.basename(self._path), self.lsf.rows_total, n,
                x_step, rgb.shape[1], info["acc_s"],
                h.sample_rate_hz / h.fft_size,
                h.center_freq_hz / 1e6, h.sample_rate_hz / 1e6, h.agg_name,
                "   [{}] предупреждений".format(len(self.lsf.warnings))
                if self.lsf.warnings else ""))

    def _sync_xstep_spin(self, x_step):
        """Показать текущий x-step в спиннере, не порождая обратный цикл."""
        v = max(self.spin_xstep.minimum(),
                min(x_step, self.spin_xstep.maximum()))
        if self.spin_xstep.value() != v:
            self.spin_xstep.blockSignals(True)
            self.spin_xstep.setValue(v)
            self.spin_xstep.blockSignals(False)

    def _on_xstep_spin(self, value):
        """Ручной x-step из спиннера — вокруг текущего центра обзора."""
        if self.lsf is None or not self.view.has_waterfall():
            return
        self.view.set_x_step(value)

    # -------------------------------------------------------------- PNG

    def _default_save_path(self, suffix=""):
        """Стартовый путь сохранения: имя открытого файла без расширения
        (иначе Qt дописывает .png к .lsf — получается сессия.lsf.png)."""
        if self._path:
            base = os.path.splitext(self._path)[0]
            return base + suffix + ".png"
        return ""

    def save_panorama(self):
        """Сохранить весь снимок при x-step = 1: полное разрешение
        (fft_size пикселей в ширину), текущая палитра и vmin, без осей.

        Порядок: сначала диалог сохранения, потом рендер — иначе полный
        рендер (сотни МБ) выглядит как зависание окна."""
        if self.lsf is None:
            QMessageBox.information(self, "RaSo-viewer",
                                    "Сначала откройте LSF-файл")
            return
        path, _flt = QFileDialog.getSaveFileName(
            self, "Сохранить панораму",
            self._default_save_path("_panorama"), "PNG (*.png)")
        if not path:
            return
        palette = self.combo_palette.currentText()
        vmin_arg = self.spin_vmin.value() if self.chk_vmin.isChecked() \
            else None
        try:
            # построчно (нормализация + палитра по блокам строк): без полной
            # float-копии файла и float64-временных массивов — пик ОЗУ около
            # итогового RGB вместо ~3 ГБ на полном снимке
            rgb = apply_palette_chunked(self.lsf.data, vmin_arg, palette)
        except (ValueError, MemoryError) as e:
            QMessageBox.critical(self, "RaSo-viewer",
                                 "Ошибка рендера:\n{}".format(e))
            return
        img = rgb_to_qimage(rgb)   # rgb должен жить до записи — держим ссылку
        if img.save(path, "PNG"):
            self.statusBar().showMessage("Панорама сохранена: {} ({}×{})"
                                         .format(path, img.width(),
                                                 img.height()))
        else:
            QMessageBox.critical(self, "RaSo-viewer",
                                 "Не удалось сохранить PNG: {}".format(path))

    def save_view(self):
        """Сохранить текущее поле зрения: что сейчас на экране,
        с осями, подписями и цветовой шкалой."""
        if not self.view.has_waterfall():
            QMessageBox.information(self, "RaSo-viewer",
                                    "Нет снимка для сохранения")
            return
        path, _flt = QFileDialog.getSaveFileName(
            self, "Сохранить поле зрения",
            self._default_save_path("_view"), "PNG (*.png)")
        if not path:
            return
        pix = self.view.grab_widget()
        if pix.save(path, "PNG"):
            self.statusBar().showMessage("Поле зрения сохранено: {} ({}×{})"
                                         .format(path, pix.width(),
                                                 pix.height()))
        else:
            QMessageBox.critical(self, "RaSo-viewer",
                                 "Не удалось сохранить PNG: {}".format(path))

    # --------------------------------------------------------- drag&drop

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if urls:
            self.open_file(urls[0].toLocalFile())
            event.acceptProposedAction()

    def closeEvent(self, event):
        # освободить memmap, иначе на Windows файл не удалить/не переименовать
        if self.lsf is not None:
            try:
                self.lsf.data._mmap.close()
            except Exception:
                pass
            self.lsf = None
        super().closeEvent(event)