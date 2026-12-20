# -*- coding: utf-8 -*-
"""
Чистые функции рендера (без Qt): сжатие по X, нормализация дБ,
"круглые" деления оси частоты и оси времени. Легко тестировать без GUI.
"""

import math
import time

import numpy as np


def to_display_matrix(data, x_step=1):
    """(rows, N) дБ -> float32. x_step — степень сжатия по X (сколько бинов
    сворачивается в один пиксель блочным максимумом; пики сохраняются).
    По умолчанию 1 — без сжатия: ширина равна fft_size.

    float32 (а не float64) — для панорамы полного разрешения это вдвое
    меньший пик RAM (данные и так исходно float32 в файле)."""
    mat = np.asarray(data, dtype=np.float32)
    if x_step <= 1:
        return mat
    rows, cols = mat.shape
    tc = cols - (cols % x_step)   # отбрасываем неполный хвост, блоки равные
    if tc == 0:
        return mat
    blocks = mat[:, :tc].reshape(rows, tc // x_step, x_step)
    return blocks.max(axis=2)


def to_display_window(data, x0, x1, x_step=1):
    """Срез спектра [x0, x1), сжатый блочным максимумом; блоки выровнены
    по абсолютным индексам бинов (картинка не дрожит при панораме).

    Из data (memmap) читаются только запрошенные колонки — быстро и с
    малой памятью даже для больших файлов. Возвращает float32."""
    mat = np.asarray(data)
    n = mat.shape[1]
    rows = mat.shape[0]
    # обе границы клампятся в [0, n] согласованно — иначе при x0 == n
    # хвостовый срез mat[:, body_end:x1] оказывается пустым и .max() падает
    x0 = max(0, min(int(x0), n))
    x1 = max(0, min(int(x1), n))
    if x1 <= x0:
        return np.zeros((rows, 0), dtype=np.float32)
    if x_step <= 1:
        return np.array(mat[:, x0:x1])       # копия в свою память
    start = (x0 // x_step) * x_step          # выравнивание по сетке блоков
    grid_end = (n // x_step) * x_step        # конец последних полных блоков
    # тело — полные блоки сетки, пересекающие [x0, x1)
    body_end = min(grid_end, start + ((x1 - start) // x_step) * x_step)
    parts = []
    if body_end > start:
        body = mat[:, start:body_end]
        parts.append(body.reshape(rows, -1, x_step).max(axis=2))
    if x1 > body_end:
        # хвост: неполный блок у правого края файла (или обрезка окна не по
        # сетке) — один пиксель, бины хвоста не теряются
        parts.append(mat[:, body_end:x1].max(axis=1, keepdims=True))
    if not parts:
        return np.zeros((rows, 0), dtype=np.float32)
    return np.concatenate(parts, axis=1)


def normalize_db(mat, vmin=None):
    """Срез низа по минимуму, верх — по максимальному пику; -> [0..1], (vmin, vmax).

    NaN/Inf (повреждённый файл) в lo/hi не попадают: диапазон — по конечным
    значениям, а NaN/±Inf в норме заменяются на 0 — низ шкалы (иначе NaN
    протекает в индекс палитры и роняет рендер). Копия mat здесь мала:
    normalize_db вызывается для видимого окна, не для всего файла."""
    fin = mat[np.isfinite(mat)]
    if fin.size == 0:                     # данные целиком из NaN/Inf
        return np.zeros_like(mat), 0.0, 0.0
    lo = float(fin.min()) if vmin is None else float(vmin)
    hi = float(fin.max())
    if not hi > lo:
        return np.zeros_like(mat), lo, hi
    norm = (mat - lo) / (hi - lo)
    return np.nan_to_num(norm, nan=0.0), lo, hi


def _nice_mhz_step(span_mhz, width_px, min_px=100):
    """Выбрать "круглый" шаг делений (МГц: 1/2/5 x 10^k) так, чтобы число
    делений не превышало width_px / min_px. Плотность адаптивна к ширине:
    при сильном приближении делений мало, при общем виде — много."""
    max_ticks = max(2, width_px // min_px)
    raw = span_mhz / max_ticks
    if raw <= 0:
        return 1.0
    exp = math.floor(math.log10(raw))
    base = 10.0 ** exp
    for m in (1.0, 2.0, 5.0, 10.0):
        if raw <= m * base:
            return m * base
    return 10.0 * base


def nice_step(span, width_px, min_px=100):
    """"Круглый" шаг делений (1/2/5 x 10^k) для диапазона span при ширине
    width_px; min_px — минимальный пиксельный интервал между делениями."""
    return _nice_mhz_step(span, width_px, min_px)


def step_decimals(step):
    """Число знаков после запятой для подписей делений с данным шагом."""
    if step <= 0:
        return 0
    return max(0, -int(math.floor(math.log10(step))))


# «Круглые» шаги оси времени: 1 с … 24 ч (мелкие — для зума по Y)
_TIME_STEPS_S = (1, 2, 5, 10, 30, 60, 120, 300, 600, 900, 1800, 3600,
                 7200, 10800, 21600, 43200, 86400)


def time_tick_step(dur_s, height_px, min_px=60):
    """Шаг делений оси времени, с: наименьший «круглый» (10 с … 24 ч),
    при котором число делений не превышает height_px / min_px."""
    max_ticks = max(2, height_px // min_px)
    for s in _TIME_STEPS_S:
        if dur_s / s <= max_ticks:
            return s
    return _TIME_STEPS_S[-1]


def time_axis_marks(start_unix_ms, dur_s, height_px, min_px=60,
                    t_start_s=0.0):
    """Деления оси времени: список пар (секунды от начала сессии, подпись)
    и заголовок оси.

    dur_s — длительность ВИДИМОГО окна, t_start_s — его начало в секундах
    от начала сессии (для зума по Y: шаг и границы подгоняются под видимый
    фрагмент, а не под всю сессию).

    start_unix_ms > 0 — реальное местное время записи (start_time_unix_ms
    из заголовка LSF): деления выравниваются по круглым значениям минут /
    часов, подписи ЧЧ:ММ (ЧЧ:ММ:SS для шага < 1 мин, ДД.ММ для суточного).
    start_unix_ms == 0 — запасной вариант: секунды от начала сессии."""
    dur_s = float(dur_s)
    if start_unix_ms and start_unix_ms > 0:
        step = time_tick_step(dur_s, height_px, min_px)
        if step >= 86400:
            fmt = "%d.%m"
        elif step >= 60:
            fmt = "%H:%M"
        else:
            fmt = "%H:%M:%S"
        t0 = start_unix_ms / 1000.0            # эпоха, секунды
        a0 = t0 + t_start_s                    # начало видимого окна, эпоха
        a1 = a0 + dur_s
        k0 = int(math.ceil(a0 / step - 1e-9))
        k1 = int(math.floor(a1 / step + 1e-9))
        marks = [(k * step - t0,
                  time.strftime(fmt, time.localtime(k * step)))
                 for k in range(k0, k1 + 1)]
        return marks, "время (местное)"
    step = nice_step(dur_s, height_px, min_px)
    decimals = step_decimals(step)
    k0 = int(math.ceil(t_start_s / step - 1e-9))
    k1 = int(math.floor((t_start_s + dur_s) / step + 1e-9))
    marks = [(k * step, "{:.{d}f}".format(k * step, d=decimals))
             for k in range(k0, k1 + 1)]
    return marks, "время, с"


def freq_ticks(f_left_mhz, f_right_mhz, width_px, min_px=100):
    """Деления оси X: абсолютные частоты (МГц, точность подписи) в диапазоне
    [f_left_mhz, f_right_mhz] с "круглым" шагом, привязанным к сетке МГц.
    Соответствие частоты и положения — раздел 6.2 спецификации LSF:
    f(i) = center_freq_hz + (i - N/2) * fs/N (порядок fftshift)."""
    span = f_right_mhz - f_left_mhz
    if span <= 0:
        return []
    step = _nice_mhz_step(span, width_px, min_px)
    decimals = max(0, -int(math.floor(math.log10(step))))
    k0 = math.ceil(f_left_mhz / step)
    k1 = math.floor(f_right_mhz / step)
    return [(k * step, decimals) for k in range(k0, k1 + 1)]