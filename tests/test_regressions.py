# -*- coding: utf-8 -*-
"""
Регрессионные тесты RaSo-viewer (без зависимостей кроме numpy и stdlib):
  1. to_display_window — согласованный клампинг границ (баг пустого хвоста);
  2. NaN/Inf в данных — рендер не падает (IndexError на индексе LUT);
  3. эквивалентность apply_palette_chunked и normalize_db + apply_palette;
  4. парсер LSF: обрезанный файл, неверная магия.

Запуск из корня репозитория:
    python tests/test_regressions.py
"""

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from raso_viewer.lsf import HEADER_SIZE, LsfError, _HEADER_STRUCT, open_lsf
from raso_viewer.palettes import (apply_palette, apply_palette_chunked,
                                  _get_lut)
from raso_viewer.render import (normalize_db, to_display_matrix,
                                to_display_window)

PASSED = 0


def ok(name):
    global PASSED
    PASSED += 1
    print("  OK  {}".format(name))


# ---------------------------------------------------------------- to_display_window

def test_display_window_clamp():
    """Границы x0/x1 клампятся согласованно: пустое окно -> пустая матрица,
    без ValueError на пустом хвостовом срезе (баг: x0 == n)."""
    d = np.arange(8 * 100, dtype="<f4").reshape(100, 8)

    m = to_display_window(d, 8, 8, 2)          # x0 == n: раньше падало
    assert m.shape == (100, 0), m.shape
    ok("x0 == n -> пустой срез, без исключения")

    m = to_display_window(d, 5, 3, 1)          # x1 < x0
    assert m.shape[0] == 100 and m.shape[1] == 0, m.shape
    ok("x1 < x0 -> пустой срез")

    m = to_display_window(d, -10, 99, 3)       # обе за границами
    assert m.shape == (100, 3), m.shape        # 0..8 при x_step=3: 2 блока + хвост
    ok("x0 < 0, x1 > n -> клампинг, 2 блока + хвост = 3 px")

    # блоки выровнены по абсолютной сетке: окно, сдвинутое на целый блок,
    # совпадает со срезом более широкого окна (картинка не «дрейфует»)
    a = to_display_window(d, 0, 8, 2)          # 4 блока
    b = to_display_window(d, 2, 8, 2)          # те же блоки, кроме первого
    assert np.array_equal(a[:, 1:], b), (a.shape, b.shape)
    ok("выравнивание блоков по сетке x_step")

    # хвост: неполный блок у правого края сохраняется одним пикселем
    m = to_display_window(d, 0, 8, 3)
    assert m.shape == (100, 3), m.shape        # [0..6) 2 блока + [6..8) хвост
    ok("неполный хвост сохраняется пикселем")


def test_display_matrix_tail():
    """to_display_matrix отбрасывает неполный хвост (текущее поведение)."""
    d = np.arange(12, dtype="<f4").reshape(1, 12)
    m = to_display_matrix(d, 5)
    assert m.shape == (1, 2), m.shape          # 12 // 5 = 2 полных блока
    ok("to_display_matrix: хвост отброшен, блоки равные")


# ---------------------------------------------------------------- NaN / Inf

def test_nan_chunked():
    """NaN/Inf не роняют apply_palette_chunked; NaN -> низ шкалы."""
    d = np.array([[np.nan, 1.0, 2.0],
                  [3.0, np.inf, np.nan],
                  [4.0, 5.0, -np.inf]], dtype="<f4")
    rgb = apply_palette_chunked(d, None, "viridis")
    assert rgb.shape == (3, 3, 3), rgb.shape
    # lo == 1.0, hi == 5.0 по конечным значениям: NaN и -inf -> lo (lut[0]),
    # +inf -> hi (последний уровень LUT)
    lut = _get_lut("viridis")
    assert np.array_equal(rgb[0, 0], lut[0])          # NaN -> lo
    assert np.array_equal(rgb[1, 1], lut[-1])         # +inf -> hi
    assert np.array_equal(rgb[2, 2], lut[0])          # -inf -> lo
    assert not np.array_equal(rgb[1, 0], lut[0])      # 3.0 — не низ шкалы
    ok("chunked: NaN/±Inf -> края шкалы, без IndexError")


def test_nan_all():
    """Данные целиком из NaN: lo/hi — NaN, рендер вырожденный (низ шкалы)."""
    d = np.full((4, 8), np.nan, dtype="<f4")
    rgb = apply_palette_chunked(d, None, "hot")
    assert rgb.shape == (4, 8, 3)
    lut = _get_lut("hot")
    assert np.all(rgb == lut[0])
    ok("chunked: все NaN -> равномерный низ шкалы")


def test_nan_normalize_and_apply():
    """normalize_db не пропускает NaN в норму; apply_palette терпим к NaN."""
    d = np.array([[np.nan, 1.0], [3.0, 5.0]], dtype="<f4")
    norm, lo, hi = normalize_db(d)
    assert np.isfinite(lo) and np.isfinite(hi), (lo, hi)
    assert np.all(np.isfinite(norm))
    ok("normalize_db: lo/hi конечны, NaN в норме заменён")

    rgb = apply_palette(np.array([[np.nan, 0.5]]))
    assert rgb.shape == (1, 2, 3)
    ok("apply_palette: NaN не роняет")


def test_chunked_equivalence():
    """apply_palette_chunked совпадает с normalize_db + apply_palette
    с точностью <= 1 уровня цвета (заявление в docstring)."""
    rng = np.random.default_rng(7)
    d = (rng.normal(-80.0, 20.0, (64, 512))).astype("<f4")
    d[3, 100] = -160.0
    d[5, 7] = 10.0
    a = apply_palette_chunked(d, None, "inferno", chunk_rows=7)
    norm, _lo, _hi = normalize_db(d)
    b = apply_palette(norm, "inferno")
    diff = np.abs(a.astype(int) - b.astype(int)).max()
    assert diff <= 1, diff
    ok("chunked == normalize+apply (расхождение <= 1 уровня)")

    # с фиксированным vmin
    a = apply_palette_chunked(d, -100.0, "gray")
    norm, _lo, _hi = normalize_db(d, -100.0)
    b = apply_palette(norm, "gray")
    assert np.abs(a.astype(int) - b.astype(int)).max() <= 1
    ok("chunked == normalize+apply при фиксированном vmin")


# ---------------------------------------------------------------- парсер LSF

def _write_lsf(path, rows, n=64, truncate=0):
    header = _HEADER_STRUCT.pack(b"LSF1", 1, 100_000_000, 2_048_000,
                                 n, 1000, 0, 1734300000000, b"\x00" * 16)
    assert len(header) == HEADER_SIZE
    body = np.zeros(rows * n, dtype="<f4").tobytes()
    if truncate:
        body = body[:-truncate]
    with open(path, "wb") as f:
        f.write(header + body)


def test_parser_truncated():
    """Обрезанный файл: полные строки + предупреждение (разделы 9/10 спека)."""
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "trunc.lsf")
        _write_lsf(p, rows=5, truncate=100)
        lsf = open_lsf(p)
        assert lsf.rows_total == 4, lsf.rows_total
        assert lsf.warnings and "обрезан" in lsf.warnings[0], lsf.warnings
        lsf.data._mmap.close()
        ok("обрезанный файл: 4 полные строки + предупреждение")


def test_parser_bad_magic():
    """Чужой файл: LsfError, а не молчаливый разбор."""
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "junk.lsf")
        with open(p, "wb") as f:
            f.write(b"NOTLSF" + b"\x00" * 200)
        try:
            open_lsf(p)
        except LsfError:
            ok("неверная магия -> LsfError")
        else:
            raise AssertionError("ожидался LsfError")


def main():
    print("to_display_window / to_display_matrix:")
    test_display_window_clamp()
    test_display_matrix_tail()
    print("NaN / Inf:")
    test_nan_chunked()
    test_nan_all()
    test_nan_normalize_and_apply()
    test_chunked_equivalence()
    print("парсер LSF:")
    test_parser_truncated()
    test_parser_bad_magic()
    print("\nВсе тесты пройдены: {}".format(PASSED))
    return 0


if __name__ == "__main__":
    sys.exit(main())