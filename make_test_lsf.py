# -*- coding: utf-8 -*-
"""
Генератор синтетического тестового LSF v1 (для проверки viewer'а без реальных данных).

Создаёт файл test_session.lsf с заголовком по спецификации (раздел 5) и строками,
в которых есть "сигнал": шумовой пол около -100 дБ и узкополосный пик,
плавно дрейфующий по частоте и меняющийся по времени.

Запуск:  python make_test_lsf.py
"""

import struct

import numpy as np

from raso_viewer.lsf import HEADER_SIZE, _HEADER_STRUCT

CF = 100_000_000        # 100 МГц
FS = 2_048_000          # 2.048 МГц
N = 4096                # FFT size (степень двойки, >= 64)
ACC_MS = 1000           # окно накопления, мс
ROWS = 60               # количество строк
SEED = 42


def make_row(r, rng):
    """Строка r: шумовой пол + гауссов пик, дрейфующий по частоте."""
    row = -100.0 + rng.normal(0.0, 3.0, N)          # шум ~ -100 дБ
    # Пик: центр по частоте (drift), уровень пульсирует
    peak_pos = N * 0.5 + np.sin(r / 8.0) * N * 0.25   # в бинах (fftshift: N/2 = DC)
    level = -30.0 - 10.0 * (0.5 + 0.5 * np.sin(r / 5.0))
    sigma = N * 0.002
    x = np.arange(N)
    row += np.exp(-0.5 * ((x - peak_pos) / sigma) ** 2) * level
    # Второй слабый пик
    peak2 = N * 0.5 - N * 0.3
    row += np.exp(-0.5 * ((x - peak2) / (sigma * 2)) ** 2) * (-60.0)
    return np.clip(row, -160.0, 0.0).astype("<f4")


def main():
    rng = np.random.default_rng(SEED)
    header = _HEADER_STRUCT.pack(
        b"LSF1", 1, CF, FS, N, ACC_MS, 0,
        1734300000000, b"\x00" * 16)
    assert len(header) == HEADER_SIZE

    with open("test_session.lsf", "wb") as f:
        f.write(header)
        for r in range(ROWS):
            f.write(make_row(r, rng).tobytes())

    print("Создан test_session.lsf: {} строк x {} бинов".format(ROWS, N))


if __name__ == "__main__":
    main()