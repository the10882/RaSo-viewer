# -*- coding: utf-8 -*-
"""
Парсер бинарного формата LSF v1 (спецификация LSF_SPEC.md).

Формат:
  - заголовок 64 байта, little-endian, magic "LSF1", version 1;
  - тело: поток строк по fft_size значений float32 (дБ), порядок бинов fftshift.

Чтение проверок следует разделу 10 спецификации:
  magic, version, разумность полей, остаток (size - 64) mod (N*4).

Только numpy + стандартная библиотека (json для sidecar).
"""

import json
import os
import struct
import warnings

import numpy as np

MAGIC = b"LSF1"
VERSION = 1
HEADER_SIZE = 64

AGG_NAMES = {0: "mean", 1: "max_hold", 2: "percentile"}

# Формат заголовка: <4s I Q Q I I I 4x Q 16s  (4+4+8+8+4+4+4+4+8+16 = 64)
_HEADER_STRUCT = struct.Struct("<4sIQQIII4xQ16s")


class LsfError(Exception):
    """Ошибка разбора LSF-файла."""


class LsfHeader:
    """Поля заголовка LSF v1 (спецификация, раздел 5)."""

    __slots__ = ("version", "center_freq_hz", "sample_rate_hz", "fft_size",
                 "accumulation_ms", "agg_type", "start_time_unix_ms")

    def __init__(self, version, center_freq_hz, sample_rate_hz, fft_size,
                 accumulation_ms, agg_type, start_time_unix_ms):
        self.version = version
        self.center_freq_hz = center_freq_hz
        self.sample_rate_hz = sample_rate_hz
        self.fft_size = fft_size
        self.accumulation_ms = accumulation_ms
        self.agg_type = agg_type
        self.start_time_unix_ms = start_time_unix_ms

    @property
    def agg_name(self):
        return AGG_NAMES.get(self.agg_type, "unknown")

    @property
    def row_bytes(self):
        return self.fft_size * 4

    def bin_freq_hz(self, i):
        """Абсолютная частота бина i (fftshift), Гц — раздел 6.2."""
        n = self.fft_size
        return self.center_freq_hz + (i - n // 2) * (self.sample_rate_hz / n)


class LsfFile:
    """Открытый LSF-файл: заголовок, данные (memmap), sidecar, предупреждения."""

    def __init__(self, path):
        self.path = os.path.abspath(path)
        size = os.path.getsize(self.path)
        if size < HEADER_SIZE:
            raise LsfError("файл меньше заголовка ({} байт): {}".format(size, path))

        with open(self.path, "rb") as f:
            head = f.read(HEADER_SIZE)

        magic, version, cf, sr, n, acc_ms, agg, t0, _res2 = \
            _HEADER_STRUCT.unpack_from(head, 0)

        # --- Проверки по разделу 10 ---
        if magic != MAGIC:
            raise LsfError("неверное магическое число {!r}: это не LSF v1".format(magic))
        if version != VERSION:
            raise LsfError("неподдерживаемая версия формата: {} (ожидается {})".format(version, VERSION))
        if n < 64 or (n & (n - 1)) != 0:
            raise LsfError("fft_size={} не является степенью двойки >= 64".format(n))
        if sr <= 0:
            raise LsfError("sample_rate_hz должен быть > 0, получено {}".format(sr))
        if acc_ms <= 0:
            raise LsfError("accumulation_ms должен быть > 0, получено {}".format(acc_ms))
        if agg > 2:
            raise LsfError("неизвестный agg_type={}".format(agg))

        self.header = LsfHeader(version, cf, sr, n, acc_ms, agg, t0)

        body = size - HEADER_SIZE
        rows, rem = divmod(body, self.header.row_bytes)
        self.warnings = []
        if rem:
            self.warnings.append(
                "файл обрезан: остаток {} байт (неполная последняя строка) — "
                "используются только {} полных строк".format(rem, rows))
            warnings.warn(self.warnings[-1])
        self.rows_total = rows

        # Данные: memmap формы (K, N), little-endian float32.
        if rows > 0:
            self.data = np.memmap(self.path, dtype="<f4", mode="r",
                                  offset=HEADER_SIZE, shape=(rows, n))
        else:
            self.data = np.zeros((0, n), dtype="<f4")

        # --- Sidecar (необязательный, раздел 8) ---
        self.sidecar = self._read_sidecar()
        if self.sidecar is not None:
            rw = self.sidecar.get("rows_written")
            if rw is not None and rw > self.rows_total:
                self.warnings.append(
                    "sidecar: rows_written={} > {} строк в файле — файл повреждён/обрезан".format(rw, self.rows_total))
                warnings.warn(self.warnings[-1])
            if self.sidecar.get("last_row_partial"):
                self.warnings.append(
                    "последняя строка неполная ({} мс из {} мс, кадров: {})".format(
                        self.sidecar.get("last_row_duration_ms", "?"),
                        self.header.accumulation_ms,
                        self.sidecar.get("last_row_frames", "?")))

    def _read_sidecar(self):
        """Sidecar: то же базовое имя, расширение .json (раздел 8.1)."""
        base, ext = os.path.splitext(self.path)
        sp = (base if ext else self.path) + ".json"
        if not os.path.exists(sp):
            return None
        try:
            with open(sp, "r", encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError) as e:
            self.warnings.append("sidecar не разобран: {}".format(e))
            warnings.warn(self.warnings[-1])
            return None

    @property
    def percentile(self):
        """pct для agg_type=2: только из sidecar, по умолчанию 50 (раздел 5)."""
        if self.sidecar and "percentile" in self.sidecar:
            return self.sidecar["percentile"]
        return 50 if self.header.agg_type == 2 else None

    def row_time_s(self, r):
        """Номинальное начало строки r в секундах от начала сессии (раздел 6.3)."""
        return r * self.header.accumulation_ms / 1000.0

    def summary(self):
        h = self.header
        return (
            "LSF v{}  {}\n"
            "  center_freq_hz     = {} ({:.6f} МГц)\n"
            "  sample_rate_hz     = {} ({:.6f} МГц)\n"
            "  fft_size           = {}  (df = {:.4} Гц)\n"
            "  accumulation_ms    = {}\n"
            "  agg_type           = {} ({})\n"
            "  start_time_unix_ms = {}\n"
            "  строк              = {}{}".format(
                h.version, os.path.basename(self.path),
                h.center_freq_hz, h.center_freq_hz / 1e6,
                h.sample_rate_hz, h.sample_rate_hz / 1e6,
                h.fft_size, h.sample_rate_hz / h.fft_size,
                h.accumulation_ms, h.agg_type, h.agg_name,
                h.start_time_unix_ms, self.rows_total,
                "  [sidecar: pct={}]".format(self.percentile) if self.sidecar else ""))


def open_lsf(path):
    """Открыть и разобрать LSF-файл -> LsfFile."""
    return LsfFile(path)