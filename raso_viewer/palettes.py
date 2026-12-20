# -*- coding: utf-8 -*-
"""
Палитры водопада: опорные точки (0..1 -> RGB), линейная интерполяция между ними.

Встроенные: viridis, inferno, hot, gray — по 4–5 опорных точек;
MagicBlue, Topo, Uranium (автор палитр — Дробанов Артем Федорочик, R1QAE) —
полные 256-точечные, зашиты в код в hex-представлении (данные — из
*MAGICBLUE/TOPO/URANIUM*_PALETTE_24_bit_[RGB].raw).

apply_palette — numpy-часть (без зависимостей от Qt), удобна для тестов;
rgb_to_qimage — мост в QImage (общая память с массивом, буфер должен жить
столько же, сколько QImage).
"""

import warnings

import numpy as np

# Размер сетки LUT для быстрого прохода apply_palette: 2^16 уровней на канал.
# Палитра линейна между опорными точками, поэтому nearest-выборка по плотной
# сетке даёт погрешность <= ~0.01 уровня цвета. На итоговом uint8 возможно
# расхождение в 1 уровень иногда (≈0.1% пикселей, только у крутых градиентов
# палитры — hot/inferno), у границ округления; за порогом восприятия.
# Зато на полном снимке (~100 Мп) полный проход рендера (мин/макс + палитра)
# замерен в ~3x быстрее и без многогигабайтных float64 временных массивов.
_LUT_SIZE = 1 << 16

PALETTES = {
    "viridis": [
        (0.00, (68, 1, 84)), (0.25, (59, 82, 139)), (0.50, (33, 145, 140)),
        (0.75, (94, 201, 98)), (1.00, (253, 231, 37)),
    ],
    "inferno": [
        (0.00, (0, 0, 4)), (0.25, (87, 16, 110)), (0.50, (188, 55, 84)),
        (0.75, (249, 142, 9)), (1.00, (252, 255, 164)),
    ],
    "hot": [
        (0.00, (0, 0, 0)), (0.35, (255, 0, 0)),
        (0.70, (255, 255, 0)), (1.00, (255, 255, 255)),
    ],
    "gray": [
        (0.00, (0, 0, 0)), (1.00, (255, 255, 255)),
    ],
}


def _stops_to_lut(palette):
    """Опорные точки палитры -> uint8 LUT (_LUT_SIZE, 3): точное значение
    np.interp на равномерной сетке 0..1. Строится один раз на палитру
    и кэшируется (_lut_cache)."""
    stops = PALETTES.get(palette)
    if stops is None:
        raise ValueError("неизвестная палитра: {} (доступны: {})".format(
            palette, ", ".join(PALETTES)))
    x = np.array([s[0] for s in stops])
    rgb = np.array([s[1] for s in stops], dtype=np.float64)
    grid = np.linspace(0.0, 1.0, _LUT_SIZE)
    lut = np.empty((_LUT_SIZE, 3), dtype=np.float64)
    for c in range(3):
        lut[:, c] = np.interp(grid, x, rgb[:, c])
    # округление, а не усечение: иначе погрешность float (1 ULP) сдвигает
    # цвет на уровень вниз (например, 54.999... -> 54 вместо 55)
    return np.round(lut).astype(np.uint8)


_lut_cache = {}


def _get_lut(palette):
    lut = _lut_cache.get(palette)
    if lut is None:
        lut = _stops_to_lut(palette)
        _lut_cache[palette] = lut
    return lut


def apply_palette(norm, palette="viridis"):
    """[0..1] float (H, W) -> uint8 RGB (H, W, 3).

    Через LUT 2^16 уровней (см. _LUT_SIZE): один проход без float64
    временных массивов — на полном снимке (~100 Мп) сам проход по палитре
    в несколько раз быстрее, чем np.interp по каналам."""
    lut = _get_lut(palette)
    flat = np.clip(np.asarray(norm, dtype=np.float32).ravel(), 0.0, 1.0)
    # NaN (если протёк из повреждённых данных) -> 0: клип NaN не заменяет,
    # а некорректный astype(int32) дал бы индекс вне LUT (IndexError)
    flat = np.nan_to_num(flat)
    # +0.5 — округление до ближайшего уровня сетки (без него — срезание вниз)
    idx = (flat * (_LUT_SIZE - 1) + 0.5).astype(np.int32)
    return lut[idx].reshape(norm.shape + (3,))


def gradient_bar(palette, height, width=16):
    """Вертикальный градиент палитры (сверху максимум) для цветовой шкалы:
    uint8 RGB (height, width, 3)."""
    grad = np.linspace(1.0, 0.0, height).reshape(-1, 1)
    grad = np.repeat(grad, width, axis=1)
    return apply_palette(grad, palette)


def apply_palette_chunked(data, vmin, palette, chunk_rows=None):
    """Ленивый RGB-рендер больших снимков построчно: нормализация + палитра
    по строкам, без гигантских промежуточных массивов.

    data — float-матрица (rows, W) дБ (можно memmap); vmin — нижний уровень
    (None — минимум данных, считается по всем строкам за один проход min);
    верх нормализации — максимум данных (один проход max). chunk_rows —
    размер блока строк (по умолчанию — временные буферы ~64 МБ). Возвращает
    uint8 (rows, W, 3).

    NaN/Inf (повреждённый файл, у v1 нет контрольных сумм) не роняют рендер:
    lo/hi берутся по конечным значениям (nanmin/nanmax), а NaN/±Inf внутри
    блока заменяются на lo (низ шкалы).

    Совпадает с путём normalize_db + apply_palette с точностью <= 1 шага
    сетки LUT (доли уровня цвета): отличается лишь порядок арифметики
    ((v - lo) * scale вместо (v - lo) / (hi - lo)) и построчный порядок
    выделения памяти — в нём и экономия ОЗУ на больших файлах (пик ~ итоговый
    RGB + чанк, а не копия файла + float64-временные массивы)."""
    lut = _get_lut(palette)
    arr = np.asarray(data)
    rows, cols = arr.shape
    if chunk_rows is None:
        chunk_rows = max(1, (1 << 26) // max(1, cols * 4))   # ~64 МБ на чанк
    # nanmin/nanmax игнорируют только NaN — Inf проходит насквозь; в этом
    # случае добиваем конечный диапазон почанково (без больших временных
    # массивов: blk[m] копирует лишь конечные элементы чанка).
    # Предупреждение «All-NaN slice» подавляем: вырожденный случай ниже
    # обрабатывается явно (равномерный низ шкалы).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo = float(np.nanmin(arr)) if vmin is None else float(vmin)
        hi = float(np.nanmax(arr))
    if not (np.isfinite(lo) and np.isfinite(hi)):
        lo_f = hi_f = None
        for r0 in range(0, rows, chunk_rows):
            blk = arr[r0:r0 + chunk_rows]
            fin = blk[np.isfinite(blk)]
            if fin.size:
                bmin, bmax = float(fin.min()), float(fin.max())
                lo_f = bmin if lo_f is None else min(lo_f, bmin)
                hi_f = bmax if hi_f is None else max(hi_f, bmax)
        if lo_f is None:                  # данные целиком из NaN/Inf
            lo = hi = float("nan")
        else:
            lo = lo_f if vmin is None else float(vmin)
            hi = hi_f
    out = np.empty((rows, cols, 3), dtype=np.uint8)
    scale = float(_LUT_SIZE - 1) / (hi - lo) if hi > lo else 0.0
    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        if not hi > lo:
            # вырожденный диапазон (hi <= lo либо данные целиком из NaN):
            # равномерный низ шкалы
            out[r0:r1] = lut[0]
            continue
        # NaN -> lo (низ), ±Inf -> границы диапазона: иначе некорректный
        # astype(int32) даст индекс вне LUT (IndexError)
        block = np.nan_to_num(arr[r0:r1], nan=lo, posinf=hi, neginf=lo)
        # (v - lo) * scale — один временный массив на чанк; +0.5 —
        # округление до ближайшего уровня сетки
        idx = np.clip((block - lo) * scale + 0.5, 0.0, _LUT_SIZE - 1.0)
        out[r0:r1] = lut[idx.astype(np.int32)]
    return out


def rgb_to_qimage(rgb):
    """uint8 RGB (H, W, 3) -> QImage Format_RGB888.

    QImage разделяет память с массивом — вызывающий код обязан удерживать
    ссылку на rgb, пока QImage жив (см. WaterfallView._rgb_ref)."""
    from PyQt5.QtGui import QImage
    h, w, _ = rgb.shape
    return QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)


# ---------------------------------------------------------------------------
# Встроенные 256-точечные палитры (автор — Дробанов Артем Федорочик, R1QAE).
# Данные: 768 байт на палитру — сначала R (256), затем G (256), затем B
# (256); индекс 0 — тёмный конец. Источник: файлы *_PALETTE_24_bit_[RGB].raw
# из каталогов *.Cf (вне репозитория), проверены по PNG-превью.
# ---------------------------------------------------------------------------

def _cf_stops(rgb):
    """256-точечная палитра из 768-байтового массива RGB (R, G, B)."""
    return [(i / 255.0, (rgb[i], rgb[256 + i], rgb[512 + i]))
            for i in range(256)]


_MAGICBLUE_RGB = bytes.fromhex(
    "000001010101020202030303030404040505050506060606070707080808080909090a0a0a0a0b0b0b0c0c0c0c0d0d0d0e0e0e0e0f0f0f0f10101011111111121212131313131414141515151516161617171717181818181919191a1a1a1a1b"
    "1b1b1c1c1c1c1d1d1d1e1e1e1e1f1f1f2020202021212121222222232323232424242525252526262627272727282828292929292a2a2a2a2b2b2b2c2c2c2c2d2d2d2e2e2e2e2f2f2f3030303031313132323232333333333434343535353536"
    "363637373737383838393939393a3a3a3b3b3b3b3c3c3c3c3d3d3d3e3e3e3e3f3f3f4040404041414142424242434343444444444545454546464647474747480001010203030404050606070808090a0a0b0c0c0d0d0e0f0f10111112131314"
    "15151616171818191a1a1b1c1c1d1d1e1f1f2021212223232425252626272828292a2a2b2c2c2d2d2e2f2f3031313233333435353636373838393a3a3b3c3c3d3e3e3f3f4041414243434445454646474848494a4a4b4c4c4d4e4e4f4f505151"
    "5253535455555656575858595a5a5b5c5c5d5e5e5f5f6061616263636465656667676868696a6a6b6c6c6d6e6e6f6f7071717273737475757677777878797a7a7b7c7c7d7e7e7f7f8081818283838485858687878888898a8a8b8c8c8d8e8e8f"
    "909091919293939495959697979898999a9a9b9c9c9d9e9e9fa0a0a1a1a2a3a3000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f"
    "404142434445464748494a4b4c4d4e4f505152535455565758595a5b5c5d5e5f606162636465666768696a6b6c6d6e6f707172737475767778797a7b7c7d7e7f80808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e"
    "9fa0a1a2a3a4a5a6a7a8a9aaabacadaeafb0b1b2b3b4b5b6b7b8b9babbbcbdbebfc0c1c2c3c4c5c6c7c8c9cacbcccdcecfd0d1d2d3d4d5d6d7d8d9dadbdcdddedfe0e1e2e3e4e5e6e7e8e9eaebecedeeeff0f1f2f3f4f5f6f7f8f9fafbfcfdfe"
)


_TOPO_RGB = bytes.fromhex(
    "0002040507090b0c0e1012131517191b1c1e2022232527292a2c2e3031333537393a3c3e4041434547484a4c4c4c4c4c4c4b4b4b4b4b4b4b4b4b4b4a4a4a4a4a4a4a4a4a4a4a49494949494949494949484848484848494a4c4d4e4f50525354"
    "555758595a5b5d5e5f60616364656667696a6b6c6d6f70717274757677787a7b7c7e80828486888a8c8e9091939597999b9d9fa1a3a5a7a9abadafb1b3b5b7b9bbbcbec0c2c4c6c8caccced0d1d1d2d2d3d3d4d5d5d6d6d7d7d8d9d9dadadbdb"
    "dcdddddededfdfe0e1e1e2e2e3e3e4e5e5e6e6e7e7e8e9e9eaeaebebececededeeeeefeff0f1f1f2f2f3f3f4f4f5f5f6f6f7f8f8f9f9fafafbfbfcfcfdfdfefe0004070b0f12161a1d2125282c3033373b3e4246494d5155585c6063676b6e72"
    "76797d8184888c8f93979a9e9e9e9d9d9d9d9c9c9c9c9b9b9b9b9a9a9a9a999999999998989898979797979696969695959595949494959798999b9c9d9ea0a1a2a4a5a6a8a9aaabadaeafb1b2b3b5b6b7b8babbbcbebfc0c2c3c4c5c7c8c9cb"
    "cccdcdcececfcfd0d0d1d2d2d3d3d4d4d5d5d6d7d7d8d8d9d9dadbdbdcdcdddddededfe0e0e1e1e2e2e3e3e4e3e2e0dfdedddcdad9d8d7d6d5d3d2d1d0cfcdcccbcac9c7c6c5c4c3c1c0bfbebdbcbab9b8b7b6b4b3b2b0aeadaba9a7a6a4a2a0"
    "9f9d9b9997969492908f8d8b8988868482817f7d7b7978767472716f6d6b6a685c5f63666a6d7174787b7e8285898c9093979a9da1a4a8abafb2b5b9bcc0c3c7caced1d4d8dbdfe2e6e9edf0ebe6e1dbd6d1ccc7c2bdb7b2ada8a39e99938e89"
    "847f7a756f6a65605b56514b46413c37322d27221d18191b1c1e1f212224252628292b2c2e2f313233353638393b3c3d3f404243454648494a4c4d4f50525355565757585859595a5a5b5b5c5c5d5d5e5e5f5f60606161626263636464656566"
    "666767686869696a6a6b6b6c6a696766646361605e5d5b5a5857555452514f4e4c4a494746444341403e3d3b3a3837353432312f2e2c2b2a292827262524232221201f1e1d1c1b1a1918171514131211100f0e0d0c0b0a090807060504030201"
)

_URANIUM_RGB = bytes.fromhex(
    "0001020203040506060708090a0b0b0c0d0e0f0f1011121313141516171718191a1b1b1c1d1e1f202021222324242526272828292a2b2c2c2d2e2f303131323334353536373839393a3b3c3d3d3e3f4041414243444546464748494a4a4b4c4d"
    "4e4e4f5051525253545556575758595a5b5b5c5d5e5f5f6061626363646566676868696a6b6c6c6d6e6f707071727374747576777878797a7b7c7d7d7e7f808181828384858586878889898a8b8c8d8e8e8f9091929293949596969798999a9a"
    "9b9c9d9e9e9fa0a1a2a3a3a4a5a6a7a7a8a9aaababacadaeafafb0b1b2b3b4b4b5b6b7b8b8b9babbbcbcbdbebfc0c0c1c2c3c4c4c5c6c7c8c9c9cacbcccdcdce000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f"
    "202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f404142434445464748494a4b4c4d4e4f505152535455565758595a5b5c5d5e5f606162636465666768696a6b6c6d6e6f707172737475767778797a7b7c7d7e7f"
    "80808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9fa0a1a2a3a4a5a6a7a8a9aaabacadaeafb0b1b2b3b4b5b6b7b8b9babbbcbdbebfc0c1c2c3c4c5c6c7c8c9cacbcccdcecfd0d1d2d3d4d5d6d7d8d9dadbdcddde"
    "dfe0e1e2e3e4e5e6e7e8e9eaebecedeeeff0f1f2f3f4f5f6f7f8f9fafbfcfdfe00000000000000000000000000000000010101010101010101010101010101010101010101010101010101010101010102020202020202020202020202020202"
    "020202020202020202020202020202020303030303030303030303030303030303030303030303030303030303030303040404040404040404040404040404040404040404040404040404040404040405050505050505050505050505050505"
    "050505050505050505050505050505050606060606060606060606060606060606060606060606060606060606060606070707070707070707070707070707070707070707070707070707070707070708080808080808080808080808080808"
)

PALETTES["MagicBlue"] = _cf_stops(_MAGICBLUE_RGB)
PALETTES["Topo"] = _cf_stops(_TOPO_RGB)
PALETTES["Uranium"] = _cf_stops(_URANIUM_RGB)