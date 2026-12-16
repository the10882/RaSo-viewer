# -*- coding: utf-8 -*-
"""
RaSo-viewer — просмотрщик LSF v1: "снимок водопада" (waterfall/spectrogram).

Ось X — частота (МГц, порядок fftshift уже в данных: слева -fs/2, справа +fs/2),
ось Y — время от начала сессии (сек), интенсивность (дБ) — цвет по палитре.

Нормализация: нижняя граница = минимум данных ("срезать низ по минимуму"),
верхняя = максимальный пик; значения мапятся в [0, 1] и прогоняются через палитру.

Зависимости: numpy, Pillow, tkinter (входная точка CLI).
matplotlib не используется (в текущем окружении несовместим с numpy 2.x).

Использование:
    python viewer.py session.lsf                 # окно просмотра
    python viewer.py session.lsf --save out.png  # сохранить PNG и выйти
    python viewer.py session.lsf --palette inferno --vmin -100
"""

import argparse
import math
import sys

import numpy as np
from PIL import Image

from lsf import open_lsf, LsfError

# ---------------------------------------------------------------------------
# Палитры: опорные точки (0..1 -> RGB), линейная интерполяция между ними.
# ---------------------------------------------------------------------------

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


def apply_palette(norm, palette="viridis"):
    """[0..1] float (H, W) -> uint8 RGB (H, W, 3)."""
    stops = PALETTES.get(palette)
    if stops is None:
        raise ValueError("неизвестная палитра: {} (доступны: {})".format(
            palette, ", ".join(PALETTES)))
    x = np.array([s[0] for s in stops])
    rgb = np.array([s[1] for s in stops], dtype=np.float64)
    out = np.empty(norm.shape + (3,), dtype=np.uint8)
    for c in range(3):
        # округление, а не усечение: иначе погрешность float (1 ULP) сдвигает
        # цвет на уровень вниз (например, 54.999... -> 54 вместо 55)
        out[..., c] = np.round(np.interp(norm, x, rgb[:, c])).astype(np.uint8)
    return out


def to_display_matrix(data, x_step=1):
    """(rows, N) дБ -> float64. x_step — степень сжатия по X (сколько бинов
    сворачивается в один пиксель блочным максимумом; пики сохраняются).
    По умолчанию 1 — без сжатия: ширина равна fft_size."""
    mat = np.asarray(data, dtype=np.float64)
    if x_step <= 1:
        return mat
    rows, cols = mat.shape
    tc = cols - (cols % x_step)   # отбрасываем неполный хвост, блоки равные
    if tc == 0:
        return mat
    blocks = mat[:, :tc].reshape(rows, tc // x_step, x_step)
    return blocks.max(axis=2)


def normalize_db(mat, vmin=None):
    """Срез низа по минимуму, верх — по максимальному пику; -> [0..1], (vmin, vmax)."""
    lo = float(mat.min()) if vmin is None else float(vmin)
    hi = float(mat.max())
    if hi <= lo:
        return np.zeros_like(mat), lo, hi
    return (mat - lo) / (hi - lo), lo, hi


def render_waterfall(mat_rgb):
    """RGB (H, W, 3) -> PIL.Image."""
    return Image.fromarray(mat_rgb, mode="RGB")


def _nice_mhz_step(span_mhz, width_px, min_px=100):
    """Выбрать "круглый" шаг делений (МГц: 1/2/5 x 10^k) так, чтобы число
    делений не превышало width_px / min_px. Плотность адаптивна к ширине
    изображения: при --x-step 1 (широкая картинка) делений много, при
    сильном сжатии по X — меньше."""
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


def draw_axes(img, lsf, vmin, vmax, palette="viridis",
              left=60, bottom=40, top=14, right=70):
    """Собрать итоговое изображение: водопад + подписи осей + цветовая шкала (dB)."""
    from PIL import ImageDraw, ImageFont

    w, h = img.size
    total_w = left + w + right
    total_h = top + h + bottom
    canvas = Image.new("RGB", (total_w, total_h), (16, 16, 16))
    canvas.paste(img, (left, top))
    d = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 12)
    except OSError:
        font = ImageFont.load_default()
    white, gray = (220, 220, 220), (150, 150, 150)

    n = lsf.header.fft_size
    fs = lsf.header.sample_rate_hz
    cf = lsf.header.center_freq_hz

    # --- Ось X: абсолютная частота, МГц (плотность делений адаптивна к ширине) ---
    # Позиции бинов — раздел 6.2 LSF_SPEC: f(i) = cf + (i - N/2) * fs/N;
    # здесь то же соответствие в непрерывном виде: слева -fs/2, справа +fs/2.
    f_left_mhz = (cf - fs / 2.0) / 1e6
    f_right_mhz = (cf + fs / 2.0) / 1e6
    span_mhz = f_right_mhz - f_left_mhz
    if span_mhz > 0:
        for mhz, decimals in freq_ticks(f_left_mhz, f_right_mhz, w):
            x = left + int(round((mhz - f_left_mhz) / span_mhz * w))
            label = "{:.{d}f}".format(mhz, d=decimals)
            d.line([(x, top + h), (x, top + h + 4)], fill=gray)
            try:
                tw = d.textlength(label, font=font)
            except AttributeError:      # Pillow < 9.2
                tw = len(label) * 7
            d.text((x - tw / 2, top + h + 6), label, fill=white, font=font)
    d.text((left + w // 2 - 40, total_h - 16), "Частота, МГц", fill=white, font=font)

    # --- Ось Y: время от начала сессии, сек ---
    acc_s = lsf.header.accumulation_ms / 1000.0
    dur_s = lsf.rows_total * acc_s
    for k in range(6):
        frac = k / 5.0
        y = top + int(frac * h)
        d.line([(left - 4, y), (left, y)], fill=gray)
        d.text((4, y - 6), "{:.0f}".format(frac * dur_s), fill=white, font=font)
    d.text((4, top), "время, с", fill=white, font=font)

    # --- Подпись параметров ---
    d.text((left + 2, top - 12),
           "{} строк x {} бинов   dt={:.3f} c   df={:.1f} Гц".format(
               lsf.rows_total, n, acc_s, fs / n),
           fill=gray, font=font)

    # --- Цветовая шкала (dB) справа ---
    bar_w, bar_h = 18, h
    bar_x = left + w + 16
    grad = np.linspace(1.0, 0.0, bar_h).reshape(-1, 1)
    grad = np.repeat(grad, bar_w, axis=1)
    bar_img = Image.fromarray(apply_palette(grad, palette), mode="RGB")
    canvas.paste(bar_img, (bar_x, top))
    for k in range(6):
        frac = k / 5.0
        y = top + int(frac * (bar_h - 1))
        db = vmax - frac * (vmax - vmin)
        d.line([(bar_x + bar_w, y), (bar_x + bar_w + 3, y)], fill=gray)
        d.text((bar_x + bar_w + 6, y - 6), "{:.0f}".format(db), fill=white, font=font)
    d.text((bar_x, top + bar_h + 6), "дБ", fill=white, font=font)
    return canvas


def show_window(canvas_img, title):
    """Показать изображение в окне tkinter (уменьшая с сохранением пропорций
    до ~1920x1000; на --save это не влияет — PNG сохраняется полного разрешения)."""
    import tkinter as tk
    from PIL import ImageTk

    root = tk.Tk()
    root.title(title)
    root.configure(bg="#101010")

    img = canvas_img
    max_w, max_h = 1920, 1000
    scale = min(1.0, max_w / img.size[0], max_h / img.size[1])
    if scale < 1.0:
        img = img.resize((max(1, int(img.size[0] * scale)),
                          max(1, int(img.size[1] * scale))), Image.NEAREST)

    photo = ImageTk.PhotoImage(img)
    label = tk.Label(root, image=photo, bg="#101010")
    label.image = photo  # удержать ссылку, иначе соберётся сборщиком мусора
    label.pack()
    root.lift()
    root.mainloop()


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="RaSo-viewer: снимок водопада из LSF v1")
    ap.add_argument("lsf_file", help="файл .lsf")
    ap.add_argument("--save", metavar="PNG", help="сохранить PNG и выйти (без окна)")
    ap.add_argument("--palette", default="viridis",
                    choices=sorted(PALETTES), help="палитра (по умолчанию viridis)")
    ap.add_argument("--x-step", type=int, default=1, metavar="K",
                    help="сжатие по X: K бинов в один пиксель (блочный max, "
                         "пики сохраняются); по умолчанию 1 — без сжатия")
    ap.add_argument("--vmin", type=float, default=None,
                    help="нижний уровень дБ (по умолчанию — минимум данных)")
    ap.add_argument("--no-window", action="store_true",
                    help="не открывать окно (только печать сводки)")
    args = ap.parse_args(argv)

    try:
        lsf = open_lsf(args.lsf_file)
    except LsfError as e:
        print("Ошибка: {}".format(e), file=sys.stderr)
        return 2
    if lsf.rows_total == 0:
        print("Ошибка: в файле нет ни одной строки спектра", file=sys.stderr)
        return 2

    print(lsf.summary())
    for w in lsf.warnings:
        print("  ВНИМАНИЕ: {}".format(w), file=sys.stderr)

    # Полное разрешение (fft_size x rows) или сжатие по X, нормализация, палитра
    if args.x_step < 1:
        print("Ошибка: --x-step должен быть >= 1 (получено {})".format(args.x_step),
              file=sys.stderr)
        return 2
    mat = to_display_matrix(lsf.data, args.x_step)
    norm, vmin, vmax = normalize_db(mat, args.vmin)
    rgb = apply_palette(norm, args.palette)
    img = render_waterfall(rgb)

    if args.save:
        out = draw_axes(img, lsf, vmin, vmax, palette=args.palette)
        out.save(args.save)
        print("Сохранено: {} ({}x{})".format(args.save, out.size[0], out.size[1]))
        return 0

    if not args.no_window:
        canvas = draw_axes(img, lsf, vmin, vmax, palette=args.palette)
        show_window(canvas, "RaSo-viewer — {}".format(args.lsf_file))
    return 0


if __name__ == "__main__":
    sys.exit(main())