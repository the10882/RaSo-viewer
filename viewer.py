# -*- coding: utf-8 -*-
"""
RaSo-viewer — точка входа: просмотрщик LSF v1 ("снимок водопада") на PyQt5.

Ось X — частота (МГц, порядок fftshift уже в данных: слева -fs/2, справа +fs/2),
ось Y — время от начала сессии (сек), интенсивность (дБ) — цвет по палитре.

Использование:
    python viewer.py session.lsf                 # окно просмотра
    python viewer.py session.lsf --save out.png  # сохранить PNG и выйти
    python viewer.py session.lsf --palette hot --x-step 4 --vmin -100
"""

import sys

from raso_viewer.app import main

if __name__ == "__main__":
    sys.exit(main())