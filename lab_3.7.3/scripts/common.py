# -*- coding: utf-8 -*-
"""
Общие функции для обработки лабораторной работы 3.7.3 «Длинные линии».

Чтение бинарных файлов осциллографа АКТАКОМ ADS-6142H (формат *.bin, сигнатура
"SPBXDS"): после 6 байт сигнатуры идёт длина JSON-заголовка (uint32, LE),
затем сам JSON с настройками каналов, затем для каждого включённого канала —
длина блока (uint32, LE) и отсчёты int16. Напряжение = отсчёт * Voltage_Rate,
шаг по времени = Adc_Data_Time.
"""
import json
import os
import re
import struct

import numpy as np
import matplotlib

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
FIG = os.path.join(HERE, "..", "figures")

# ---------------- параметры установки ----------------
L_CABLE = 50.0805        # м, длина кабеля (наклейка на бухте: 50 м 08 см 05 мм)
SIGMA_L = 0.005          # м
Z0 = 50.0                # Ом, волновое сопротивление РК 50-4-11 (согласованная нагрузка)
SIGMA_Z0 = 2.0           # Ом, допуск по ГОСТ 11326.3-79 (50 ± 2 Ом)
D_INNER = 1.37e-3        # м, диаметр центральной жилы
D_INSUL = 4.6e-3         # м, диаметр по изоляции (паспорт РК 50-4-11)
SIGMA_D_INSUL = 0.12e-3  # м
EPS0 = 8.8541878128e-12
MU0 = 4e-7 * np.pi
C_LIGHT = 299792458.0

# модель длинной линии (LC-цепочка)
L_CELL = 1.5e-3          # Гн
N_CELLS = 11            # звеньев: на плате 12 точек (ВХ, 10 клемм ряда, ВЫХ)


def _num(s):
    m = re.match(r"\(?\s*([-+\d.eE]+)\s*([a-zA-Zµ]*)", str(s))
    v = float(m.group(1))
    u = m.group(2)
    scale = {"ns": 1e-9, "us": 1e-6, "ms": 1e-3, "s": 1.0, "mv": 1e-3, "mV": 1e-3,
             "V": 1.0, "Hz": 1.0}
    for k, f in scale.items():
        if u == k:
            return v * f
    return v


def load_bin(name):
    """Возвращает dict: канал -> (t, U, header)."""
    path = name if os.path.isabs(name) else os.path.join(DATA, name)
    b = open(path, "rb").read()
    assert b[:6] == b"SPBXDS", path
    n = struct.unpack("<I", b[6:10])[0]
    s = re.sub(r",\s*([\]}])", r"\1", b[10:10 + n].decode("utf-8", "replace"))
    hdr = json.loads(s)
    i = 10 + n
    out = {}
    for ch in hdr["channel"]:
        if ch.get("Availability_Flag") != "TRUE":
            continue
        ln = struct.unpack("<I", b[i:i + 4])[0]
        i += 4
        raw = np.frombuffer(b[i:i + ln], dtype="<i2").astype(float)
        i += ln
        dt = _num(ch["Adc_Data_Time"])
        vr = _num(ch["Voltage_Rate"])
        t = np.arange(raw.size) * dt
        out[ch["Index"]] = (t, raw * vr, ch)
    return out


def sine_fit(t, y, f):
    """МНК-подгонка y = A cos(2 pi f t + phi) + c.  Возвращает комплексную амплитуду A e^{i phi}."""
    w = 2 * np.pi * f
    M = np.c_[np.cos(w * t), np.sin(w * t), np.ones_like(t)]
    c, *_ = np.linalg.lstsq(M, y, rcond=None)
    resid = y - M @ c
    return c[0] - 1j * c[1], np.std(resid)


def refine_freq(t, y, f0, rel=3e-3, n=301):
    """Уточнение частоты по максимуму амплитуды подгонки."""
    fs = np.linspace(f0 * (1 - rel), f0 * (1 + rel), n)
    a = [abs(sine_fit(t, y, f)[0]) for f in fs]
    k = int(np.argmax(a))
    if 0 < k < n - 1:   # параболическая интерполяция
        y0, y1, y2 = a[k - 1], a[k], a[k + 1]
        d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
        return fs[k] + d * (fs[1] - fs[0])
    return fs[k]


def linfit(x, y, sy=None, origin=False):
    """Взвешенный МНК для прямой. Возвращает (a, sa, b, sb, chi2_red)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    w = np.ones_like(y) if sy is None else 1.0 / np.asarray(sy, float) ** 2
    if origin:
        a = np.sum(w * x * y) / np.sum(w * x * x)
        r = y - a * x
        dof = max(len(x) - 1, 1)
        chi2 = np.sum(w * r * r) / dof
        sa = np.sqrt(1.0 / np.sum(w * x * x))
        if sy is None:
            sa *= np.sqrt(chi2)
        return a, sa, 0.0, 0.0, chi2
    S, Sx, Sy = w.sum(), (w * x).sum(), (w * y).sum()
    Sxx, Sxy = (w * x * x).sum(), (w * x * y).sum()
    D = S * Sxx - Sx ** 2
    a = (S * Sxy - Sx * Sy) / D
    b = (Sxx * Sy - Sx * Sxy) / D
    sa, sb = np.sqrt(S / D), np.sqrt(Sxx / D)
    r = y - a * x - b
    dof = max(len(x) - 2, 1)
    chi2 = np.sum(w * r * r) / dof
    if sy is None:
        sa *= np.sqrt(chi2)
        sb *= np.sqrt(chi2)
    return a, sa, b, sb, chi2


def setup_mpl():
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "savefig.bbox": "tight",
        "savefig.dpi": 200,
    })
    return plt


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"))


def chain_node_voltages(f, C, Rload, L=L_CELL, N=N_CELLS, Rs=50.0, rL=0.0):
    """Узловые напряжения LC-цепочки (рис. 3): ёмкости C/2 на крайних узлах, C — на
    внутренних, N катушек L (с активным сопротивлением rL). Генератор с ЭДС 1 В и
    внутренним сопротивлением Rs подключён к узлу 0, нагрузка Rload — к узлу N
    (np.inf — разомкнутый выход, 0 — закороченный)."""
    w = 2 * np.pi * f
    Y = np.zeros((N + 1, N + 1), complex)
    caps = [C / 2] + [C] * (N - 1) + [C / 2]
    for k in range(N + 1):
        Y[k, k] += 1j * w * caps[k]
    yl = 1.0 / (1j * w * L + rL)
    for k in range(N):
        Y[k, k] += yl
        Y[k + 1, k + 1] += yl
        Y[k, k + 1] -= yl
        Y[k + 1, k] -= yl
    I = np.zeros(N + 1, complex)
    Y[0, 0] += 1.0 / Rs
    I[0] = 1.0 / Rs
    if Rload == 0:
        Y[N, N] += 1e9
    elif np.isfinite(Rload):
        Y[N, N] += 1.0 / Rload
    return np.linalg.solve(Y, I)
