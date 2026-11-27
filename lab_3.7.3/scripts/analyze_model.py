#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Модель длинной линии: LC-цепочка, L = 1.5 мГн, C = 47 нФ.

На плате 12 точек подключения: ВХ, ряд из 10 клемм, ВЫХ — т.е. N = 11 звеньев
(в описании работы нарисовано 10). Узлы нумеруются m = 0 (ВХ) … 11 (ВЫХ);
клемма ряда с номером k (0…9, как в именах файлов) — это узел m = k + 1.

Данные (папка data/model, свип R = 0 — файл resonans.csv в папке 3.7.3):
  * {1..10}khznew.bin — п. 3: синусоида 1…10 кГц, CH1 и CH2 на соседних
    клеммах, на выходе магазин R = 179.5 Ом (подобран по равенству амплитуд);
  * resonans.csv — п. 4: свип 2→40 кГц, R = 0, CH1 — ВХ, CH2 — узел 10;
  * rinf2.bin    — п. 4: свип 2→40 кГц, R = ∞, CH1 — ВХ, CH2 — ВЫХ (узел 11);
  * 52k*, 1057k*, 15k* — п. 5: R = 0, частоты трёх первых резонансов,
    CH1 — ВХ, CH2 на клемме k (файл 52k10.bin — это клемма 9).

Теория (идеальная цепочка):
  бегущая волна: sin(Δφ/2) = ν/ν0,  ν0 = 1/(π√(LC)),  R0 = √(L/C);
  резонансы R = 0:  N·Δφ = nπ        ->  ν_n = ν0·sin(nπ/2N);
  резонансы R = ∞:  N·Δφ = (n−½)π    ->  ν_n = ν0·sin((n−½)π/2N);
  стоячая волна при R = 0:  U_m ∝ sin(nπ(N−m)/N).
Запуск: python analyze_model.py
"""
import os
import re
import json
import struct
import numpy as np

from common import (DATA, load_bin, sine_fit, refine_freq, linfit, setup_mpl, save,
                    L_CELL, N_CELLS)

MDIR = os.path.join(DATA, "model")
C_NOM = 47e-9
R_MATCH = 179.5
NU0_NOM = 1 / (np.pi * np.sqrt(L_CELL * C_NOM))
R0_NOM = np.sqrt(L_CELL / C_NOM)


def find(name):
    for d in (MDIR, DATA, os.path.join(DATA, "..", "..")):
        p = os.path.join(d, name)
        if os.path.exists(p):
            return os.path.abspath(p)
    raise FileNotFoundError(name)


# ------------------------------------------------------------- п. 3: фазы
def phase_series():
    rows = []
    for k in range(1, 11):
        fn = {5: "5knznew.bin", 10: "10khzne.bin"}.get(k, f"{k}khznew.bin")
        d = load_bin(find(fn))
        t, y1, _ = d["CH1"]
        _, y2, _ = d["CH2"]
        f = refine_freq(t, y1, k * 1e3, rel=3e-2, n=801)
        z1, s1 = sine_fit(t, y1, f)
        z2, s2 = sine_fit(t, y2, f)
        dphi = np.angle(z1 / z2)               # отставание CH2 от CH1
        # погрешность фазы: шум подгонки / амплитуда, на √(число точек/2)
        sph = np.hypot(s1 / abs(z1), s2 / abs(z2)) / np.sqrt(len(t) / 2)
        rows.append((f, abs(z1), abs(z2), dphi, sph))
    return np.array(rows)


# ------------------------------------------------------------- п. 4: свипы
def sweep_blocks(t_get, n_total, dt, B=2000):
    """Разбивает запись на блоки по B точек; в каждом — частота по нулям CH1 и
    комплексные амплитуды обоих каналов (МНК). t_get(i, j) -> (y1, y2)."""
    tt = np.arange(B) * dt
    out = []
    for i in range(0, n_total - B, B):
        y1, y2 = t_get(i, i + B)
        y1 = y1 - y1.mean()
        y2 = y2 - y2.mean()
        s = np.signbit(y1)
        z = np.where(s[:-1] & ~s[1:])[0]
        if len(z) < 3:
            out.append((i * dt, 0, 0, 0))
            continue
        fr = (len(z) - 1) / ((z[-1] - z[0]) * dt)
        M = np.c_[np.cos(2 * np.pi * fr * tt), np.sin(2 * np.pi * fr * tt)]
        p1, *_ = np.linalg.lstsq(M, y1, rcond=None)
        p2, *_ = np.linalg.lstsq(M, y2, rcond=None)
        out.append((i * dt, fr, p1[0] - 1j * p1[1], p2[0] - 1j * p2[1]))
    return np.array(out, dtype=complex)


def read_sweep_bin(fn):
    f = open(fn, "rb")
    b = f.read(20000)
    n = struct.unpack("<I", b[6:10])[0]
    h = json.loads(re.sub(r",\s*([\]}])", r"\1", b[10:10 + n].decode()))
    off = 10 + n
    ch = {}
    for c in h["channel"]:
        if c.get("Availability_Flag") != "TRUE":
            continue
        f.seek(off)
        L = struct.unpack("<I", f.read(4))[0]
        vr = float(re.match(r"([\d.]+)", c["Voltage_Rate"]).group(1)) * 1e-3
        dt = float(re.match(r"([\d.]+)", c["Adc_Data_Time"]).group(1)) * 1e-6
        ch[c["Index"]] = (np.memmap(fn, dtype="<i2", mode="r", offset=off + 4, shape=(L // 2,)), vr, dt)
        off += 4 + L
    a1, v1, dt = ch["CH1"]
    a2, v2, _ = ch["CH2"]
    return sweep_blocks(lambda i, j: (a1[i:j] * v1, a2[i:j] * v2), len(a1), dt)


def read_sweep_csv(fn):
    cache = fn + ".npy"
    if os.path.exists(cache):
        a = np.load(cache, mmap_mode="r")
    else:
        try:
            import pandas as pd
            a = pd.read_csv(fn, skiprows=11, header=None, usecols=[1, 2],
                            dtype=np.float32, engine="c").to_numpy()
        except ImportError:
            a = np.loadtxt(fn, delimiter=",", skiprows=11, usecols=(1, 2), dtype=np.float32)
    with open(fn, encoding="latin-1") as f:
        head = [next(f) for _ in range(10)]
    dt = float(re.search(r"([\d.]+)uS", [l for l in head if l.startswith("Time interval")][0]).group(1)) * 1e-6
    return sweep_blocks(lambda i, j: (np.asarray(a[i:j, 0], float) * 1e-3,
                                      np.asarray(a[i:j, 1], float) * 1e-3), len(a), dt)


def sweep_pass(blk):
    """Самый длинный непрерывный проход свипа: частота (по линейной подгонке), H = U2/U1."""
    t, f = blk[:, 0].real, blk[:, 1].real
    idx = np.where(f > 1000)[0]
    segs = np.split(idx, np.where(np.diff(idx) > 5)[0] + 1)
    s = max(segs, key=len)[3:-3]
    p = np.polyfit(t[s], f[s], 1)
    ff = np.polyval(p, t[s])
    H = blk[s, 3] / blk[s, 2]
    return ff, H, np.abs(blk[s, 2]), p[0]


def resonances(ff, H, prom=1.12, w=20):
    A = np.convolve(np.abs(H), np.ones(5) / 5, "same")
    res = []
    for i in range(w, len(A) - w):
        if A[i] != A[i - w:i + w + 1].max():
            continue
        lo = min(A[max(0, i - 3 * w):i].min(), A[i:i + 3 * w].min())
        if A[i] < prom * lo:
            continue
        c = np.polyfit(ff[i - 6:i + 7], A[i - 6:i + 7], 2)
        nu = -c[1] / (2 * c[0])
        Am = np.polyval(c, nu)
        l, r = i, i
        while l > 0 and A[l] > Am / np.sqrt(2):
            l -= 1
        while r < len(A) - 1 and A[r] > Am / np.sqrt(2):
            r += 1
        res.append((nu, Am, nu / (ff[r] - ff[l])))
    return res


# ------------------------------------------------------------- п. 5: стоячие волны
def standing(prefix, f0):
    rows = []
    for k in range(10):
        fn = f"{prefix}{k}.bin"
        if prefix == "52k" and k == 9:
            fn = "52k10.bin"           # при записи клемма 9 названа «10»
        d = load_bin(find(fn))
        t, y1, _ = d["CH1"]
        _, y2, _ = d["CH2"]
        f = refine_freq(t, y1, f0, rel=3e-2, n=601)
        z1, _ = sine_fit(t, y1, f)
        z2, _ = sine_fit(t, y2, f)
        rows.append((k + 1, f, z1, z2))
    m = np.array([r[0] for r in rows])
    z1 = np.array([r[2] for r in rows])
    z2 = np.array([r[3] for r in rows])
    f = np.mean([r[1] for r in rows])
    # знак: проекция на фазу пучности
    ref = np.angle(z2[np.argmax(np.abs(z2))])
    signed = np.abs(z2) * np.cos(np.angle(z2) - ref)
    # узел 0 (ВХ) — сигнал CH1, узел 11 (ВЫХ) закорочен
    in0 = np.mean(np.abs(z1) * np.cos(np.angle(z1) - ref))
    m = np.r_[0, m, N_CELLS]
    signed = np.r_[in0, signed, 0.0]
    amp = np.r_[np.mean(np.abs(z1)), np.abs(z2), 0.0]
    return f, m, signed, amp


def main():
    plt = setup_mpl()
    print(f"N = {N_CELLS} звеньев; номиналы: ν0 = {NU0_NOM/1e3:.2f} кГц, R0 = {R0_NOM:.1f} Ом; подобрано R = {R_MATCH} Ом")

    # ---------------- п. 3
    ph = phase_series()
    f3, U1, U2, dphi, sph = ph.T
    print("\nп. 3: сдвиг фаз между соседними клеммами (R = 179.5 Ом)")
    print(" ν, кГц   U1, В   U2, В  U2/U1   Δφ, рад   Δφ, °   теория 2arcsin(ν/ν0), °")
    for r in ph:
        print(f" {r[0]/1e3:6.3f}  {r[1]:.3f}  {r[2]:.3f}  {r[2]/r[1]:.3f}  {r[3]:.4f}  {np.degrees(r[3]):6.2f}   {np.degrees(2*np.arcsin(r[0]/NU0_NOM)):6.2f}")
    a, sa, *_ = linfit(f3, np.sin(dphi / 2), origin=True)
    nu0_p = 1 / a
    print(f"МНК sin(Δφ/2) = ν/ν0 по всем точкам: ν0 = {nu0_p/1e3:.1f} ± {sa/a**2/1e3:.1f} кГц")
    lo = f3 < 6.5e3
    a_lo, sa_lo, *_ = linfit(f3[lo], np.sin(dphi[lo] / 2), origin=True)
    print(f"   то же для ν ≤ 6 кГц: ν0 = {1/a_lo/1e3:.1f} ± {sa_lo/a_lo**2/1e3:.1f} кГц")
    print(f"   разброс U1: {U1.min():.2f}…{U1.max():.2f} В, U2/U1: {np.min(U2/U1):.3f}…{np.max(U2/U1):.3f}")

    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
    nn = np.linspace(0, 11e3, 200)
    ax = axs[0]
    ax.errorbar(f3 / 1e3, np.degrees(dphi), yerr=np.degrees(sph), fmt="o", color="C3", ms=4, label="эксперимент")
    ax.plot(nn / 1e3, np.degrees(2 * np.arcsin(nn / NU0_NOM)), "--", color="k", lw=0.8,
            label=r"бегущая волна, $\nu_0$ = 37.9 кГц")
    ax.set_xlabel(r"$\nu$, кГц")
    ax.set_ylabel(r"$\Delta\varphi$, °")
    ax.set_xlim(0, 11)
    ax.set_ylim(0, None)
    ax.legend(fontsize=7, loc="upper left")
    ax = axs[1]
    ax.plot(f3 / 1e3, U2 / U1, "o", color="C3", ms=4)
    ax.axhline(1, ls="--", color="k", lw=0.8)
    ax.set_xlabel(r"$\nu$, кГц")
    ax.set_ylabel(r"$U_2/U_1$")
    ax.set_xlim(0, 11)
    ax.set_ylim(0.8, 1.2)
    fig.tight_layout()
    save(fig, "model_phase")

    # ---------------- п. 4
    sw = {}
    for key, fn, reader in (("R=0", "resonans.csv", read_sweep_csv), ("R=∞", "rinf2.bin", read_sweep_bin)):
        blk = reader(find(fn))
        ff, H, U1s, rate = sweep_pass(blk)
        res = resonances(ff, H)
        # первый резонанс может лежать у самого начала свипа (слева нет «долины»):
        # ищем максимум |H| в 2.4…4 кГц отдельно
        if key == "R=∞" and not any(2.4e3 < r[0] < 4e3 for r in res):
            m = (ff > 2.4e3) & (ff < 4e3)
            A = np.convolve(np.abs(H), np.ones(5) / 5, "same")
            i = np.where(m)[0][np.argmax(A[m])]
            if 6 <= i < len(A) - 6 and A[i] > 1.12 * A[m].min():
                c = np.polyfit(ff[i - 6:i + 7], A[i - 6:i + 7], 2)
                nu = -c[1] / (2 * c[0])
                Am = np.polyval(c, nu)
                r_ = i
                while r_ < len(A) - 1 and A[r_] > Am / np.sqrt(2):
                    r_ += 1
                res = [(nu, Am, nu / (2 * (ff[r_] - nu)))] + list(res)   # Q по правому склону
        sw[key] = (ff, H, U1s, res)
        print(f"\n{key}: свип {ff[0]/1e3:.2f}→{ff[-1]/1e3:.2f} кГц, {rate/1e3:.2f} кГц/с; резонансы:")
        for nu, Am, Q in res:
            print(f"   ν = {nu:8.0f} Гц   |U2/U1| = {Am:.2f}   Q ≈ {Q:.1f}")
    # отбор настоящих резонансов: ниже 30 кГц и выше 2.4 кГц
    nu0_fit = []
    X, Y, lab = [], [], []
    for key, q0 in (("R=0", 0.0), ("R=∞", 0.5)):
        res = [r for r in sw[key][3] if 2.4e3 < r[0] < 30e3]
        for n, (nu, Am, Q) in enumerate(res, start=1):
            q = n - q0
            x = np.sin(q * np.pi / (2 * N_CELLS))
            X.append(x); Y.append(nu); lab.append(key)
            print(f"   {key} n={n}: ν = {nu/1e3:6.2f} кГц, sin(qπ/2N) = {x:.4f}, ν/sin = {nu/x/1e3:.2f} кГц, "
                  f"теория (ν0 ном.) {NU0_NOM*x/1e3:.2f} кГц, Q ≈ {Q:.1f}")
    X, Y = np.array(X), np.array(Y)
    a4, sa4, *_ = linfit(X, Y, origin=True)
    print(f"МНК ν_n = ν0·sin(qπ/2N): ν0 = {a4/1e3:.2f} ± {sa4/1e3:.2f} кГц (номинал {NU0_NOM/1e3:.2f})")
    for Ntry in (10, 11):
        xs = []
        for key, q0 in (("R=0", 0.0), ("R=∞", 0.5)):
            res = [r for r in sw[key][3] if 2.4e3 < r[0] < 30e3]
            xs += [np.sin((n - q0) * np.pi / (2 * Ntry)) for n in range(1, len(res) + 1)]
        xs = np.array(xs)
        aa, saa, _, _, chi = linfit(xs, Y, origin=True)
        rel = np.std(Y / xs) / np.mean(Y / xs)
        print(f"   проверка N = {Ntry}: ν0 = {aa/1e3:.2f} кГц, разброс ν_n/sin = {rel*100:.1f} %")

    fig, axs = plt.subplots(2, 1, figsize=(7.0, 4.6), sharex=True)
    for ax, key, col in ((axs[0], "R=0", "C0"), (axs[1], "R=∞", "C2")):
        ff, H, U1s, res = sw[key]
        ax.plot(ff / 1e3, np.abs(H), color=col, lw=1, label=r"$|U_2/U_1|$")
        ax.plot(ff / 1e3, U1s, color="C1", lw=0.8, label=r"$U_1$ (вход), В")
        for nu, Am, Q in res:
            if 2.4e3 < nu < 30e3:
                ax.axvline(nu / 1e3, color="C3", ls=":", lw=0.8)
        ax.axvline(NU0_NOM / 1e3, color="k", ls="--", lw=0.6)
        ax.set_ylabel(key + ("  (CH2 — узел 10)" if key == "R=0" else "  (CH2 — ВЫХ)"), fontsize=8)
        ax.legend(fontsize=7, loc="upper right")
        ax.set_ylim(0, 3.2 if key == "R=0" else 6.5)
    axs[1].set_xlabel(r"$\nu$, кГц")
    axs[1].set_xlim(2.3, 40)
    fig.tight_layout()
    save(fig, "model_sweep")

    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    m0 = np.array([l == "R=0" for l in lab])
    ax.plot(X[m0], Y[m0] / 1e3, "o", color="C0", ms=4, label="$R = 0$, $q = n$")
    ax.plot(X[~m0], Y[~m0] / 1e3, "s", color="C2", ms=4, label=r"$R = \infty$, $q = n-\frac{1}{2}$")
    xx = np.linspace(0, 1, 10)
    ax.plot(xx, a4 * xx / 1e3, "k-", lw=0.8, label=fr"МНК: $\nu_0$ = {a4/1e3:.1f} кГц")
    ax.plot(xx, NU0_NOM * xx / 1e3, "k--", lw=0.6, label=r"номинал: 37.9 кГц")
    ax.set_xlabel(r"$\sin(q\pi/2N)$, $N = 11$")
    ax.set_ylabel(r"$\nu_n$, кГц")
    ax.set_xlim(0, 0.8)
    ax.set_ylim(0, 30)
    ax.legend(fontsize=6.5, loc="upper left")
    fig.tight_layout()
    save(fig, "model_resonances")

    # ---------------- п. 5
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    mm = np.linspace(0, N_CELLS, 200)
    for ax, (pre, f0, n) in zip(axs, (("52k", 5.2e3, 1), ("1057k", 10.57e3, 2), ("15k", 15.75e3, 3))):
        f, m, sgn, amp = standing(pre, f0)
        norm = np.max(np.abs(sgn))
        th = np.sin(n * np.pi * (N_CELLS - mm) / N_CELLS)
        # общий знак стоячей волны произволен — выбираем совпадающий с экспериментом
        th *= np.sign(np.sum(np.sin(n * np.pi * (N_CELLS - m) / N_CELLS) * sgn)) or 1
        ax.axhline(0, color="0.6", lw=0.5)
        ax.plot(mm, th, "--", color="k", lw=0.8, label=r"$\sin\frac{n\pi(N-m)}{N}$")
        ax.plot(m, sgn / norm, "o-", color="C3", ms=3.5, lw=0.8, label="эксперимент")
        ax.set_title(f"n = {n}, ν = {f/1e3:.2f} кГц", fontsize=8)
        ax.set_xlabel("узел $m$")
        ax.set_xticks(range(0, 12, 2))
        print(f"\nп. 5, n = {n}, ν = {f:.0f} Гц: U_m/Umax (со знаком) =", np.round(sgn / norm, 2))
    axs[0].set_ylabel(r"$U_m/U_{max}$")
    axs[0].legend(fontsize=6.5, loc="lower center")
    fig.tight_layout()
    save(fig, "model_standing")


if __name__ == "__main__":
    main()
