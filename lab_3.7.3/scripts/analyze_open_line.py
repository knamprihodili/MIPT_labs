#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Качественные наблюдения (часть I эксперимента):
  1) nMHZ1MOM.bin — синусоида, конец линии нагружен на 1 МОм (холостой ход),
     записан сигнал в НАЧАЛЕ линии (CH1). Из-за отражённой волны амплитуда
     на входе зависит от частоты: генератор с внутренним сопротивлением
     R_г = 50 Ом нагружен на входное сопротивление разомкнутой линии
          Z_вх = Z0 * cth(γ l),   γ = α + i k,
     так что U_вх = E |Z_вх / (Z_вх + R_г)|. Подгоняется одна амплитуда E,
     а α(ν) и V_ф берутся из обработки согласованной линии.
  2) Осциллограммы прямоугольных импульсов (рисунок).
Запуск: python analyze_open_line.py
"""
import numpy as np
from common import load_bin, sine_fit, refine_freq, setup_mpl, save, L_CABLE, Z0

FILES = ["1MHZ1MOM.bin", "2MHZ1MOM.bin", "3MHZ1MOM.bin", "4MHZ1MOM.bin", "5MHZ1MOM.bin",
         "6MHZ1MOM.bin", "8MHZ1MOM.bin", "10MHZ1MOM.bin"]
V_PH = 1.969e8             # м/с — по резонансам (analyze_velocity.py)
A2, B2 = 1.40e-6, 0.0      # α = A2 sqrt(ν) — по АЧХ (analyze_cable_afc.py, прямая через 0)
R_GEN = 50.0


def u_in(nu, E, V=V_PH):
    gamma = A2 * np.sqrt(nu) + 1j * 2 * np.pi * nu / V
    zin = Z0 / np.tanh(gamma * L_CABLE)
    return E * np.abs(zin / (zin + R_GEN))


def main():
    plt = setup_mpl()
    nu, U = [], []
    for fn in FILES:
        d = load_bin(fn)
        t, y, h = d["CH1"]
        f0 = float(fn.split("MHZ")[0]) * 1e6
        f = refine_freq(t, y, f0, rel=2e-2, n=401)
        z, s = sine_fit(t, y, f)
        nu.append(f)
        U.append(abs(z))
        print(f"{fn:14s} ν = {f/1e6:7.4f} МГц  U_вх = {abs(z):.3f} В  (развёртка {h['Vscale']}/дел)")
    nu, U = np.array(nu), np.array(U)
    g = u_in(nu, 1.0)
    E = np.sum(U * g) / np.sum(g * g)
    print(f"E = {E:.2f} В")
    for n in range(1, 6):
        print(f"  минимум U_вх (|Z_вх|→0, kl=(n-1/2)π): ν = {(n-0.5)*V_PH/(2*L_CABLE)/1e6:.2f} МГц; "
              f"максимум (kl = nπ): {n*V_PH/(2*L_CABLE)/1e6:.2f} МГц")

    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.25, 1, 1])
    ax = fig.add_subplot(gs[0, :])
    nn = np.linspace(0.5e6, 10.5e6, 2000)
    ax.plot(nn / 1e6, u_in(nn, E), "-", color="C0", lw=1, label=r"$E\,|Z_{вх}/(Z_{вх}+R_г)|$, $Z_{вх}=Z_0\,\mathrm{cth}\,\gamma l$")
    ax.plot(nu / 1e6, U, "o", color="C3", ms=5, label="эксперимент (начало линии, конец на 1 МОм)")
    ax.set_xlabel(r"$\nu$, МГц")
    ax.set_ylabel(r"$U_{вх}$, В")
    ax.set_ylim(0, None)
    ax.set_ylim(0, 5.6)
    ax.legend(fontsize=7, loc="upper center", ncol=2)

    panels = [("2MHZ10NS.bin", "2 МГц, 10 нс"), ("8MHZ40NS.bin", "8 МГц, 40 нс"),
              ("4MHZ160NS.bin", "4 МГц, 160 нс"), ("2MHZ160MOM.bin", "2 МГц, 160 нс"),
              ]
    for i, (fn, title) in enumerate(panels):
        ax = fig.add_subplot(gs[1 + i // 2, i % 2])
        d = load_bin(fn)
        t, y, h = d["CH1"]
        base = np.median(y[y < np.percentile(y, 30)])
        m = t < 1.6e-6
        ax.plot(t[m] * 1e9, y[m] - base, lw=0.7, color="C0")
        ax.set_title(title, fontsize=8)
        ax.set_ylim(-0.4, 3.4)
        if i // 2 == 1:
            ax.set_xlabel("$t$, нс")
        if i % 2 == 0:
            ax.set_ylabel("$U$, В")
    fig.tight_layout()
    save(fig, "open_line_pulses")

    # импульсы 19.63 МГц — 5-й резонанс
    d = load_bin("19630MHZPUNKT2.bin")
    t, y, h = d["CH1"]
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    m = t < 0.6e-6
    ax.plot(t[m] * 1e9, y[m], lw=0.7)
    T = 1 / 19.63e6
    ax.set_xlabel("$t$, нс")
    ax.set_ylabel("$U$, В")
    ax.set_title(f"импульсы 19.63 МГц: $T$ = {T*1e9:.1f} нс, $5T$ = {5*T*1e9:.0f} нс", fontsize=8)
    fig.tight_layout()
    save(fig, "pulses_19MHz")
    return E


if __name__ == "__main__":
    main()
