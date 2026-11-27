#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Часть I (эксперимент): фазовая и групповая скорость по резонансным частотам.

Синусоида: резонанс фиксировался, когда совпадали нули сигналов в начале и в
конце линии, т.е. при сдвиге фаз, кратном pi:  2*pi*nu_n*l/V_ф = n*pi
  =>  nu_n = n * V_ф / (2 l).
Импульсы: фиксировались только совпадения экстремумов, т.е. задержка l/V_гр
кратна периоду повторения:  nu_n = n * V_гр / l.

По наклону a прямой nu_n(n) (взвешенный МНК со свободным членом):
  V_ф = 2 l a,   V_гр = l a.
Запуск: python analyze_velocity.py
"""
import os
import numpy as np
from common import DATA, L_CABLE, SIGMA_L, C_LIGHT, linfit, setup_mpl, save

SIGMA_NU = 0.02  # МГц: точность определения резонанса на глаз (по разбросу шагов Δν)

SERIES = {
    "sine_50":  ("синус, нагрузка 50 Ом",  2, "V_ф"),
    "sine_1M":  ("синус, нагрузка 1 МОм",  2, "V_ф"),
    "pulse_50": ("импульсы, 50 Ом",        1, "V_гр"),
    "pulse_1M": ("импульсы, 1 МОм",        1, "V_гр"),
}


def load():
    rows = [l.strip().split(",") for l in open(os.path.join(DATA, "resonances.csv"), encoding="utf-8")
            if l.strip() and not l.startswith("#") and not l.startswith("series")]
    d = {}
    for s, n, v in rows:
        d.setdefault(s, []).append((int(n), float(v)))
    return {k: np.array(sorted(v)) for k, v in d.items()}


def main():
    plt = setup_mpl()
    data = load()
    res = {}
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    colors = {"sine_50": "C0", "sine_1M": "C1", "pulse_50": "C2", "pulse_1M": "C3"}
    markers = {"sine_50": "o", "sine_1M": "s", "pulse_50": "^", "pulse_1M": "v"}
    for key, (label, k, vname) in SERIES.items():
        n, nu = data[key][:, 0], data[key][:, 1]
        a, sa, b, sb, chi2 = linfit(n, nu, np.full_like(nu, SIGMA_NU))
        V = k * L_CABLE * a * 1e6
        sV = V * np.hypot(sa / a, SIGMA_L / L_CABLE)
        res[key] = dict(a=a, sa=sa, b=b, sb=sb, chi2=chi2, V=V, sV=sV, N=len(n))
        ax = axs[0] if key.startswith("sine") else axs[1]
        ax.errorbar(n, nu, yerr=SIGMA_NU, fmt=markers[key], ms=3.5, color=colors[key],
                    label=f"{label}: ${vname.replace('V_', 'V_{')+'}'}$ = {V/1e8:.4f}·10$^8$ м/с")
        xx = np.linspace(0, n.max() + 0.5, 10)
        ax.plot(xx, a * xx + b, "-", lw=0.8, color=colors[key])
        print(f"{key:9s} N={len(n):2d} a = {a:.4f} ± {sa:.4f} МГц, b = {b:+.3f} ± {sb:.3f} МГц, "
              f"chi2_red = {chi2:.2f}  ->  {vname} = ({V/1e8:.4f} ± {sV/1e8:.4f})·10^8 м/с, "
              f"n_eff = c/V = {C_LIGHT/V:.4f}")
    axs[0].set_xlabel("номер резонанса $n$")
    axs[0].set_ylabel(r"$\nu_n$, МГц")
    axs[0].set_title("синусоидальный сигнал", fontsize=9)
    axs[1].set_xlabel("номер резонанса $n$")
    axs[1].set_ylabel(r"$\nu_n$, МГц")
    axs[1].set_title("прямоугольные импульсы", fontsize=9)
    for ax in axs:
        ax.legend(fontsize=6.5, loc="upper left")
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
    fig.tight_layout()
    save(fig, "resonances")

    # средневзвешенные
    for grp, keys in (("V_ф", ["sine_50", "sine_1M"]), ("V_гр", ["pulse_50", "pulse_1M"])):
        v = np.array([res[k]["V"] for k in keys])
        s = np.array([res[k]["sV"] for k in keys])
        w = 1 / s ** 2
        print(f"<{grp}> = ({np.sum(w*v)/np.sum(w)/1e8:.4f} ± {1/np.sqrt(np.sum(w))/1e8:.4f})·10^8 м/с")
    # задержка
    for k in res:
        tau = L_CABLE / res[k]["V"]
        print(f"{k}: tau = l/V = {tau*1e9:.1f} ns")
    return res


if __name__ == "__main__":
    main()
