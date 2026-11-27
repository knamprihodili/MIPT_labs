#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Модель длинной линии (LC-цепочка из N = 10 звеньев, L = 1.5 мГн).

  1) nkhglin.bin (1…12 кГц) — два канала на двух соседних точках цепочки
     (п. 3 задания, сдвиг фаз между соседними ячейками).
  2) resonsna.bin — качание частоты генератора, поиск резонансов (п. 4).

Для идеальной цепочки в режиме бегущей волны сдвиг фаз на одно звено
    sin(Δφ/2) = ν/ν0,   ν0 = 1/(π sqrt(LC)),
а амплитуды на всех точках одинаковы. Для интерпретации записей, сделанных в
режиме стоячей волны, используется точный расчёт узловых напряжений цепочки
(common.chain_node_voltages) с генератором R_г = 50 Ом; ёмкость звена C и
сопротивление катушки r_L подбираются МНК.
Запуск: python analyze_model.py
"""
import numpy as np
try:
    from scipy.signal import hilbert
    from scipy.ndimage import uniform_filter1d
except ImportError:          # scipy не установлен — замена на numpy
    from _scipy_compat import hilbert, uniform_filter1d
try:
    from scipy.optimize import least_squares
except ImportError:
    from _scipy_compat import least_squares

from common import (load_bin, sine_fit, refine_freq, setup_mpl, save,
                    chain_node_voltages, L_CELL, N_CELLS)

C_SHEET = 470e-9   # опечатка на распечатке у установки (фото) — по ней считали ν0 и R_согл
C_PDF = 47e-9      # номинал на блоке (рис. 3 описания, подтверждено)
R_MAG = 56.7       # Ом, магазин на выходе цепочки при записях khglin


def nu0(C):
    return 1 / (np.pi * np.sqrt(L_CELL * C))


# ----------------------------------------------------------------- п. 3
def phase_data():
    rows = []
    for k in range(1, 13):
        fn = f"{k}khglin.bin" if k != 8 else "8khg.bin"
        d = load_bin(fn)
        t, y1, _ = d["CH1"]
        _, y2, _ = d["CH2"]
        f = refine_freq(t, y1, k * 1e3, rel=1e-2, n=401)
        z1, _ = sine_fit(t, y1, f)
        z2, _ = sine_fit(t, y2, f)
        H = z2 / z1
        rows.append((f, abs(z1), abs(z2), H))
    return rows


def fit_chain(fs, Hs, i, j, Rl, C0=45e-9):
    def model(p):
        C, rL = p[0] * 1e-9, p[1]
        return np.array([(lambda V: V[j] / V[i])(chain_node_voltages(f, C, Rl, rL=rL)) for f in fs])

    def res(p):
        e = (model(p) - Hs) / (np.abs(Hs) + 0.3)
        return np.r_[e.real, e.imag]
    s = least_squares(res, [C0 * 1e9, 3.0], bounds=([5, 0], [600, 300]))
    J = s.jac
    cov = np.linalg.pinv(J.T @ J) * 2 * s.cost / max(2 * len(fs) - 2, 1)
    return s.x, np.sqrt(np.diag(cov)), 2 * s.cost / (2 * len(fs)), model


def main():
    plt = setup_mpl()
    print(f"ν0 = 1/(π√(LC)): C = 470 нФ -> {nu0(C_SHEET)/1e3:.2f} кГц, R0 = √(L/C) = {np.sqrt(L_CELL/C_SHEET):.1f} Ом;"
          f"  C = 47 нФ -> {nu0(C_PDF)/1e3:.2f} кГц, R0 = {np.sqrt(L_CELL/C_PDF):.1f} Ом")

    rows = phase_data()
    fs = np.array([r[0] for r in rows])
    Hs = np.array([r[3] for r in rows])
    print("\nп. 3:  ν, кГц   U1, В   U2, В   U2/U1   Δφ = arg(U1/U2), рад  | теория бег. волны 2arcsin(ν/ν0), C=47нФ")
    for f, a, b, H in rows:
        th = 2 * np.arcsin(min(f / nu0(C_PDF), 1))
        print(f"   {f/1e3:6.2f}  {a:6.3f}  {b:6.3f}  {abs(H):6.3f}   {-np.angle(H):+7.3f}            | {th:.3f}")
    # перебор: какие соседние точки и какая нагрузка лучше описывают запись
    best = []
    for Rl in (np.inf, 0.0):
        for i in range(N_CELLS):
            for (a, b) in ((i, i + 1), (i + 1, i)):
                p, sp, c, model = fit_chain(fs, Hs, a, b, Rl)
                best.append((c, Rl, a, b, p, sp, model))
    best.sort(key=lambda x: x[0])
    # какая нагрузка совместима с данными (пара 4-5 и 3-4, C и r_L подбираются)
    print("  скан нагрузки:")
    for (a_, b_) in ((3, 4), (4, 5)):
        for Rl_ in (R_MAG, np.sqrt(L_CELL / C_PDF), 567.0, 1e3, 2e3, 5.67e3, np.inf):
            p_, sp_, c_, _ = fit_chain(fs, Hs, a_, b_, Rl_)
            print(f"    точки {a_}-{b_}, R = {Rl_:8.1f} Ом: C = {p_[0]:6.1f} нФ, r_L = {p_[1]:5.1f} Ом, χ²/точку = {c_:.4f}")
    for c, Rl, a, b, p, sp, _ in best[:4]:
        print(f"  вариант: нагрузка {'∞' if np.isinf(Rl) else '0'}, CH1 — точка {a}, CH2 — точка {b}: "
              f"C = {p[0]:.1f} ± {sp[0]:.1f} нФ, r_L = {p[1]:.1f} Ом, χ² на точку = {c:.3f}")
    c, Rl, a, b, p, sp, model = best[0]
    Cfit = p[0] * 1e-9
    print(f"  -> ν0 = {nu0(Cfit)/1e3:.1f} кГц, R0 = {np.sqrt(L_CELL/Cfit):.0f} Ом")

    # рисунок: только эксперимент и бегущая волна по номиналам (C = 47 нФ)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ff = np.linspace(0.5e3, 12.5e3, 400)
    ax = axs[0]
    ax.plot(fs / 1e3, -np.angle(Hs), "o", color="C3", ms=4, label="эксперимент")
    x = np.clip(ff / nu0(C_PDF), 0, 1)
    ax.plot(ff / 1e3, 2 * np.arcsin(x), "--", color="k", lw=0.8, label="бегущая волна, $C$ = 47 нФ")
    ax.set_xlabel(r"$\nu$, кГц")
    ax.set_ylabel(r"$\Delta\varphi$, рад")
    ax.set_ylim(-0.5, 3.4)
    ax.legend(fontsize=6.5, loc="upper left")
    ax = axs[1]
    ax.plot(fs / 1e3, np.abs(Hs), "o", color="C3", ms=4)
    ax.axhline(1, ls="--", color="k", lw=0.8)
    ax.set_xlabel(r"$\nu$, кГц")
    ax.set_ylabel(r"$U_2/U_1$")
    ax.set_ylim(0, 3.5)
    fig.tight_layout()
    save(fig, "model_phase")

    # ----------------------------------------------------------- п. 4: sweep
    d = load_bin("resonsna.bin")
    t, y1, _ = d["CH1"]
    _, y2, _ = d["CH2"]
    dt = t[1] - t[0]
    y1 = y1 - np.median(y1)
    y2 = y2 - np.median(y2)
    a1, a2 = hilbert(y1), hilbert(y2)
    W = 4001
    ph = np.unwrap(np.angle(a1))
    finst = np.gradient(uniform_filter1d(ph, W), dt) / (2 * np.pi)
    z = a2 * np.conj(a1)
    zr = uniform_filter1d(z.real, W) + 1j * uniform_filter1d(z.imag, W)
    P1 = uniform_filter1d(np.abs(a1) ** 2, W)
    H = zr / P1
    E1 = np.sqrt(P1)
    S = 500
    finst, H, E1, tt = finst[::S], H[::S], E1[::S], t[::S]
    dec = np.where(np.diff(finst) < -100)[0]           # участки сброса развёртки
    groups = np.split(dec, np.where(np.diff(dec) > 1)[0] + 1)
    # полный проход между двумя сбросами
    i0, i1 = groups[0][-1] + 40, groups[1][0] - 40
    pf = np.polyfit(tt[i0:i1], finst[i0:i1], 1)
    print(f"\nsweep модели: скорость {pf[0]:.1f} Гц/с, частота от {finst[i0:i1].min():.0f} до {finst[i0:i1].max():.0f} Гц"
          f" (полный проход {(finst[i0:i1].max()-finst[i0:i1].min())/pf[0]:.2f} с)")
    f = np.polyval(pf, tt[i0:i1])
    Hp, E1p = H[i0:i1], E1[i0:i1]
    # резонансы — максимумы |U2/U1|
    try:
        from scipy.signal import find_peaks
    except ImportError:
        from _scipy_compat import find_peaks
    pk, _ = find_peaks(np.abs(Hp), prominence=0.5)
    nu_res = f[pk]
    # уточнение параболой
    nr = []
    for k in pk:
        yy = np.abs(Hp[k - 30:k + 31])
        xx = f[k - 30:k + 31]
        c2 = np.polyfit(xx, yy, 2)
        nr.append(-c2[1] / (2 * c2[0]))
    nu_res = np.array(nr)
    # ширина резонанса по уровню 1/√2
    Q = []
    for k, nuR in zip(pk, nu_res):
        A = np.abs(Hp)
        lev = A[k] / np.sqrt(2)
        l = k
        while l > 0 and A[l] > lev:
            l -= 1
        r = k
        while r < len(A) - 1 and A[r] > lev:
            r += 1
        Q.append(nuR / (f[r] - f[l]))
    print("резонансы (максимумы U2/U1):", np.round(nu_res, 0), "Гц;  добротность ≈", np.round(Q, 1))
    # фазы в резонансах
    for nuR in nu_res:
        k = np.argmin(abs(f - nuR))
        print(f"   ν = {nuR:.0f} Гц: arg(U2/U1) = {np.angle(Hp[k]):+.2f} рад, U1 = {E1p[k]:.2f} В (провал на входе)")
    print("ν2/ν1 =", round(nu_res[1] / nu_res[0], 3))
    for n, nuR in enumerate(nu_res, 1):
        print(f"   R = 0 (Nθ = nπ):      ν0 = ν_n / sin(nπ/2N) = {nuR/np.sin(n*np.pi/(2*N_CELLS))/1e3:.1f} кГц")
    print("теория C = 47 нФ: R = 0 -> ", [round(nu0(C_PDF) * np.sin(n * np.pi / (2 * N_CELLS)) / 1e3, 2) for n in range(1, 4)],
          " R = ∞ (Nθ=(n-½)π, провал на входе) -> ",
          [round(nu0(C_PDF) * np.sin((n - 0.5) * np.pi / (2 * N_CELLS)) / 1e3, 2) for n in range(1, 4)])
    print("теория C = 470 нФ: R = 0 -> ", [round(nu0(C_SHEET) * np.sin(n * np.pi / (2 * N_CELLS)) / 1e3, 2) for n in range(1, 6)],
          " R = ∞ -> ", [round(nu0(C_SHEET) * np.sin((n - 0.5) * np.pi / (2 * N_CELLS)) / 1e3, 2) for n in range(1, 6)])
    # подгонка: R = 0, CH1 — вход (точка 0), CH2 — точка j
    sel = np.linspace(0, len(f) - 1, 60).astype(int)
    bestS = []
    for Rl in (0.0,):            # выход закорочен (подтверждено)
        for j in range(1, N_CELLS + 1):
            if Rl == 0.0 and j == N_CELLS:
                continue
            pS, spS, cS, _ = fit_chain(f[sel], Hp[sel], 0, j, Rl, C0=60e-9)
            bestS.append((cS, Rl, j, pS, spS))
    bestS.sort(key=lambda x: x[0])
    for cS, Rl, j, pS, spS in bestS[:3]:
        print(f"  sweep-вариант: нагрузка {'∞' if np.isinf(Rl) else '0'}, CH2 — точка {j}: C = {pS[0]:.1f} ± {spS[0]:.1f} нФ, "
              f"r_L = {pS[1]:.1f} Ом, χ²/точку = {cS:.3f}, ν0 = {nu0(pS[0]*1e-9)/1e3:.1f} кГц")
    cS, RlS, jS, pS, spS = bestS[0]
    Hfit = np.array([(lambda V: V[jS] / V[0])(chain_node_voltages(x, pS[0] * 1e-9, RlS, rL=pS[1])) for x in f[::5]])

    fig, axs = plt.subplots(2, 1, figsize=(7.0, 4.4), sharex=True)
    ax = axs[0]
    ax.plot(f / 1e3, np.abs(Hp), color="C0", lw=1.2, label="$U_2/U_1$ (эксперимент)")
    ax.plot(f[::5] / 1e3, np.abs(Hfit), "--", color="k", lw=0.8,
            label=f"цепочка: выход закорочен, CH2 — точка {jS}, $C$ = {pS[0]:.0f} нФ")
    ax.plot(f / 1e3, E1p, color="C1", lw=1, label="$U_1$ — вход цепочки, В")
    for x in nu_res:
        ax.axvline(x / 1e3, color="C3", ls=":", lw=0.8)
    ax.set_ylabel("отношение / В")
    ax.legend(fontsize=7, loc="upper right")
    ax = axs[1]
    ax.plot(f / 1e3, np.unwrap(np.angle(Hp)), color="C0", lw=1.2)
    ax.plot(f[::5] / 1e3, np.unwrap(np.angle(Hfit)), "--", color="k", lw=0.8)
    for x in nu_res:
        ax.axvline(x / 1e3, color="C3", ls=":", lw=0.8)
    ax.set_yticks(-np.pi * np.arange(0, 2.6, 0.5))
    ax.set_yticklabels(["0", r"$-\pi/2$", r"$-\pi$", r"$-3\pi/2$", r"$-2\pi$", r"$-5\pi/2$"])
    ax.set_ylabel(r"$\arg(U_2/U_1)$")
    ax.set_xlabel(r"$\nu$, кГц")
    fig.tight_layout()
    save(fig, "model_sweep")
    return nu_res


if __name__ == "__main__":
    main()
