#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Часть II (эксперимент) и обработка частей I, II: АЧХ и ФЧХ согласованного кабеля.

Источники данных
  FA.bin     — качание частоты генератора (sweep) ~1 -> 40 МГц, период 5 мс;
               CH1 — начало линии, CH2 — конец линии на 50 Ом. Записано 10 мс
               при 1 Гвыб/с (2 полных прохода).
  nMHZT.bin  — отдельные частоты 1, 2, 3, 4, 6, 8, 10 МГц (контроль),
               CH1 — начало, CH2 — конец линии (50 Ом).

Частота по записи sweep восстанавливается по мгновенной фазе CH1 (Гильберт).
Разность фаз CH1 - CH2 тоже находится через аналитический сигнал и
непрерывно разворачивается вдоль прохода от 1 МГц, где она ещё меньше 2pi —
поэтому число целых периодов m определяется автоматически (не нужно, как при
ручном измерении, добавлять 2pi*m «на глаз»).

  alpha = ln(U0/Uн)/l,   k = Δφ/l
  Ч. I:   k^2 - alpha^2 = (L_x C_x) ω^2           (СИ; в СГС — L_x C_x / c^2)
  Ч. II A: alpha = a2 sqrt(ν),   a2 = sqrt(mu0/(pi sigma)) / (Z0 d)
  Ч. II Б: alpha*k = a3 ν^{3/2}, a3 = (2 pi C_x / d) sqrt(mu0/(pi sigma))
(формулы (38)-(48) описания, переписанные в СИ; R_x = 2/(sigma pi d delta),
 delta = 1/sqrt(pi nu mu0 sigma) — как в описании, учитывается только
 центральная жила).
Запуск: python analyze_cable_afc.py
"""
import numpy as np
try:
    from scipy.signal import hilbert
    from scipy.ndimage import uniform_filter1d
except ImportError:          # scipy не установлен — замена на numpy
    from _scipy_compat import hilbert, uniform_filter1d

from common import (load_bin, sine_fit, refine_freq, linfit, setup_mpl, save,
                    L_CABLE, SIGMA_L, Z0, SIGMA_Z0, D_INNER, D_INSUL, SIGMA_D_INSUL,
                    EPS0, MU0, C_LIGHT)

FIXED = ["1MHZT.bin", "2MHZT.bin", "3MHZT.bin", "4MHZT.bin", "6MHZT.bin", "8MHZT.bin", "10MHZT.bin"]
BIN_MHZ = 0.5          # ширина частотного интервала при усреднении sweep
F_LO, F_HI = 1.1e6, 39.8e6
SIGMA_COPPER = 5.96e7  # См/м, справочное значение для меди при 20 °C


# ------------------------------------------------------------------ sweep
def analyze_sweep():
    d = load_bin("FA.bin")
    t, u1, _ = d["CH1"]
    _, u2, _ = d["CH2"]
    dt = t[1] - t[0]
    u1 = u1 - np.median(u1)
    u2 = u2 - np.median(u2)
    a1 = hilbert(u1)
    a2 = hilbert(u2)
    del u1, u2
    # мгновенная частота CH1
    W = 2001
    ph1 = np.unwrap(np.angle(a1))
    f = np.gradient(uniform_filter1d(ph1, W), dt) / (2 * np.pi)
    del ph1
    # разность фаз (CH1 - CH2) и амплитуды, сглаженные окном W
    z = a1 * np.conj(a2)
    zr = uniform_filter1d(z.real, W) + 1j * uniform_filter1d(z.imag, W)
    A1 = np.sqrt(uniform_filter1d(np.abs(a1) ** 2, W))
    A2 = np.sqrt(uniform_filter1d(np.abs(a2) ** 2, W))
    del z, a1, a2
    # прореживание
    S = 200
    f, zr, A1, A2, tt = f[::S], zr[::S], A1[::S], A2[::S], t[::S]
    # проходы: участки монотонного роста частоты
    df = np.diff(f)
    resets = np.where(df < -1e6)[0]
    bounds = [0] + list(resets + 1) + [len(f)]
    passes = []
    for i0, i1 in zip(bounds[:-1], bounds[1:]):
        sl = slice(i0 + 60, i1 - 60)        # отступ ~12 мкс от сброса развёртки
        fp = f[sl]
        if fp.size < 100:
            continue
        ok = (fp > F_LO) & (fp < F_HI)
        if not ok.any():
            continue
        dphi = np.unwrap(np.angle(zr[sl]))
        # привязка ветви: в начале прохода (если он начинается с ~1 МГц) Δφ < 2π;
        # для проходов, обрезанных записью, ветвь берём по полному проходу (ниже)
        passes.append(dict(f=fp, dphi=dphi, A1=A1[sl], A2=A2[sl], t=tt[sl],
                           full=fp.min() < 1.2e6))
    full = [p for p in passes if p["full"]]
    ref = full[0]
    # для неполных проходов — сдвиг ветви на 2pi*m по совпадению с полным проходом
    for p in passes:
        if p is ref:
            continue
        fr = np.interp(p["f"], ref["f"], ref["dphi"])
        m = np.round(np.median(fr - p["dphi"]) / (2 * np.pi))
        p["dphi"] = p["dphi"] + 2 * np.pi * m
    # сдвиг ветви полного прохода: в начале Δφ должен быть в (0, 2π)
    m0 = np.floor(np.median(ref["dphi"][(ref["f"] > 1.1e6) & (ref["f"] < 1.3e6)]) / (2 * np.pi))
    for p in passes:
        p["dphi"] -= 2 * np.pi * m0
    # усреднение по частотным интервалам
    edges = np.arange(F_LO / 1e6, F_HI / 1e6 + 1e-9, BIN_MHZ) * 1e6
    F = np.concatenate([p["f"] for p in passes])
    P = np.concatenate([p["dphi"] for p in passes])
    R = np.concatenate([p["A2"] / p["A1"] for p in passes])
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (F >= lo) & (F < hi)
        if m.sum() < 5:
            continue
        rows.append((F[m].mean(), R[m].mean(), R[m].std(ddof=1) / np.sqrt(m.sum()), R[m].std(ddof=1),
                     P[m].mean(), P[m].std(ddof=1), m.sum()))
    rows = np.array(rows)
    # скорость развёртки
    rate = np.polyfit(ref["t"], ref["f"], 1)[0]
    print(f"sweep: {len(passes)} проходов, f = {ref['f'].min()/1e6:.2f} … {ref['f'].max()/1e6:.2f} МГц, "
          f"скорость {rate/1e9:.3f} ГГц/с (≈ {39e6/rate*1e3:.2f} мс на 1→40 МГц)")
    return rows, passes


# ------------------------------------------------------------------ фикс. частоты
def analyze_fixed():
    out = []
    for fn in FIXED:
        d = load_bin(fn)
        t, y1, h1 = d["CH1"]
        _, y2, h2 = d["CH2"]
        # одиночные выбросы (сбой АЦП в 1-м отсчёте) отбрасываем
        lim = 1.5 * np.percentile(np.abs(y1), 99)
        good = (np.abs(y1) < lim) & (np.abs(y2) < lim)
        t, y1, y2 = t[good], y1[good], y2[good]
        f0 = float(fn.split("MHZ")[0]) * 1e6
        f = refine_freq(t, y1, f0)
        z1, s1 = sine_fit(t, y1, f)
        z2, s2 = sine_fit(t, y2, f)
        lag = np.angle(z1 / z2) % (2 * np.pi)         # отставание CH2 от CH1 в (0, 2π)
        dx = lag / (2 * np.pi * f)                     # «Δx» — то, что видно на экране
        out.append(dict(file=fn, f=f, U0=abs(z1), Un=abs(z2), dx=dx, lag=lag,
                        sU=max(s1, s2) / np.sqrt(len(t) / 2)))
    return out


def main():
    plt = setup_mpl()
    rows, passes = analyze_sweep()
    fx = analyze_fixed()
    f_s, r_s, sr_s, sdr_s, P_s, sP_s, n_s = rows.T

    # ---- целое число периодов для фиксированных частот: по ФЧХ sweep
    tau_sweep = np.polyfit(2 * np.pi * f_s, P_s, 1)[0]
    for p in fx:
        full = 2 * np.pi * p["f"] * tau_sweep
        m = int(np.round((full - p["lag"]) / (2 * np.pi)))
        p["m"] = m
        p["dphi"] = p["lag"] + 2 * np.pi * m
        p["dt"] = p["dphi"] / (2 * np.pi * p["f"])
        p["alpha"] = np.log(p["U0"] / p["Un"]) / L_CABLE
        p["k"] = p["dphi"] / L_CABLE
    print("\nФиксированные частоты (CH1 — начало, CH2 — конец, 50 Ом):")
    print(" ν, МГц   U0, В   Uн, В   Uн/U0   Δx, нс  m   Δt, нс   Δφ, рад   α, 1e-3 1/м   k, 1/м   Vф, 1e8 м/с")
    for p in fx:
        print(f"{p['f']/1e6:6.3f} {p['U0']:7.3f} {p['Un']:7.3f} {p['Un']/p['U0']:7.4f} {p['dx']*1e9:7.1f} "
              f"{p['m']:2d} {p['dt']*1e9:7.1f} {p['dphi']:8.3f} {p['alpha']*1e3:9.3f} {p['k']:9.4f} "
              f"{2*np.pi*p['f']/p['k']/1e8:8.4f}")

    # ---- величины по sweep
    alpha_s = -np.log(r_s) / L_CABLE
    salpha_s = sr_s / r_s / L_CABLE
    k_s = P_s / L_CABLE
    sk_s = np.hypot(sP_s / np.sqrt(n_s) / L_CABLE, k_s * SIGMA_L / L_CABLE)
    w_s = 2 * np.pi * f_s

    # ===== Часть I: k^2 - alpha^2 от ω^2
    x1 = w_s ** 2
    y1 = k_s ** 2 - alpha_s ** 2
    sy1 = 2 * k_s * sk_s
    # точки sweep сильно коррелированы, поэтому погрешности наклонов берём по
    # разбросу точек относительно прямой (невзвешенный МНК)
    a1, sa1, b1, sb1, chi1 = linfit(x1, y1, origin=True)
    # погрешность наклона: статистика + длина кабеля (k ∝ 1/l => y ∝ 1/l^2)
    sa1_tot = a1 * np.hypot(sa1 / a1, 2 * SIGMA_L / L_CABLE)
    LC = a1
    V = 1 / np.sqrt(LC)
    sV = V * 0.5 * sa1_tot / a1
    Cx = 1 / (Z0 * V)
    Lx = Z0 / V
    sCx = Cx * np.hypot(SIGMA_Z0 / Z0, sV / V)
    sLx = Lx * np.hypot(SIGMA_Z0 / Z0, sV / V)
    lnr = np.log(D_INSUL / D_INNER)
    slnr = SIGMA_D_INSUL / D_INSUL
    eps = Cx * lnr / (2 * np.pi * EPS0)
    seps = eps * np.hypot(sCx / Cx, slnr / lnr)
    mu = Lx * 2 * np.pi / (MU0 * lnr)
    smu = mu * np.hypot(sLx / Lx, slnr / lnr)
    eps_v = (C_LIGHT / V) ** 2
    seps_v = eps_v * 2 * sV / V
    # то же по 7 фиксированным частотам
    wf = np.array([2 * np.pi * p["f"] for p in fx])
    kf = np.array([p["k"] for p in fx])
    af = np.array([p["alpha"] for p in fx])
    a1f, sa1f, *_ = linfit(wf ** 2, kf ** 2 - af ** 2, origin=True)
    Vf = 1 / np.sqrt(a1f)
    Cx_nom = 2 * np.pi * EPS0 * 2.25 / lnr
    Lx_nom = MU0 / (2 * np.pi) * lnr
    print("\n=== Часть I ===")
    print(f"наклон (sweep, {len(x1)} точек): L_x C_x = ({LC:.4e} ± {sa1_tot:.1e}) с²/м², chi2_red = {chi1:.2f}")
    print(f"  в СГС: L_x C_x / c² = {LC:.4e} с²/м² ·(1 м/100 см)² -> L_x C_x(СГС, безразм.) = {LC*C_LIGHT**2:.4f}")
    print(f"V_ф = 1/sqrt(LC) = ({V/1e8:.4f} ± {sV/1e8:.4f})·10^8 м/с;   по 7 фикс. частотам: {Vf/1e8:.4f}·10^8 м/с")
    print(f"C_x = 1/(Z0 V) = ({Cx*1e12:.1f} ± {sCx*1e12:.1f}) пФ/м  (ном. для ПЭ ε=2.25: {Cx_nom*1e12:.1f} пФ/м)")
    print(f"L_x = Z0/V = ({Lx*1e6:.4f} ± {sLx*1e6:.4f}) мкГн/м (ном.: {Lx_nom*1e6:.4f} мкГн/м)")
    print(f"ε (по C_x и геометрии) = {eps:.3f} ± {seps:.3f};  μ (по L_x и геометрии) = {mu:.3f} ± {smu:.3f}")
    print(f"ε по скорости при μ=1: (c/V)^2 = {eps_v:.3f} ± {seps_v:.3f}")

    # ===== Часть II, метод А: alpha от sqrt(ν)
    x2 = np.sqrt(f_s)
    sa_sys = 0.0
    a2, sa2, b2, sb2, chi2 = linfit(x2, alpha_s)
    a2o, sa2o, *_ , chi2o = linfit(x2, alpha_s, origin=True)
    # двухчленная модель: потери в проводниках (∝ √ν) + в диэлектрике (∝ ν)
    M = np.c_[np.sqrt(f_s), f_s]
    (a2m, bm), res_, *_ = np.linalg.lstsq(M, alpha_s, rcond=None)
    cov = np.linalg.inv(M.T @ M) * np.sum((alpha_s - M @ [a2m, bm]) ** 2) / (len(f_s) - 2)
    sa2m, sbm = np.sqrt(np.diag(cov))
    def sigma_A(a):
        return MU0 / (np.pi * (Z0 * D_INNER * a) ** 2)
    sigA = sigma_A(a2)
    ssigA = sigA * np.hypot(2 * sa2 / a2, 2 * SIGMA_Z0 / Z0)
    sigAo = sigma_A(a2o)
    # ===== метод Б: alpha*k от ν^{3/2}
    x3 = f_s ** 1.5
    y3 = alpha_s * k_s
    sy3 = y3 * np.hypot(salpha_s / alpha_s, sk_s / k_s)
    a3, sa3, b3, sb3, chi3 = linfit(x3, y3)
    def sigma_B(a):
        return MU0 / np.pi * (2 * np.pi * Cx / (D_INNER * a)) ** 2
    sigB = sigma_B(a3)
    ssigB = sigB * np.hypot(2 * sa3 / a3, 2 * sCx / Cx)
    print("\n=== Часть II ===")
    print(f"А: α = a2 √ν + b:  a2 = ({a2:.4e} ± {sa2:.1e}) м⁻¹Гц^-½, b = ({b2*1e3:.3f} ± {sb2*1e3:.3f})·1e-3 м⁻¹, chi2={chi2:.2f}")
    print(f"   σ = μ0/(π (Z0 d a2)^2) = ({sigA:.3e} ± {ssigA:.1e}) См/м  [{sigA/SIGMA_COPPER:.2f} σ_Cu]")
    print(f"   (через ноль: a2 = {a2o:.4e} ± {sa2o:.1e}, σ = {sigAo:.3e} ± {sigAo*2*sa2o/a2o:.1e} См/м)")
    sigM = sigma_A(a2m)
    print(f"   α = a√ν + bν: a = ({a2m:.4e} ± {sa2m:.1e}), b = ({bm:.3e} ± {sbm:.1e}) м⁻¹/Гц -> σ = ({sigM:.3e} ± {sigM*2*sa2m/a2m:.1e}) См/м;"
          f"  tgδ = b·V/π = {bm*V/np.pi:.2e}")
    # стандартная формула с учётом обеих обкладок: R = sqrt(pi nu mu0/sigma)/pi * (1/d + 1/D)
    kfac = ((1 + D_INNER / D_INSUL) / 2) ** 2
    print(f"Б: αk = a3 ν^1.5 + b: a3 = ({a3:.4e} ± {sa3:.1e}), b = {b3:.3e} ± {sb3:.1e}, chi2={chi3:.2f}")
    print(f"   σ = (μ0/π)(2π C_x/(d a3))^2 = ({sigB:.3e} ± {ssigB:.1e}) См/м  [{sigB/SIGMA_COPPER:.2f} σ_Cu]")
    # в СГС
    print(f"   пересчёт с учётом оплётки: А {sigA*kfac:.3e}, А0 {sigAo*kfac:.3e}, А2 {sigM*kfac:.3e}, Б {sigB*kfac:.3e} См/м")
    print(f"   σ в СГС: А {sigA*8.988e9:.3e} с⁻¹, Б {sigB*8.988e9:.3e} с⁻¹ (медь {SIGMA_COPPER*8.988e9:.2e} с⁻¹)")

    # ---------------- рисунок АЧХ/ФЧХ
    fig, axs = plt.subplots(2, 1, figsize=(7.0, 5.2), sharex=True)
    ax = axs[0]
    for p in passes:
        ax.plot(p["f"] / 1e6, p["A2"] / p["A1"], lw=0.4, color="0.75")
    ax.plot(f_s / 1e6, r_s, "-", color="C0", lw=1.2, label=r"sweep, среднее в интервалах 0.5 МГц")
    ax.errorbar([p["f"] / 1e6 for p in fx], [p["Un"] / p["U0"] for p in fx], yerr=0.02, fmt="o",
                color="C3", ms=4, label="отдельные частоты (синусоида)")
    nu = np.linspace(1, 40, 300) * 1e6
    ax.plot(nu / 1e6, np.exp(-L_CABLE * (a2 * np.sqrt(nu) + b2)), "--", color="k", lw=0.8,
            label=r"$e^{-\alpha l}$, $\alpha = a_2\sqrt{\nu}+b$")
    ax.set_ylabel(r"$U_н/U_0$")
    ax.legend(fontsize=7)
    ax.set_title("АЧХ согласованной линии", fontsize=9)
    ax = axs[1]
    for p in passes:
        ax.plot(p["f"] / 1e6, p["dphi"] / (2 * np.pi), lw=0.4, color="0.75")
    ax.plot(f_s / 1e6, P_s / (2 * np.pi), "-", color="C0", lw=1.2, label="sweep")
    ax.plot([p["f"] / 1e6 for p in fx], [p["dphi"] / (2 * np.pi) for p in fx], "o", color="C3", ms=4,
            label=r"отдельные частоты: $\Delta x$ + $m$ периодов")
    ax.plot(nu / 1e6, nu * L_CABLE / V, "--", color="k", lw=0.8, label=r"$\nu l/V_ф$")
    ax.set_ylabel(r"$\Delta\varphi/2\pi$")
    ax.set_xlabel(r"$\nu$, МГц")
    ax.legend(fontsize=7)
    ax.set_title("ФЧХ (набег фазы в периодах)", fontsize=9)
    fig.tight_layout()
    save(fig, "cable_afc_pfc")

    # ---------------- рисунок линеаризаций
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
    ax = axs[0]
    ax.errorbar(x1 / 1e15, y1, yerr=sy1, fmt=".", ms=3, color="C0", elinewidth=0.6)
    ax.plot(wf ** 2 / 1e15, kf ** 2 - af ** 2, "o", ms=3.5, color="C3")
    xx = np.linspace(0, x1.max(), 50)
    ax.plot(xx / 1e15, a1 * xx, "k-", lw=0.8)
    ax.set_xlabel(r"$x_1=\omega^2$, $10^{15}$ с$^{-2}$")
    ax.set_ylabel(r"$y_1=k^2-\alpha^2$, м$^{-2}$")
    ax.set_title("Ч. I: $L_xC_x$", fontsize=9)
    ax = axs[1]
    ax.errorbar(x2, alpha_s * 1e3, yerr=salpha_s * 1e3, fmt=".", ms=3, color="C0", elinewidth=0.6)
    ax.plot(np.sqrt([p["f"] for p in fx]), af * 1e3, "o", ms=3.5, color="C3")
    xx = np.linspace(0, x2.max(), 50)
    ax.plot(xx, (a2 * xx + b2) * 1e3, "k-", lw=0.8, label=r"$a_2\sqrt{\nu}+b$")
    ax.legend(fontsize=6.5, loc="upper left")
    ax.set_xlabel(r"$x_2=\sqrt{\nu}$, Гц$^{1/2}$")
    ax.set_ylabel(r"$y_2=\alpha$, $10^{-3}$ м$^{-1}$")
    ax.set_title("Ч. II, метод А", fontsize=9)
    ax = axs[2]
    ax.errorbar(x3 / 1e10, y3 * 1e3, yerr=sy3 * 1e3, fmt=".", ms=3, color="C0", elinewidth=0.6)
    ax.plot(np.array([p["f"] for p in fx]) ** 1.5 / 1e10, af * kf * 1e3, "o", ms=3.5, color="C3")
    xx = np.linspace(0, x3.max(), 50)
    ax.plot(xx / 1e10, (a3 * xx + b3) * 1e3, "k-", lw=0.8)
    ax.set_xlabel(r"$x_3=\nu^{3/2}$, $10^{10}$ Гц$^{3/2}$")
    ax.set_ylabel(r"$y_3=\alpha k$, $10^{-3}$ м$^{-2}$")
    ax.set_title("Ч. II, метод Б", fontsize=9)
    fig.tight_layout()
    save(fig, "cable_linearizations")

    # ---------------- таблица для отчёта (выборка sweep)
    with open("../figures/cable_sweep_table.csv", "w", encoding="utf-8") as fo:
        fo.write("nu_MHz,Un_U0,s_ratio,dphi_rad,alpha_1e-3_m,k_1_m,Vph_1e8\n")
        for i in range(len(f_s)):
            fo.write(f"{f_s[i]/1e6:.2f},{r_s[i]:.4f},{sr_s[i]:.4f},{P_s[i]:.3f},{alpha_s[i]*1e3:.3f},"
                     f"{k_s[i]:.4f},{w_s[i]/k_s[i]/1e8:.4f}\n")
    return dict(V=V, sV=sV, Cx=Cx, sCx=sCx, Lx=Lx, sLx=sLx, eps=eps, seps=seps, mu=mu, smu=smu,
                sigA=sigA, ssigA=ssigA, sigAo=sigAo, sigM=sigM, sigB=sigB, ssigB=ssigB)


if __name__ == "__main__":
    main()
