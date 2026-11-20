"""Обработка лабы 3.7.1, пункты 7-12 методички (2022).

Запуск из любой папки: python process_skin_effect.py [--help].
Зависимости: numpy, scipy, pandas, openpyxl, matplotlib.
Выход: figures/*.pdf, build/results.txt и build/measurement_tables.tex.
Таблицы в основном .tex вставлены непосредственно; build/measurement_tables.tex
содержит их обновлённую копию для переноса после нового расчёта.
Исходный XLSX только читается. Все внутренние величины в СИ, кроме явно
подписанных таблиц и осей. Режимы фаз по умолчанию берутся из таблицы поправок тестового скрипта.
"""

from pathlib import Path
import argparse
import hashlib
import json
import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit


LAB = Path(__file__).resolve().parents[1]

# В шрифтах CM встречаются старые даты; эти сообщения не относятся к данным.
logging.getLogger("fontTools.ttLib.tables._h_e_a_d").setLevel(logging.ERROR)

ERR_KW = dict(mec="k", mew=0.8, ecolor="k", capsize=4,
              elinewidth=1.3, capthick=1.3)


def math_number(value):
    """Короткая запись коэффициента для уравнения в легенде."""
    if value == 0:
        return "0"
    if 0.01 <= abs(value) < 10000:
        return f"{value:.4g}"
    mantissa, exponent = f"{value:.3e}".split("e")
    return rf"{float(mantissa):g}\cdot10^{{{int(exponent)}}}"


def math_uncertainty(value, uncertainty):
    """Две значащие цифры ошибки; значение округляется до того же разряда."""
    exponent = int(np.floor(np.log10(abs(value)))) if value else 0
    if 0.01 <= abs(value) < 10000:
        exponent = 0
    scaled_value = value / 10 ** exponent
    scaled_error = uncertainty / 10 ** exponent
    decimals = 1 - int(np.floor(np.log10(scaled_error)))
    digits = max(0, decimals)
    body = (rf"({round(scaled_value, decimals):.{digits}f}"
            rf"\pm {round(scaled_error, decimals):.{digits}f})")
    return body + (rf"\cdot10^{{{exponent}}}" if exponent else "")


def line_label(lhs, rhs, slope, uncertainty, slope_unit, intercept=None,
               intercept_uncertainty=None, intercept_unit=None):
    """Уравнение и коэффициенты с явными единицами, без скрытой нормировки частоты."""
    for original, russian in ((r"\tan", "tg"), (r"\sinh", "sh"), (r"\cosh", "ch")):
        lhs = lhs.replace(original, rf"\operatorname{{{russian}}}")
    coefficient = "A" if intercept is not None else "k"
    lines = [rf"${lhs}={coefficient}\,{rhs}" + ("+B$" if intercept is not None else "$"),
             rf"${coefficient}={math_uncertainty(slope, uncertainty)}$ {slope_unit}"]
    if intercept is not None:
        lines.append(rf"$B={math_uncertainty(intercept, intercept_uncertainty)}$ {intercept_unit}")
    return "\n".join(lines)


def inversion_flag(value):
    """Пусто = неизвестно; 0/нет и 1/да задают состояние CH2 INV."""
    if pd.isna(value) or str(value).strip() == "":
        return None
    token = str(value).strip().lower()
    if token in ("0", "0.0", "нет", "no", "false"):
        return 0
    if token in ("1", "1.0", "да", "yes", "true"):
        return 1
    raise ValueError(f"CH2 INV: ожидается 0/1 или нет/да, получено {value!r}")


def phase_reading_errors(source, number, u_x=0.1, u_x0=0.1):
    """По журналу: сильные помехи в p5_high начиная с num=12 включительно."""
    if source == "p5_high" and int(number) >= 12:
        return 0.2, 0.2
    return u_x, u_x0


def phase_from_reading(x, x0, inverted):
    """x - направленный сдвиг CH2 вправо; x0 - положительный полупериод.

    Инверсия добавляет pi. Выбирается ветвь запаздывания поля [0, 2*pi).
    Для сдвига влево x должен быть отрицательным, не его модулем.
    """
    if not np.isfinite(x) or not np.isfinite(x0):
        return np.nan
    if x0 <= 0:
        raise ValueError("x_0 должен быть положительным")
    return (np.pi * x / x0 + np.pi * inverted - np.pi / 2) % (2 * np.pi)


# Реконструированные режимы сдвига фаз (mode) по физическому ходу кривой и связи с U/(nu*I):
#   0 : обычный отсчёт, phi = (x / x0) * pi
#  -1 : отсчёт дополнения до pi (CH2 INV при phi < pi), phi = (1 - x / x0) * pi
#   1 : сдвиг за pi (CH2 INV = 1 при pi < phi < 2*pi), phi = (1 + x / x0) * pi
#   2 : сдвиг за полный период 2*pi на ВЧ, phi = (2 + x / x0) * pi
# None: срыв синхронизации / нулевой отсчёт (исключается из МНК)
RECONSTRUCTED_MODES = {
    # Таблица p4_low (низкие частоты)
    ('p4_low', 1): 0,
    ('p4_low', 2): 0,
    ('p4_low', 3): -1,
    ('p4_low', 4): 0,
    ('p4_low', 5): -1,
    ('p4_low', 6): 0,
    ('p4_low', 7): 0,
    ('p4_low', 8): 0,
    ('p4_low', 9): -1,
    ('p4_low', 10): -1,
    ('p4_low', 11): -1,
    ('p4_low', 12): -1,
    ('p4_low', 13): 0,
    ('p4_low', 14): 0,
    ('p4_low', 15): 0,
    ('p4_low', 16): 0,
    ('p4_low', 17): 1,
    # Таблица p5_high (высокие частоты)
    ('p5_high', 1): 1,
    ('p5_high', 2): 1,
    ('p5_high', 3): 1,
    ('p5_high', 4): 1,
    ('p5_high', 5): 1,
    ('p5_high', 6): 1,
    ('p5_high', 7): 1,
    ('p5_high', 8): 1,
    ('p5_high', 9): None,
    ('p5_high', 10): None,
    ('p5_high', 11): None,
    ('p5_high', 12): None,
    ('p5_high', 13): None,
    ('p5_high', 14): 1,
    ('p5_high', 15): 1,
    ('p5_high', 16): 2,
    ('p5_high', 17): 2,
    ('p5_high', 18): 2,
    ('p5_high', 19): 2,
    ('p5_high', 20): None,
}


def parse_mode(value):
    """Парсит значение столбца CH2 INV в целочисленный режим (-1, 0, 1, 2) или None."""
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return None
        return int(round(float(value)))
    text = str(value).strip().lower()
    if text in ('', 'nan', 'none', '?'):
        return None
    if text in ('0', 'нет', 'no', 'false', 'off'):
        return 0
    if text in ('1', 'да', 'yes', 'true', 'on'):
        return 1
    if text in ('-1', 'comp', 'inv_low'):
        return -1
    if text in ('2', '2pi'):
        return 2
    try:
        return int(round(float(text)))
    except ValueError:
        return None


def calc_psi_from_reading(x, x0, mode):
    """Вычисляет фазовый сдвиг поля psi = phi - pi/2 без заворота отрицательных фаз в +2*pi."""
    if mode is None or not (np.isfinite(x) and np.isfinite(x0) and x0 > 0):
        return np.nan
    ratio = x / x0
    if mode == -1:
        phi = (1.0 - ratio) * np.pi
    else:
        phi = (float(mode) + ratio) * np.pi
    return phi - 0.5 * np.pi


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=LAB / "data/3.7.1_raw_plain.xlsx")
    parser.add_argument("--output-dir", type=Path, default=LAB)
    parser.add_argument("--u-i-ma", type=float, default=0.1)
    parser.add_argument("--u-u-mv", type=float, default=0.1)
    parser.add_argument("--u-l-mh", type=float, default=0.001)
    parser.add_argument("--u-a-mm", type=float, default=0.5)
    parser.add_argument("--u-h-mm", type=float, default=0.1)
    parser.add_argument("--u-x-div", type=float, default=0.1)
    parser.add_argument("--u-x0-div", type=float, default=0.1)
    parser.add_argument("--amplitude-max", type=float, default=0.2, help="Верхняя nu/nu_h")
    parser.add_argument("--phase-low-max", type=float, default=0.1, help="Верхняя nu/nu_h начального участка фазы НЧ")
    parser.add_argument("--phase-high-min", type=float, default=1.0, help="Нижняя nu/nu_h для фазы ВЧ")
    parser.add_argument("--inductance-min-fraction", type=float, default=0.02,
                        help="Минимальная доля (L-Lmin)/(Lmax-Lmin) для линеаризации")
    parser.add_argument("--u-nu-hz", type=float, default=None,
                        help="Ошибка частоты в линеаризации L, Гц; без неё горизонтальные ошибки не задаются")
    parser.add_argument("--sigma-reference", type=float, default=5e7,
                        help="Сравнительная оценка из методички, S/m; не точная таблица")
    parser.add_argument("--sigma-copper", type=float, default=5.8e7,
                        help="Табличная проводимость меди при комнатной температуре, S/m")
    parser.add_argument("--phase-file", type=Path,
                        help='JSON: {"p4_low:1": {"psi_rad": 0.7, "u_psi_rad": 0.1}, ...}')
    parser.add_argument("--no-reconstruct", action="store_true", help="Использовать режимы строго из Excel")
    args = parser.parse_args()
    for key, value in vars(args).items():
        if isinstance(value, float) and (not np.isfinite(value) or value <= 0):
            parser.error(f"{key} должно быть положительным конечным числом")
    if args.inductance_min_fraction >= 1:
        parser.error("inductance_min_fraction должно быть меньше 1")
    return args


def linear_fit(x, y, uncertainty=None, origin=False):
    """МНК с масштабированием x; ковариация увеличивается при chi2/dof > 1."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    scale = np.max(np.abs(x))
    design = (x / scale)[:, None]
    if not origin:
        design = np.column_stack((design, np.ones(len(x))))
    dof = len(x) - design.shape[1]
    if dof <= 0 or scale == 0:
        raise ValueError("Недостаточно точек для аппроксимации")
    u = np.ones(len(x)) if uncertainty is None else np.asarray(uncertainty, float)
    weighted = design / u[:, None]
    coefficients = np.linalg.lstsq(weighted, y / u, rcond=None)[0]
    residual = y - design @ coefficients
    chi2_dof = np.sum((residual / u) ** 2) / dof
    covariance = np.linalg.inv(weighted.T @ weighted)
    covariance *= chi2_dof if uncertainty is None else max(1, chi2_dof)
    transform = np.diag([1 / scale] + ([] if origin else [1]))
    return (transform @ coefficients, transform @ covariance @ transform,
            float(chi2_dof), float(np.sqrt(np.mean(residual ** 2))))


def transmission(frequency, sigma, mu, a, h):
    alpha = np.sqrt(2j * np.pi * np.asarray(frequency) * sigma * mu)
    return 1 / (np.cosh(alpha * h) + alpha * a * np.sinh(alpha * h) / 2)


def origin_gls(x, y, covariance):
    """МНК через ноль с полной ковариацией преобразованных измерений."""
    scale = np.max(np.abs(x))
    t = np.asarray(x) / scale
    inverse_t = np.linalg.solve(covariance, t)
    information = t @ inverse_t
    k = inverse_t @ y / information
    residual = y - k * t
    chi = residual @ np.linalg.solve(covariance, residual) / (len(t) - 1)
    return k / scale, np.sqrt(max(1, chi) / information) / scale, chi


def write_measurement_tables(destination, sheets, amplitude, phase, inductance):
    """Таблицы приложения: исходные отсчёты и результаты текущего расчёта."""
    def number(value, decimals=None):
        if pd.isna(value) or not np.isfinite(value):
            return r"\textemdash"
        return f"{value:.{decimals}f}" if decimals is not None else f"{value:.10g}"

    def estimate(value, error):
        if not np.isfinite(value):
            return r"\textemdash"
        if not np.isfinite(error) or error <= 0:
            return number(value, 3)
        return f"${math_uncertainty(value, error)}$"

    def index(row, used=False):
        return str(int(row['num'])) + (r"$^{*}$" if used else "")

    def table(caption, label, headers, rows):
        return "\n".join([
            r"\par\medskip\noindent\begin{minipage}{\linewidth}",
            r"\makeatletter\def\@captype{table}\makeatother",
            rf"\caption{{{caption}}}\label{{{label}}}",
            r"\centering\small\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.15}",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + "r" * len(headers) + "}",
            r"\hline\hline",
            " & ".join(headers) + r" \\\hline",
            *[" & ".join(row) + r" \\" for row in rows],
            r"\hline\hline\end{tabular*}\end{minipage}\par\medskip",
        ])

    parts = [
        r"% Таблицы создаются process_skin_effect.py; исходные данные не изменяются.",
        r"Частоты в таблицах округлены до $0.1$ Гц; расчёт выполнен до округления. "
        r"$\xi=U/(\nu I)$, $K=\xi/\xi_0$, $z=(L_{\max}-L)/(L-L_{\min})$. "
        r"Прочерк означает отсутствие измерения или восстановленной фазы. "
        r"Повторные записи на границах серий сохранены.",
    ]
    derived_amplitude = amplitude.set_index(["source", "num"])
    rows = []
    for _, row in sheets["p3_amplitude"].iterrows():
        derived = derived_amplitude.loc[("p3_amplitude", row['num'])]
        xi = derived['xi, Ohm s']
        rows.append([index(row), number(row['nu, Hz'], 1), number(row['I, mA']),
                     number(row['U, mV']), number(row['nu, Hz'] ** 2 / 1e6, 6),
                     number(xi * 1e3, 4), number(xi ** -2 / 1e4, 4),
                     number(derived['H1/H0'], 5)])
    parts.append(table(
        "Амплитудные измерения (п. 3). Все точки использованы при определении $\\xi_0$.",
        "tab:raw_amplitude",
        ["№", r"$\nu$, Гц", "$I$, мА", "$U$, мВ", r"$\nu^2$, кГц$^2$",
         r"$\xi$, $10^{-3}$ Ом$\cdot$с", r"$1/\xi^2$, $10^4$ (Ом$\cdot$с)$^{-2}$", "$K$"], rows))

    parts.append(
        r"INV: состояние инверсии канала в журнале (0 --- выключена, 1 --- включена); "
        r"$m$: режим пересчёта фазы. При $m=-1$ принято $\varphi=(1-x/x_0)\pi$, "
        r"при $m=0,1,2$ принято $\varphi=(m+x/x_0)\pi$; $\psi=\varphi-\pi/2$. "
        r"В таблицах фаз звёздочкой отмечены точки фазовой аппроксимации. "
        r"$x$ и $x_0$ приведены в делениях шкалы; рядом с $\psi$ указана её погрешность.")
    for source, high in (("p4_low", False), ("p5_high", True)):
        if high:
            parts.append(r"\newpage")
        rows = []
        for _, row in phase.loc[phase.source == source].iterrows():
            derived = derived_amplitude.loc[(source, row['num'])]
            psi = row['psi, rad']
            ordinate = psi - np.pi / 4 if high else np.tan(psi)
            rows.append([
                index(row, row['fit_used']), number(row['nu, Hz'], 1),
                number(row['I, mA']), number(row['U, mV']),
                number(row['x, div']), number(row['x_0, div']),
                number(row['CH2 INV']), number(row['mode']),
                estimate(psi, row['u_psi, rad']), number(ordinate, 3),
                number(derived['xi, Ohm s'] * 1e3, 4), number(derived['H1/H0'], 5),
            ])
        parts.append(table(
            "Высокочастотная серия (п. 5)." if high else "Низкочастотная серия (п. 4).",
            "tab:raw_phase_high" if high else "tab:raw_phase_low",
            ["№", r"$\nu$, Гц", "$I$, мА", "$U$, мВ", "$x$", "$x_0$", "INV", "$m$",
             r"\shortstack{$\psi\pm\Delta\psi$\\рад}",
             r"\shortstack{$\psi-\pi/4$\\рад}" if high else r"$\tg\psi$",
             r"\shortstack{$\xi$\\$10^{-3}$ Ом$\cdot$с}", "$K$"], rows))
        if not high:
            parts.append(
                r"Для амплитудной аппроксимации использованы также точки этой серии при "
                r"$\nu\le0.2\nu_h$. Отрицательные значения и переход через полюс "
                r"$\tg\psi$ сохранены в таблице; в фазовую аппроксимацию они не входят.")

    measured = sheets["p6_inductance"].merge(
        inductance[["num", "z", "u_z", "fit_used"]], on="num", how="left", validate="one_to_one")
    rows = []
    for _, row in measured.iterrows():
        used = pd.notna(row['fit_used']) and bool(row['fit_used'])
        rows.append([index(row, used), number(row['nu, Hz'], 1), number(row['L, mH']),
                     number(row['nu, Hz'] ** 2 / 1e6, 4), estimate(row['z'], row['u_z'])])
    parts.append(table(
        "Индуктивность (п. 6). Звёздочкой отмечены точки линейной аппроксимации; "
        "$\\Delta L=0.001$ мГн.", "tab:raw_inductance",
        ["№", r"$\nu$, Гц", "$L$, мГн", r"$\nu^2$, кГц$^2$", r"$z\pm\Delta z$"], rows))
    destination.write_text("\n\n".join(parts) + "\n", encoding="utf-8")


def main():
    args = arguments()
    sheets = pd.read_excel(args.input, sheet_name=None)
    setup = sheets["setup"].set_index("Параметр")["Значение"]
    a, h = float(setup["a"]) * 1e-3, float(setup["h"]) * 1e-3
    mu = float(setup["mu_0"]) * float(setup["mu_r"])
    sigma_estimate = float(setup["sigma"])
    if min(a, h, mu, sigma_estimate) <= 0:
        raise ValueError("Некорректные параметры установки")
    nu_h = 1 / (np.pi * mu * sigma_estimate * h ** 2)
    factor = np.pi * a * h * mu
    output = args.output_dir.resolve()
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Serif", "font.size": 18,
        "axes.labelsize": 30, "axes.titlesize": 32,
        "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.fontsize": 20,
        "lines.linewidth": 2.4, "lines.markersize": 9, "axes.linewidth": 1.4,
        "xtick.major.width": 1.4, "ytick.major.width": 1.4,
        "axes.grid": True, "grid.alpha": 0.5, "grid.linestyle": "--",
        "figure.figsize": (10, 7.5), "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.fontset": "cm",
    })
    report = ["Лабораторная работа 3.7.1. Скин-эффект", "",
              f"Источник: {args.input.resolve()}",
              f"SHA256: {hashlib.sha256(args.input.read_bytes()).hexdigest()}",
              "Методика: docs/3_7_1.pdf, формулы (7), (9), (10), (12), (14), (22), пп. 7-12.",
              "Единицы результатов: СИ, если явно не указано иное. +/- означает стандартную неопределённость.",
              f"Параметры запуска: {vars(args)}", "",
              f"a = {a:.9g} m; h = {h:.9g} m; mu = {mu:.12g} H/m",
              f"sigma для задания частот = {sigma_estimate:.9g} S/m; nu_h = {nu_h:.9g} Hz",
              f"nu_h в Excel = {float(setup['nu_h']):.9g} Hz", "",
              "Модель погрешностей:",
              "0.1 mA, 0.1 mV и 0.001 mH взяты из заметок Excel и условно трактуются как 1 sigma.",
              "Если это границы равномерной ошибки, передайте значения, делённые на sqrt(3).",
              "Погрешность частоты неизвестна и не включена. Общие систематические ошибки приборов неизвестны.",
              "Ковариации МНК масштабируются на max(1, chi2/dof); без заданных ошибок - по остаткам.",
              "Это не устраняет систематическую ошибку приближённой физической модели.",
              "Погрешности геометрии уточнены пользователем: h 0.1 mm, a 0.5 mm (последнее число ответа отнесено к a).",
              "Они условно трактуются как стандартные и независимые; если a вычислено через h, нужна их ковариация.",
              "По умолчанию уточнения заменяют неоднозначные строки '1?' в Excel, не меняя сам файл."]
    if args.u_a_mm is None or args.u_h_mm is None:
        report.append("ВНИМАНИЕ: полные погрешности sigma недоступны без погрешностей геометрии.")
    results = []
    previous_sigma = {}

    def save(name, xlabel, ylabel, title, legend_loc="best", legend_fontsize=20):
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.title(title)
        plt.legend(loc=legend_loc, fontsize=legend_fontsize)
        plt.tight_layout()
        plt.savefig(figures / name)
        plt.close()

    def conductivity(name, value, error, h_power=1, a_power=1, status="предварительно"):
        full = None
        if args.u_a_mm is not None and args.u_h_mm is not None:
            full = np.sqrt(error ** 2 + value ** 2 * (
                (a_power * args.u_a_mm * 1e-3 / a) ** 2
                + (h_power * args.u_h_mm * 1e-3 / h) ** 2))
        results.append((name, value, error, full, status))

    amplitude = []
    for sheet in ("p3_amplitude", "p4_low", "p5_high"):
        frame = sheets[sheet].copy()
        frame["source"] = sheet
        required = ["nu, Hz", "I, mA", "U, mV"]
        missing = frame[required].isna().any(axis=1)
        report.append(f"{sheet}: пропущены num {frame.loc[missing, 'num'].tolist()} (нет амплитудных данных).")
        frame = frame.loc[~missing].copy()
        if (frame[required] <= 0).any().any():
            raise ValueError(f"{sheet}: частота, ток и напряжение должны быть > 0")
        frame["xi, Ohm s"] = frame["U, mV"] / frame["I, mA"] / frame["nu, Hz"]
        frame["u_xi, Ohm s"] = frame["xi, Ohm s"] * np.hypot(
            args.u_u_mv / frame["U, mV"], args.u_i_ma / frame["I, mA"])
        amplitude.append(frame)
    amplitude = pd.concat(amplitude, ignore_index=True)
    selected = amplitude[(amplitude["source"] != "p5_high")
                         & (amplitude["nu, Hz"] <= args.amplitude_max * nu_h)]
    f = selected["nu, Hz"].to_numpy()
    xi = selected["xi, Ohm s"].to_numpy()
    y, uy = xi ** -2, 2 * selected["u_xi, Ohm s"].to_numpy() / xi ** 3
    coef, cov, chi, rms = linear_fit(f ** 2, y, uy)
    slope, intercept = coef
    if min(slope, intercept) <= 0:
        raise ValueError("Амплитудная аппроксимация дала неположительный наклон или пересечение")
    xi0 = intercept ** -0.5
    u_xi0 = 0.5 * intercept ** -1.5 * np.sqrt(cov[1, 1])
    sigma = np.sqrt(slope / intercept) / factor
    gradient = sigma / 2 * np.array([1 / slope, -1 / intercept])
    conductivity("Амплитуда", sigma, np.sqrt(gradient @ cov @ gradient))
    report += ["", "1. Амплитудный метод: 1/xi^2 = A nu^2 + B; xi = U/(nu I)",
               f"N = {len(f)}, nu = {f.min():.8g}..{f.max():.8g} Hz; nu/nu_h <= {args.amplitude_max}",
               f"A = {slope:.10g} +/- {np.sqrt(cov[0, 0]):.5g} Ohm^-2",
               f"B = {intercept:.10g} +/- {np.sqrt(cov[1, 1]):.5g} (Ohm s)^-2",
               f"cov(A,B) = {cov[0, 1]:.10g}; chi2/dof = {chi:.6g}; RMS(y) = {rms:.6g}",
               f"xi0 = {xi0:.10g} +/- {u_xi0:.5g} Ohm s",
               "sigma = sqrt(A/B)/(pi a h mu); учтена ковариация A,B."]
    plt.figure()
    plt.errorbar(f ** 2 / 1e6, y, yerr=uy, fmt="o", color="C0", **ERR_KW)
    grid = np.linspace(0, f.max() ** 2, 250)
    plt.plot(grid / 1e6, slope * grid + intercept, "C3-",
             label=line_label(r"1/\xi^2", r"\nu^2", slope,
                              np.sqrt(cov[0, 0]), r"Ом$^{-2}$", intercept,
                              np.sqrt(cov[1, 1]), r"(Ом·с)$^{-2}$"))
    ax = plt.gca()
    zoom_max = 0.05 * f.max() ** 2
    zoom_points = f ** 2 <= zoom_max
    inset = ax.inset_axes([0.53, 0.12, 0.43, 0.28])
    inset.errorbar(f[zoom_points] ** 2 / 1e6, y[zoom_points], yerr=uy[zoom_points],
                   fmt="o", color="C0", markersize=6, **ERR_KW)
    zoom_grid = np.linspace(0, zoom_max, 200)
    inset.plot(zoom_grid / 1e6, slope * zoom_grid + intercept, "C3-", linewidth=1.8)
    inset.set_xlim(0, zoom_max / 1e6)
    bottom = min(intercept, np.min(y[zoom_points] - uy[zoom_points]))
    top = max(slope * zoom_max + intercept, np.max(y[zoom_points] + uy[zoom_points]))
    margin = 0.12 * (top - bottom)
    inset.set_ylim(bottom - margin, top + margin)
    inset.set_title("Начальный участок", fontsize=18)
    inset.tick_params(labelsize=13)
    inset.xaxis.set_major_locator(MaxNLocator(3))
    inset.yaxis.set_major_locator(MaxNLocator(3))
    ax.indicate_inset_zoom(inset, edgecolor="0.5", alpha=0.6)
    save("amplitude_linear.pdf", r"$\nu^2$, кГц$^2$", r"$1/\xi^2$, (Ом·с)$^{-2}$", "Амплитудный метод",
         legend_loc="upper left")

    # Фаза: только явно подтверждённые значения могут войти в итоговую sigma.
    corrections = json.loads(args.phase_file.read_text(encoding="utf-8")) if args.phase_file else {}
    phase = pd.concat([sheets[s].assign(source=s) for s in ("p4_low", "p5_high")], ignore_index=True)
    if "CH2 INV" not in phase:
        phase["CH2 INV"] = np.nan
    known_keys = {f"{r['source']}:{int(r['num'])}" for _, r in phase.iterrows()}
    if set(corrections) - known_keys:
        raise ValueError(f"Неизвестные ключи фаз: {set(corrections) - known_keys}")
    phase["psi_raw, rad"] = np.pi * (phase["x, div"] / phase["x_0, div"] - 0.5)
    phase["psi, rad"] = np.nan
    phase["u_psi, rad"] = np.nan
    phase["confirmed"] = False
    phase["fit_used"] = False
    phase["mode"] = np.nan
    phase["mode_source"] = "Excel"
    for idx, row in phase.iterrows():
        key = f"{row['source']}:{int(row['num'])}"
        if not np.isfinite(row['nu, Hz']) or row['nu, Hz'] <= 0:
            raise ValueError(f"Некорректная частота: {key}")
        if np.isfinite(row['x_0, div']) and row['x_0, div'] <= 0:
            raise ValueError(f"x_0 должен быть положительным: {key}")
        mode_key = (str(row['source']), int(row['num']))
        if not args.no_reconstruct and mode_key in RECONSTRUCTED_MODES:
            mode = RECONSTRUCTED_MODES[mode_key]
            phase.loc[idx, "mode_source"] = "таблица поправок тестового скрипта"
        else:
            mode = parse_mode(row['CH2 INV'])
        phase.loc[idx, "mode"] = np.nan if mode is None else mode
        psi = calc_psi_from_reading(row['x, div'], row['x_0, div'], mode)
        phase.loc[idx, "psi, rad"] = psi
        phase.loc[idx, "confirmed"] = np.isfinite(psi)
        if args.u_x_div is not None and args.u_x0_div is not None and row["x_0, div"] > 0:
            u_x, u_x0 = phase_reading_errors(row['source'], row['num'], args.u_x_div, args.u_x0_div)
            phase.loc[idx, "u_psi, rad"] = np.pi * np.hypot(
                u_x / row["x_0, div"], row["x, div"] * u_x0 / row["x_0, div"] ** 2)
        if key in corrections:
            phase.loc[idx, "mode_source"] = "--phase-file"
            entry = corrections[key]
            if not np.isfinite(entry["psi_rad"]):
                raise ValueError(f"Некорректная фаза {key}")
            phase.loc[idx, "psi, rad"] = entry["psi_rad"]
            if "u_psi_rad" in entry:
                if not np.isfinite(entry["u_psi_rad"]) or entry["u_psi_rad"] <= 0:
                    raise ValueError(f"Некорректная погрешность фазы {key}")
                phase.loc[idx, "u_psi, rad"] = entry["u_psi_rad"]
            phase.loc[idx, "confirmed"] = True
    report += ["", "2-3. Фазовые методы", "mode=-1: phi=(1-x/x0)*pi; иначе phi=(mode+x/x0)*pi; psi=phi-pi/2 без modulo.",
               f"u(x)={args.u_x_div} div; u(x0)={args.u_x0_div} div; приняты независимыми стандартными ошибками.",
               "Исключение по указанию пользователя: p5_high, num >= 12 (nu/nu_h от 3.582), u(x)=u(x0)=0.2 div из-за помех.",
               "u(psi)=pi*sqrt((u(x)/x0)^2+(x*u(x0)/x0^2)^2).",
               "u(tan psi)=u(psi)/cos(psi)^2; u(psi-pi/4)=u(psi). Это линейное распространение ошибок.",
               "Вблизи полюса tan линейная оценка ненадёжна. Ошибка частоты не задана: горизонтальные усы не строятся.",
               "Режимы и исключения перенесены из исправленного пользователем plot_phase_test.py.",
               "По умолчанию таблица RECONSTRUCTED_MODES имеет приоритет над Excel; None исключает точку.",
               "--no-reconstruct отключает таблицу и использует режим из CH2 INV; --phase-file имеет высший приоритет.",
               "Режимы -1,0,1,2 описывают способ отсчёта и число pi, а не только состояние кнопки инверсии.",
               "confirmed означает доступную фазу по выбранному режиму, а не независимое подтверждение реконструкции.",
               "Файл JSON задаёт psi (фаза ПОЛЯ, уже без pi/2), а не phi; исходный Excel не изменяется.",
               "НЧ: начальный участок до 0.1 nu_h по умолчанию, равные веса; ВЧ: строго nu > max(1, phase_high_min)*nu_h.",
               "Фазовые зависимости приближённые; nu > nu_h ещё не гарантирует глубокую ВЧ-асимптотику nu >> nu_h.",
               "p5_high:9–13: x=[0.2,0,0,0,0] div, CH2 INV=1; ветвь неоднозначна, модуль исходной ординаты не является измеренной фазой. Исключены без восстановления.",
               "p4_low:9 (405 Hz) и p4_low:17 (1126 Hz) скрыты как промах и перескок через полюс; исходные данные сохранены."]
    # Старая обработка пересчитывается на том же входе для сравнения чисел.
    for high in (False, True):
        old_selection = ((phase["source"] == "p5_high")
                         & ((phase["nu, Hz"] >= nu_h) | phase["num"].isin([2, 4]))) if high else (
                         (phase["source"] == "p4_low") & (phase["nu, Hz"] <= 0.45 * nu_h))
        old = phase.loc[old_selection & phase["confirmed"]].copy()
        psi_old = old["psi, rad"].to_numpy()
        old = old.loc[(psi_old > np.pi / 4) if high else ((psi_old > 0) & (psi_old < np.pi / 2))]
        if len(old) >= 3:
            old_x = np.sqrt(old["nu, Hz"].to_numpy()) if high else old["nu, Hz"].to_numpy()
            old_y = old["psi, rad"].to_numpy() - np.pi / 4 if high else np.tan(old["psi, rad"].to_numpy())
            old_u = old["u_psi, rad"].to_numpy()
            if not high:
                old_u = old_u / np.cos(old["psi, rad"].to_numpy()) ** 2
            old_c, _, _, _ = linear_fit(old_x, old_y, old_u, origin=True)
            previous_sigma["Фаза ВЧ" if high else "Фаза НЧ"] = old_c[0] ** 2 / (np.pi * mu * h ** 2) if high else old_c[0] / factor

    for high in (False, True):
        if high:
            subset = phase[(phase["source"] == "p5_high")
                           & (phase["nu, Hz"] > max(1.0, args.phase_high_min) * nu_h)].copy()
            x = np.sqrt(subset["nu, Hz"].to_numpy())
            y = subset["psi, rad"].to_numpy() - np.pi / 4
            uy = subset["u_psi, rad"].to_numpy()
            name, xlabel, ylabel = "Фаза ВЧ", r"$\sqrt{\nu}$, Гц$^{1/2}$", r"$\psi-\pi/4$, рад"
        else:
            subset = phase[(phase["source"] == "p4_low") & (phase["nu, Hz"] <= args.phase_low_max * nu_h)].copy()
            x = subset["nu, Hz"].to_numpy()
            y = np.tan(subset["psi, rad"].to_numpy())
            uy = subset["u_psi, rad"].to_numpy() / np.cos(subset["psi, rad"].to_numpy()) ** 2
            name, xlabel, ylabel = "Фаза НЧ", r"$\nu$, Гц", r"$\operatorname{tg}\,\psi$"
        usable = subset["confirmed"].to_numpy() & np.isfinite(y)
        if not high:
            usable &= np.abs(np.cos(subset["psi, rad"].to_numpy())) > 1e-8
            usable &= (subset["psi, rad"].to_numpy() > 0) & (subset["psi, rad"].to_numpy() < np.pi / 2)
        else:
            usable &= y > 0
        plt.figure()
        # Промах и переход через полюс не показываем ни на одном фазовом графике.
        phase_visible = phase.loc[~((phase.source == "p4_low") & phase["num"].isin([9, 17]))]
        plotted = phase_visible if high else phase_visible.loc[(phase_visible.source == "p4_low")
                    & (phase_visible["nu, Hz"] <= args.phase_low_max * nu_h)]
        all_x = np.sqrt(plotted["nu, Hz"]) if high else plotted["nu, Hz"]
        all_y = plotted["psi, rad"] - np.pi / 4 if high else np.tan(plotted["psi, rad"])
        all_uy = plotted["u_psi, rad"] if high else plotted["u_psi, rad"] / np.cos(plotted["psi, rad"]) ** 2
        used_indices = subset.index[usable]
        outside = plotted["confirmed"] & ~plotted.index.isin(used_indices)
        if high:
            for source, color in (("p4_low", "C1"), ("p5_high", "C0")):
                series = plotted.loc[plotted.source == source]
                confirmed = series["confirmed"]
                plt.errorbar(np.sqrt(series.loc[confirmed, "nu, Hz"]),
                             series.loc[confirmed, "psi, rad"] - np.pi / 4,
                             yerr=series.loc[confirmed, "u_psi, rad"],
                             fmt="o", color=color, **ERR_KW)
            report.append("Фаза ВЧ: НЧ-серия оранжевым, ВЧ-серия синим; невосстановленные отсчёты не показаны и не входят в МНК.")
        elif outside.any():
            plt.errorbar(all_x.loc[outside], all_y.loc[outside], yerr=all_uy.loc[outside],
                         fmt="o", color="0.7", **ERR_KW)
        raw = plotted
        unknown = ~raw["confirmed"]
        # Отсчёт без восстановленной фазы не участвует в МНК.
        report.append(f"{name}: нет восстановленной фазы: {raw.loc[unknown, ['source', 'num']].to_dict('records')}")
        report.append(f"{name}: исключены вне физической области фазы: {subset.loc[subset['confirmed'] & ~usable, 'num'].tolist()}")
        report.append(f"{name}: заданная граница nu/nu_h = {args.phase_high_min if high else args.phase_low_max}; подтверждено N={usable.sum()}")
        if usable.sum() >= 3:
            phase.loc[subset.index[usable], "fit_used"] = True
            uncertainty = uy[usable] if high and np.all(np.isfinite(uy[usable]) & (uy[usable] > 0)) else None
            c, v, chi, rms = linear_fit(x[usable], y[usable], uncertainty, origin=True)
            k, uk = c[0], np.sqrt(v[0, 0])
            if not high:
                # Равные веса для tg(psi): ошибка точки не задаёт её влияние на наклон.
                propagated = np.sqrt(np.sum((x[usable] * uy[usable]) ** 2)) / np.sum(x[usable] ** 2)
                uk = max(uk, propagated)
                report += ["НЧ: равные веса на начальном участке; ошибка наклона — максимум оценки по остаткам и распространения ошибок ординат.",
                           f"НЧ: k={k:.10g}, u_k(остатки)={np.sqrt(v[0, 0]):.6g}, u_k(отсчёты)={propagated:.6g}; chi2 для равных весов не нормирован на приборные ошибки."]
                cw, _, _, _ = linear_fit(x[usable], y[usable], uy[usable], origin=True)
                report.append(f"Контроль на тех же точках: sigma с прежними весами tg = {cw[0] / factor:.10g} S/m.")
                def phase_model(frequency, slope_phase):
                    return np.arctan(slope_phase * frequency)
                phase_c, phase_v = curve_fit(phase_model, x[usable], subset.loc[usable, "psi, rad"],
                                            sigma=subset.loc[usable, "u_psi, rad"], p0=[k],
                                            absolute_sigma=True, bounds=(0, np.inf))
                report.append(f"Контроль без преобразования tg: fit psi=arctg(k*nu), sigma={phase_c[0] / factor:.10g} S/m (диагностика, не заменяет равновесовой результат).")
                for boundary in (0.08, 0.1, 0.12, 0.15):
                    check = phase_visible.loc[(phase_visible.source == "p4_low")
                                             & (phase_visible["nu, Hz"] <= boundary * nu_h)
                                             & phase_visible["confirmed"]
                                             & (phase_visible["psi, rad"] > 0)
                                             & (phase_visible["psi, rad"] < np.pi / 2)]
                    if len(check) >= 3:
                        cc, _, _, _ = linear_fit(check["nu, Hz"], np.tan(check["psi, rad"]), origin=True)
                        report.append(f"Чувствительность НЧ: граница {boundary} nu_h, N={len(check)}, sigma={cc[0] / factor:.10g} S/m (равные веса).")
            if k <= 0:
                raise ValueError(f"{name}: неположительный наклон")
            value = k ** 2 / (np.pi * mu * h ** 2) if high else k / factor
            error = 2 * value * uk / k if high else uk / factor
            conductivity(name, value, error, h_power=2 if high else 1, a_power=0 if high else 1)
            metric = "chi2/dof" if high else "s² остатков (не chi2/dof)"
            report += [f"k = {k:.10g} +/- {uk:.5g} {'rad Hz^-0.5' if high else 'Hz^-1'}; {metric} = {chi:.6g}; RMS = {rms:.6g}",
                       f"Использованы: {subset.loc[usable, ['source', 'num']].to_dict('records')}",
                       "sigma = k²/(pi mu h²)" if high else "sigma = k/(pi a h mu)"]
            if not high:
                plt.errorbar(x[usable], y[usable], yerr=uy[usable], fmt="o",
                             color="C0", **ERR_KW)
            domain = np.linspace(0, max(x[usable]), 200)
            plt.plot(domain, k * domain, "C3-", label=line_label(
                r"\psi-\pi/4" if high else r"\operatorname{tg}\,\psi",
                r"\sqrt{\nu}" if high else r"\nu", k, uk,
                r"рад·Гц$^{-1/2}$" if high else r"Гц$^{-1}$"))
        else:
            results.append((name, np.nan, np.nan, None, "НЕ ОПРЕДЕЛЕНА: уточнить фазы"))
            report.append("sigma НЕ ОПРЕДЕЛЕНА: менее трёх подтверждённых точек на выбранном участке.")
        save("phase_high.pdf" if high else "phase_low.pdf", xlabel, ylabel,
             "Фазовый метод: " + ("высокие частоты" if high else "низкие частоты"),
             legend_loc="upper left" if high else "best", legend_fontsize=18 if high else 20)

    # Lmin нельзя подставлять как минимальную измеренную L: в этой точке
    # знаменатель (22) обращается в нуль. Оцениваем обе асимптоты по модели.
    inductance = sheets["p6_inductance"].copy()
    missing = inductance[["nu, Hz", "L, mH"]].isna().any(axis=1)
    report += ["", "4. Индуктивность", f"Нет L: num {inductance.loc[missing, 'num'].tolist()}; не интерполируются."]
    inductance = inductance.loc[~missing].copy()
    f = inductance["nu, Hz"].to_numpy()
    measured_l = inductance["L, mH"].to_numpy()
    if np.any(f <= 0) or np.any(measured_l <= 0):
        raise ValueError("Частота и индуктивность должны быть положительными")
    if len(f) < 5:
        raise ValueError("Для определения асимптот нужно хотя бы 5 точек с выходом на полку")

    def l_model(frequency, l_min, difference, sigma_msm):
        return l_min + difference / (1 + (factor * sigma_msm * 1e6 * frequency) ** 2)

    initial = [measured_l.min(), np.ptp(measured_l), 50]
    # Асимптоты закрепляются всем диапазоном, включая измеренную ВЧ-полку.
    p, covariance_raw = curve_fit(l_model, f, measured_l, p0=initial,
                                 bounds=(0, np.inf), sigma=np.full(len(f), args.u_l_mh),
                                 absolute_sigma=True, maxfev=20000)
    residual = measured_l - l_model(f, *p)
    chi = np.sum((residual / args.u_l_mh) ** 2) / (len(f) - 3)
    noise_variance = args.u_l_mh ** 2 * max(1, chi)
    covariance = covariance_raw * max(1, chi)
    l_min, difference, sigma_msm = p
    l_max = l_min + difference
    ul_min = np.sqrt(covariance[0, 0])
    ul_max = np.sqrt(covariance[0, 0] + covariance[1, 1] + 2 * covariance[0, 1])
    old_chosen = f <= 0.2 * nu_h
    if old_chosen.sum() >= 4:
        old_p, _ = curve_fit(l_model, f[old_chosen], measured_l[old_chosen], p0=initial,
                             bounds=(0, np.inf), sigma=np.full(old_chosen.sum(), args.u_l_mh),
                             absolute_sigma=True, maxfev=20000)
        previous_sigma["Индуктивность"] = old_p[2] * 1e6
        report += [f"Прежний fit по {old_chosen.sum()} НЧ-точкам: Lmin={old_p[0]:.10g} mH, Lmax={old_p[0]+old_p[1]:.10g} mH.",
                   f"Изменение асимптот: Lmin {old_p[0]:.7g} -> {l_min:.7g}; Lmax {old_p[0]+old_p[1]:.7g} -> {l_max:.7g} mH."]
    report += ["", "Асимптоты индуктивности по всему диапазону:",
               "L = Lmin + (Lmax-Lmin)/(1+(pi*a*h*mu*sigma*nu)^2).",
               "На всём диапазоне это эмпирическая интерполяция между пределами, а не точное ВЧ-решение.",
               f"N={len(f)}; dof={len(f)-3}; nu={min(f):.6g}..{max(f):.6g} Hz; chi2/dof={chi:.6g}; RMS={np.sqrt(np.mean(residual**2)):.6g} mH",
               f"Lmax = {l_max:.10g} +/- {ul_max:.5g} mH; Lmin = {l_min:.10g} +/- {ul_min:.5g} mH",
               f"sigma параметр полной интерполяции = {sigma_msm * 1e6:.10g} +/- {np.sqrt(covariance[2,2])*1e6:.5g} S/m",
               "Ковариация [Lmin (mH), Lmax-Lmin (mH), sigma (MS/m)]:",
               np.array2string(covariance, precision=9)]
    plt.figure()
    plt.errorbar(f, measured_l, yerr=args.u_l_mh, fmt="o", color="C0", **ERR_KW)
    domain = np.geomspace(min(f) / 2, max(f), 400)
    plt.plot(domain, l_model(domain, *p), "C3-", label=(
        rf"$L={l_min:.4g}+\dfrac{{{difference:.4g}}}"
        rf"{{1+({math_number(factor * sigma_msm * 1e6)}\,\nu)^2}}$"))
    plt.axhline(l_min, color="0.5", ls=":", linewidth=1.2)
    plt.xscale("log")
    save("inductance.pdf", r"$\nu$, Гц", "$L$, мГн", "Индуктивность соленоида")

    denominator = measured_l - l_min
    z = (l_max - measured_l) / denominator
    # Рабочий участок задаётся разрешимостью разности и удалённостью от полки.
    limit = max(5 * np.hypot(args.u_l_mh, ul_min), args.inductance_min_fraction * difference)
    chosen = (denominator > limit) & (measured_l < l_max)
    if chosen.sum() < 3:
        raise ValueError("Менее трёх точек индуктивности достаточно удалены от полки")

    # Lmin,Lmax найдены из тех же L_i: включаем перекрёстные корреляции.
    t = (factor * sigma_msm * 1e6 * f) ** 2
    jacobian = np.column_stack((np.ones(len(f)), 1 / (1 + t),
                               -2 * difference * t / (sigma_msm * (1 + t) ** 2)))
    parameter_sensitivity = np.linalg.pinv(jacobian)
    dz_dl = -difference / denominator ** 2
    dz_dp = np.column_stack((difference / denominator ** 2, 1 / denominator, np.zeros(len(f))))
    total_derivative = np.diag(dz_dl) + dz_dp @ parameter_sensitivity
    z_covariance = noise_variance * total_derivative @ total_derivative.T
    u_z = np.sqrt(np.maximum(0, np.diag(z_covariance)))
    x = f[chosen] ** 2
    selected_covariance = z_covariance[np.ix_(chosen, chosen)]
    slope_l, u_slope_l, chi_linear = origin_gls(x, z[chosen], selected_covariance)
    if args.u_nu_hz is not None:
        for _ in range(10):
            effective_covariance = selected_covariance + np.diag((slope_l * 2 * f[chosen] * args.u_nu_hz) ** 2)
            slope_l, u_slope_l, chi_linear = origin_gls(x, z[chosen], effective_covariance)
    if slope_l <= 0:
        raise ValueError("Линеаризация L дала неположительный наклон")
    sigma_l = np.sqrt(slope_l) / factor
    u_sigma_l = sigma_l * u_slope_l / (2 * slope_l)
    conductivity("Индуктивность", sigma_l, u_sigma_l)
    inductance["z"] = z
    inductance["u_z"] = u_z
    inductance["fit_used"] = chosen
    plt.figure()
    plt.errorbar(f[chosen] ** 2 / 1e6, z[chosen], yerr=u_z[chosen],
                 xerr=None if args.u_nu_hz is None else 2 * f[chosen] * args.u_nu_hz / 1e6,
                 fmt="o", color="C0", label="Точки подгонки", **ERR_KW)
    outside = ~chosen
    if outside.any():
        plt.errorbar(f[outside] ** 2 / 1e6, z[outside], yerr=u_z[outside],
                     xerr=None if args.u_nu_hz is None else 2 * f[outside] * args.u_nu_hz / 1e6,
                     fmt="o", color="C1", label="Остальные измерения", **ERR_KW)
    domain = np.linspace(0, max(f[chosen]) ** 2, 250)
    plt.plot(domain / 1e6, slope_l * domain, "C3-",
             label=line_label(r"\frac{L_{\max}-L}{L-L_{\min}}", r"\nu^2",
                              slope_l * 1e6, u_slope_l * 1e6, r"кГц$^{-2}$"))
    if outside.any():
        continuation = np.linspace(max(f[chosen]) ** 2, max(f) ** 2, 250)
        plt.plot(continuation / 1e6, slope_l * continuation, "C3--",
                 label="Продолжение прямой")
        inset = plt.gca().inset_axes([0.54, 0.12, 0.42, 0.28])
        inset.errorbar(f[chosen] ** 2 / 1e6, z[chosen], yerr=u_z[chosen],
                      xerr=None if args.u_nu_hz is None else 2 * f[chosen] * args.u_nu_hz / 1e6,
                      fmt="o", color="C0", markersize=6, **ERR_KW)
        inset.plot(domain / 1e6, slope_l * domain, "C3-", linewidth=1.8)
        inset.set_title("Участок подгонки", fontsize=16)
        inset.tick_params(labelsize=13)
        inset.xaxis.set_major_locator(MaxNLocator(3))
        inset.yaxis.set_major_locator(MaxNLocator(3))
    report += [f"Рабочий участок: L-Lmin > {limit:.7g} mH = max(5*u(L-Lmin), {args.inductance_min_fraction}*(Lmax-Lmin)); N={chosen.sum()}; nu={min(f[chosen]):.7g}..{max(f[chosen]):.7g} Hz.",
               f"Использованы номера L: {inductance.loc[chosen, 'num'].tolist()}",
               "Взвешенный МНК z=k*nu^2 через ноль с полной ковариацией (GLS).",
               "Ошибки z включают зависимость Lmin,Lmax от тех же измерений; ковариация учитывает общий масштаб остатков полного fit.",
               f"Наклон z(nu²) = {slope_l:.10g} +/- {u_slope_l:.5g} Hz^-2; chi2/dof={chi_linear:.6g}",
               "На оси x указаны кГц^2; коэффициент k в легенде дан в кГц^-2 (наклон в Гц^-2 умножен на 10^6).",
               "Линеаризация не является независимым измерением относительно оценки асимптот.",
               "Погрешность частоты не задана; горизонтальные ошибки в линеаризации L включаются через --u-nu-hz." if args.u_nu_hz is None else f"Линеаризация L: u(nu)={args.u_nu_hz} Hz; u(nu²)=2*nu*u(nu)."]
    save("inductance_linear.pdf", r"$\nu^2$, кГц$^2$", r"$(L_{\max}-L)/(L-L_{\min})$",
         "Метод индуктивности", legend_loc="upper left", legend_fontsize=16)

    report += ["", "5. Сводная таблица проводимости",
               f"Сравнение с оценкой методички {args.sigma_reference:.9g} S/m (это НЕ точное табличное значение при заданной температуре).",
               f"Табличная медь: {args.sigma_copper:.9g} S/m (ориентир для комнатной температуры; температура образца не измерена).",
               "Метод; sigma (S/m); u_fit (S/m); u_с_геометрией (S/m); отклонение от 5e7 (%); отклонение от меди (%); статус"]
    for name, value, error, full, status in results:
        report.append(f"{name}; {value:.10g}; {error:.6g}; {full if full is not None else 'не определена'}; {(value / args.sigma_reference - 1) * 100:.6g}; {(value / args.sigma_copper - 1) * 100:.6g}; {status}")
    report.append("u_fit не включает геометрию, неизвестную систематику приборов и ошибку приближения.")
    report += ["", "Изменения относительно прежней обработки на том же XLSX:",
               "Амплитудный метод не изменён; прежние фазовые границы и веса, а также L по четырём НЧ-точкам пересчитаны для сравнения."]
    for name, value, error, full, status in results:
        old_value = previous_sigma.get(name, value)
        report.append(f"{name}: {old_value / 1e7:.6g} -> {value / 1e7:.6g} *10^7 S/m; изменение {(value / old_value - 1) * 100:.4g}%")
    valid = [r[1] for r in results if np.isfinite(r[1]) and r[1] > 0]
    amplitude["H1/H0"] = amplitude["xi, Ohm s"] / xi0
    # У калибровочных точек xi и xi0 коррелированы; не выдаём независимую сумму за точную ошибку.
    amplitude["u_ratio_point"] = amplitude["u_xi, Ohm s"] / xi0
    report += ["", "6. Ослабление поля (формула 7)",
               f"sigma_min = {min(valid):.10g}; sigma_max = {max(valid):.10g} S/m",
               "Кривые рассчитаны по новым минимальной и максимальной точечным оценкам; это не доверительный интервал.",
               "u_ratio_point = u_xi/xi0: только ошибка данной точки; общая относительная ошибка нормировки:",
               f"u_xi0/xi0 = {u_xi0 / xi0:.7g}. Для калибровочных точек ошибки коррелированы.",
               "Повторные точки на границах p3/p4/p5 сохранены; независимость этих записей не подтверждена."]
    plt.figure()
    for source, frame in amplitude.groupby("source", sort=False):
        plt.errorbar(frame["nu, Hz"], frame["H1/H0"], yerr=frame["u_ratio_point"],
                     fmt="o", **ERR_KW)
    domain = np.geomspace(amplitude["nu, Hz"].min(), amplitude["nu, Hz"].max(), 500)
    for label, value in (("min", min(valid)), ("max", max(valid))):
        prediction = np.abs(transmission(domain, value, mu, a, h))
        plt.plot(domain, prediction, label=rf"$\sigma={value / 1e7:.2f}\cdot10^7$ См/м")
        amplitude[f"theory_{label}"] = np.abs(transmission(amplitude["nu, Hz"], value, mu, a, h))
        deviation = amplitude["H1/H0"] - amplitude[f"theory_{label}"]
        report.append(f"RMS отклонения H1/H0 от теории sigma_{label}: {np.sqrt(np.mean(deviation ** 2)):.7g}")
    plt.xscale("log")
    save("attenuation.pdf", r"$\nu$, Гц", r"$|H_1|/|H_0|$", "Ослабление магнитного поля")
    report += ["", "Глубина скин-слоя delta = 1/sqrt(pi nu mu sigma):"]
    for value in sorted(set(valid + [args.sigma_reference, args.sigma_copper])):
        report.append(f"sigma={value:.9g} S/m: delta(50 Hz)={1e3 / np.sqrt(np.pi * 50 * mu * value):.7g} mm; delta(50 kHz)={1e3 / np.sqrt(np.pi * 50000 * mu * value):.7g} mm")
    report += ["", "7. Производные данные для отчёта (nan = нет измерения или результата)",
               "Амплитуда; mV/mA = Ohm, частота в Hz:",
               amplitude[["source", "num", "nu, Hz", "xi, Ohm s", "u_xi, Ohm s", "H1/H0", "u_ratio_point", "theory_min", "theory_max"]].to_string(index=False, float_format=lambda v: f"{v:.9g}"),
               "", "Фаза, rad; confirmed=True означает выбранную ветвь (реконструкция или --phase-file):",
               phase[["source", "num", "nu, Hz", "CH2 INV", "mode", "mode_source", "psi_raw, rad", "psi, rad", "u_psi, rad", "confirmed"]].to_string(index=False, float_format=lambda v: f"{v:.9g}"),
               "", "Индуктивность; fit_used отмечает участок оценки sigma:",
               inductance[["num", "nu, Hz", "L, mH", "z", "u_z", "fit_used"]].to_string(index=False, float_format=lambda v: f"{v:.9g}"),
               "", "Графики: " + ", ".join(["amplitude_linear.pdf", "phase_low.pdf", "phase_high.pdf", "inductance.pdf", "inductance_linear.pdf", "attenuation.pdf"])]
    build = output / "build"
    build.mkdir(parents=True, exist_ok=True)
    write_measurement_tables(build / "measurement_tables.tex", sheets, amplitude, phase, inductance)
    destination = build / "results.txt"
    destination.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Результаты: {destination}")
    print(f"Графики: {figures}")
    for name, value, error, _, status in results:
        print(f"{name}: {value:.6g} +/- {error:.3g} S/m; {status}")


if __name__ == "__main__":
    main()
