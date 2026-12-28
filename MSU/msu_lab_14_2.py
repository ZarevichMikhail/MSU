"""Расчёт последовательной RC-цепи при E_m = 10 В, f = 50 Гц и построение графиков."""

from dataclasses import dataclass
import math

import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class RCResult:
    """Результаты расчёта последовательной RC-цепи переменного тока."""

    freq_hz: float
    omega_rad_s: float
    period_s: float
    e_amp_v: float
    e_rms_v: float
    x_c_ohm: float
    z_ohm: float
    i_amp_a: float
    i_rms_a: float
    phi_rad: float
    phi_deg: float
    dx_s: float
    f_t_deg: float
    u_r_rms_v: float
    u_c_rms_v: float
    u_r_amp_v: float
    u_c_amp_v: float
    power_w: float
    cos_phi: float


def solve_rc_circuit(
    e_amp_v: float = 10.0,
    r_ohm: float = 100.0,
    c_farad: float = 53e-6,
    freq_hz: float = 50.0,
) -> RCResult:
    """Рассчитывает параметры последовательной RC-цепи по амплитуде ЭДС и частоте.

    Parameters
    ----------
    e_amp_v : float
        Амплитудное значение ЭДС источника, В.
    r_ohm : float
        Активное сопротивление резистора, Ом.
    c_farad : float
        Ёмкость конденсатора, Ф.
    freq_hz : float
        Частота синусоидального источника, Гц.

    Returns
    -------
    RCResult
        Структура с рассчитанными электрическими и фазовыми параметрами цепи.
    """
    period_s = 1.0 / freq_hz
    omega_rad_s = 2.0 * math.pi * freq_hz

    e_rms_v = e_amp_v / math.sqrt(2.0)
    x_c_ohm = 1.0 / (omega_rad_s * c_farad)
    z_ohm = math.hypot(r_ohm, x_c_ohm)

    # Амплитуда тока I_m (dY) и действующее значение тока в конденсаторе I_d
    i_amp_a = e_amp_v / z_ohm
    i_rms_a = i_amp_a / math.sqrt(2.0)

    # Фаза тока (в RC-цепи ток опережает напряжение источника)
    phi_rad = math.atan2(x_c_ohm, r_ohm)
    phi_deg = math.degrees(phi_rad)

    # Временной сдвиг dX и расчёт фазы по формуле F_t = 360 * dX / T
    dx_s = (phi_deg / 360.0) * period_s
    f_t_deg = (360.0 * dx_s) / period_s

    u_r_rms_v = i_rms_a * r_ohm
    u_c_rms_v = i_rms_a * x_c_ohm
    u_r_amp_v = i_amp_a * r_ohm
    u_c_amp_v = i_amp_a * x_c_ohm
    power_w = (i_rms_a**2) * r_ohm
    cos_phi = r_ohm / z_ohm

    return RCResult(
        freq_hz=freq_hz,
        omega_rad_s=omega_rad_s,
        period_s=period_s,
        e_amp_v=e_amp_v,
        e_rms_v=e_rms_v,
        x_c_ohm=x_c_ohm,
        z_ohm=z_ohm,
        i_amp_a=i_amp_a,
        i_rms_a=i_rms_a,
        phi_rad=phi_rad,
        phi_deg=phi_deg,
        dx_s=dx_s,
        f_t_deg=f_t_deg,
        u_r_rms_v=u_r_rms_v,
        u_c_rms_v=u_c_rms_v,
        u_r_amp_v=u_r_amp_v,
        u_c_amp_v=u_c_amp_v,
        power_w=power_w,
        cos_phi=cos_phi,
    )


def plot_rc_analysis(res: RCResult, periods: float = 2.0) -> None:
    """Строит осциллограмму u(t) и i(t), напряжения на элементах и векторную диаграмму.

    Parameters
    ----------
    res : RCResult
        Результаты расчёта цепи.
    periods : float, optional
        Количество периодов на временной диаграмме u(t) и i(t).
    """
    t = np.linspace(0.0, periods * res.period_s, 2000)
    t_ms = t * 1000.0

    u_t = res.e_amp_v * np.sin(res.omega_rad_s * t)
    i_t_ma = (res.i_amp_a * np.sin(res.omega_rad_s * t + res.phi_rad)) * 1000.0
    u_r_t = res.u_r_amp_v * np.sin(res.omega_rad_s * t + res.phi_rad)
    u_c_t = res.u_c_amp_v * np.sin(res.omega_rad_s * t + res.phi_rad - math.pi / 2.0)

    # --- 1. Осциллограмма u(t) и i(t) ---
    fig1, ax1 = plt.subplots(figsize=(9.6, 5.0), dpi=150)
    color_u, color_i = "#1B4F72", "#B03A2E"

    line_u, = ax1.plot(t_ms, u_t, color=color_u, lw=2.2, label="u(t) — напряжение источника, В")
    ax1.set_xlabel("Время t, мс", fontweight="bold")
    ax1.set_ylabel("Напряжение u(t), В", color=color_u, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor=color_u)
    ax1.set_xlim(0.0, periods * res.period_s * 1000.0)
    ax1.set_ylim(-14.2, 14.2)
    ax1.axhline(0.0, color="#555555", lw=0.9)
    ax1.grid(True, linestyle="--", alpha=0.45)

    ax2 = ax1.twinx()
    line_i, = ax2.plot(
        t_ms, i_t_ma, color=color_i, lw=2.2, label="i(t) — ток в цепи (конденсаторе), мА"
    )
    ax2.set_ylabel("Ток i(t), мА", color=color_i, fontweight="bold")
    ax2.tick_params(axis="y", labelcolor=color_i)
    ax2.set_ylim(-121.8, 121.8)

    # Аннотация амплитуды тока I_m (dY)
    t_peak_i = (math.pi / 2.0 - res.phi_rad) / res.omega_rad_s * 1000.0
    ax2.annotate(
        "",
        xy=(t_peak_i, res.i_amp_a * 1000.0),
        xytext=(t_peak_i, 0.0),
        arrowprops={"arrowstyle": "<->", "color": color_i, "lw": 1.6},
    )
    ax2.text(
        t_peak_i + 0.6,
        res.i_amp_a * 500.0,
        f"Im(dY) = {res.i_amp_a * 1000:.2f} мА",
        color=color_i,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": color_i},
    )

    # Аннотация временного сдвига dX вблизи t = T
    t_zero_u = res.period_s * 1000.0
    t_zero_i = (res.period_s - res.dx_s) * 1000.0
    ax1.axvline(t_zero_i, color=color_i, ls=":", lw=1.2)
    ax1.axvline(t_zero_u, color=color_u, ls=":", lw=1.2)
    ax1.annotate(
        "",
        xy=(t_zero_u, 10.6),
        xytext=(t_zero_i, 10.6),
        arrowprops={"arrowstyle": "<->", "color": "#1E8449", "lw": 1.8},
    )
    ax1.text(
        (t_zero_i + t_zero_u) / 2.0 - 0.3,
        12.1,
        f"dX = {res.dx_s * 1000:.2f} мс (φ = {res.f_t_deg:.2f}°)",
        color="#1E8449",
        ha="center",
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#1E8449"},
    )

    # Аннотация периода T
    ax1.annotate(
        "",
        xy=(res.period_s * 1000.0, -12.3),
        xytext=(0.0, -12.3),
        arrowprops={"arrowstyle": "<->", "color": "#34495E", "lw": 1.5},
    )
    ax1.text(
        res.period_s * 500.0,
        -13.4,
        f"Период T = {res.period_s * 1000:.1f} мс (f = {res.freq_hz:.0f} Гц)",
        color="#34495E",
        ha="center",
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#34495E"},
    )

    ax1.legend([line_u, line_i], [line_u.get_label(), line_i.get_label()], loc="upper right")
    ax1.set_title(
        f"Временные диаграммы u(t) и i(t) при Em = {res.e_amp_v:.0f} В, f = {res.freq_hz:.0f} Гц",
        fontweight="bold",
    )
    fig1.tight_layout()

    # --- 2. Напряжения на элементах и векторная диаграмма ---
    fig2, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(10.0, 4.4), dpi=150, gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    mask = t_ms <= 1.5 * res.period_s * 1000.0
    ax_l.plot(t_ms[mask], u_t[mask], color=color_u, lw=2.0, label="u(t) (источник)")
    ax_l.plot(t_ms[mask], u_r_t[mask], color="#D35400", lw=1.8, ls="--", label="u_R(t) (резистор)")
    ax_l.plot(t_ms[mask], u_c_t[mask], color="#1E8449", lw=1.8, ls="-.", label="u_C(t) (конденсатор)")
    ax_l.axhline(0.0, color="#555555", lw=0.8)
    ax_l.grid(True, linestyle="--", alpha=0.45)
    ax_l.set_xlim(0.0, 1.5 * res.period_s * 1000.0)
    ax_l.set_ylim(-11.5, 13.0)
    ax_l.set_xlabel("Время t, мс", fontweight="bold")
    ax_l.set_ylabel("Напряжение, В", fontweight="bold")
    ax_l.set_title("Мгновенные напряжения в цепи", fontweight="bold")
    ax_l.legend(loc="upper right")

    ax_r.axhline(0.0, color="#888888", lw=0.8, ls="--")
    ax_r.axvline(0.0, color="#888888", lw=0.8, ls="--")

    def draw_vector(
        x0: float, y0: float, dx: float, dy: float, color: str, label: str, offset: tuple[float, float]
    ) -> None:
        ax_r.annotate(
            "",
            xy=(x0 + dx, y0 + dy),
            xytext=(x0, y0),
            arrowprops={"arrowstyle": "-|>,head_width=0.35,head_length=0.6", "color": color, "lw": 2.2},
        )
        ax_r.text(x0 + dx + offset[0], y0 + dy + offset[1], label, color=color, fontweight="bold")

    draw_vector(0.0, 0.0, 3.8, 0.0, color_i, "I", (-0.3, 0.45))
    draw_vector(0.0, 0.0, res.u_r_rms_v, 0.0, "#D35400", f"U_R ({res.u_r_rms_v:.2f} В)", (-1.3, 0.45))
    draw_vector(res.u_r_rms_v, 0.0, 0.0, -res.u_c_rms_v, "#1E8449", f"U_C ({res.u_c_rms_v:.2f} В)", (0.25, 1.5))
    draw_vector(0.0, 0.0, res.u_r_rms_v, -res.u_c_rms_v, color_u, f"E ({res.e_rms_v:.2f} В)", (-2.3, -0.75))

    arc = np.linspace(-res.phi_rad, 0.0, 60)
    ax_r.plot(1.9 * np.cos(arc), 1.9 * np.sin(arc), color="#34495E", lw=1.4)
    ax_r.text(2.15, -0.7, f"φ = {res.phi_deg:.2f}°", color="#34495E", fontweight="bold")

    ax_r.set_xlim(-0.8, 9.2)
    ax_r.set_ylim(-5.0, 1.9)
    ax_r.set_aspect("equal", adjustable="box")
    ax_r.set_xlabel("Re (В)", fontweight="bold")
    ax_r.set_ylabel("Im (В)", fontweight="bold")
    ax_r.set_title("Векторная диаграмма (действ. значения)", fontweight="bold")
    ax_r.grid(True, linestyle="--", alpha=0.35)

    fig2.tight_layout()
    plt.show()


def main() -> None:
    """Точка входа: выполняет расчёт, печатает результаты и строит графики."""
    res = solve_rc_circuit(e_amp_v=10.0, r_ohm=100.0, c_farad=53e-6, freq_hz=50.0)

    print(f"Частота f         = {res.freq_hz:.1f} Гц (ω = {res.omega_rad_s:.2f} рад/с)")
    print(f"Период T          = {res.period_s * 1000:.2f} мс")
    print(f"ЭДС: Em / E       = {res.e_amp_v:.2f} В / {res.e_rms_v:.2f} В")
    print(f"Реактивн. сопр. Xc = {res.x_c_ohm:.2f} Ом")
    print(f"Полное сопр. Z    = {res.z_ohm:.2f} Ом")
    print(f"Амплитуда Im (dY) = {res.i_amp_a * 1000:.2f} мА ({res.i_amp_a:.5f} А)")
    print(f"Действ. ток Id    = {res.i_rms_a * 1000:.2f} мА ({res.i_rms_a:.5f} А)")
    print(f"Сдвиг dX          = {res.dx_s * 1000:.3f} мс")
    print(f"Фаза тока Ft (φ)  = +{res.f_t_deg:.2f}° ({res.phi_rad:.4f} рад)")
    print(f"U_R = {res.u_r_rms_v:.2f} В, U_C = {res.u_c_rms_v:.2f} В")
    print(f"Активная мощн. P  = {res.power_w:.3f} Вт, cos(φ) = {res.cos_phi:.3f}")

    plot_rc_analysis(res)


if __name__ == "__main__":
    main()