from __future__ import annotations

import cmath
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class CircuitParams:
    """Параметры электрической цепи переменного тока."""

    r1: float = 30.0
    l1: float = 127e-3
    r2: float = 20.0
    l2: float = 63.5e-3
    r3: float = 40.0
    x3: float = 40.0
    r4: float = 50.0
    u_m: float = 536.0
    omega: float = 314.0
    phi_u_deg: float = -90.0


def calc_capacitance(omega: float, x_c: float) -> float:
    """Вычисляет ёмкость конденсатора (в Фарадах) по его ёмкостному сопротивлению.

    Parameters
    ----------
    omega : float
        Угловая частота сети, рад/с.
    x_c : float
        Модуль ёмкостного сопротивления, Ом.

    Returns
    -------
    float
        Ёмкость конденсатора C, Ф.
    """
    return 1.0 / (omega * x_c)


def solve_circuit(params: CircuitParams) -> tuple[dict[str, complex], float]:
    """Рассчитывает комплексные сопротивления, токи ветвей и ёмкость конденсатора C3.

    Parameters
    ----------
    params : CircuitParams
        Исходные параметры элементов цепи и источника напряжения.

    Returns
    -------
    tuple[dict[str, complex], float]
        Кортеж из словаря комплексных величин цепи и расчётной ёмкости C3 (в Фарадах).
    """
    x1 = params.omega * params.l1
    x2 = params.omega * params.l2
    c3 = calc_capacitance(params.omega, params.x3)

    z1 = complex(params.r1, x1)
    z2 = complex(params.r2, x2)
    z3 = complex(params.r3, -params.x3)
    z4 = complex(params.r4, 0.0)

    z12 = (z1 * z2) / (z1 + z2)
    z_e = (z3 * (z12 + z4)) / (z3 + z12 + z4)

    u_rms = params.u_m / np.sqrt(2.0)
    u_complex = cmath.rect(u_rms, np.deg2rad(params.phi_u_deg))

    i_in = u_complex / z_e
    i3 = i_in * (z12 + z4) / (z3 + z12 + z4)
    i4 = i_in - i3
    i1 = i4 * z2 / (z1 + z2)
    i2 = i4 * z1 / (z1 + z2)

    results = {
        "Z1": z1,
        "Z2": z2,
        "Z3": z3,
        "Z4": z4,
        "Z12": z12,
        "Ze": z_e,
        "U": u_complex,
        "I_bx": i_in,
        "I1": i1,
        "I2": i2,
        "I3": i3,
        "I4": i4,
    }
    return results, c3


def print_results(results: dict[str, complex], c3: float) -> None:
    """Выводит расчётную ёмкость C3, сопротивления, токи ветвей и баланс токов."""
    print("=== Параметр конденсатора ===")
    print(f"C3 = {c3:.6e} Ф ({c3 * 1e6:.3f} мкФ)")

    print("\n=== Эквивалентное сопротивление и входное напряжение ===")
    for key in ("Z3", "Z12", "Ze", "U"):
        val = results[key]
        phase_deg = np.rad2deg(cmath.phase(val))
        print(
            f"{key:>4} = {val.real:8.3f} {val.imag:+8.3f}j  "
            f"(|{key}| = {abs(val):.3f}, arg = {phase_deg:+.2f}°)"
        )

    print("\n=== Действующие токи ветвей (А) ===")
    for key in ("I_bx", "I1", "I2", "I3", "I4"):
        val = results[key]
        amp = abs(val) * np.sqrt(2.0)
        phase_deg = np.rad2deg(cmath.phase(val))
        print(
            f"{key:>4} = {val.real:8.3f} {val.imag:+8.3f}j  "
            f"(I = {abs(val):.3f} А, I_m = {amp:.3f} А, ψ = {phase_deg:+.2f}°)"
        )

    balance_node_1 = results["I1"] + results["I2"] - results["I4"]
    balance_node_2 = results["I3"] + results["I4"] - results["I_bx"]

    print("\n=== Баланс токов в узлах ===")
    print(f"I1 + I2 - I4   = {abs(balance_node_1):.2e} А")
    print(f"I3 + I4 - I_bx = {abs(balance_node_2):.2e} А")


def plot_input_waveforms(
    params: CircuitParams,
    i_in: complex,
    periods: int = 2,
) -> None:
    """Строит временные зависимости входного напряжения u(t) и тока i_вх(t)."""
    period = 2.0 * np.pi / params.omega
    t = np.linspace(0.0, periods * period, 1200)
    t_ms = t * 1e3

    u_t = params.u_m * np.sin(params.omega * t + np.deg2rad(params.phi_u_deg))
    i_t = abs(i_in) * np.sqrt(2.0) * np.sin(params.omega * t + cmath.phase(i_in))

    fig, ax_u = plt.subplots(figsize=(8.2, 4.2))
    color_u, color_i = "#1B4F72", "#1E8449"

    line_u = ax_u.plot(t_ms, u_t, color=color_u, lw=2.2, label="u(t), В")
    ax_u.set_xlabel("Время t, мс", fontsize=10.5, fontweight="bold")
    ax_u.set_ylabel("Напряжение u(t), В", color=color_u, fontsize=10.5, fontweight="bold")
    ax_u.tick_params(axis="y", labelcolor=color_u)
    ax_u.set_xlim(0.0, periods * period * 1e3)
    ax_u.set_ylim(-600.0, 620.0)
    ax_u.axhline(0.0, color="#555555", lw=0.8)
    ax_u.grid(True, linestyle="--", alpha=0.5)

    ax_i = ax_u.twinx()
    line_i = ax_i.plot(t_ms, i_t, color=color_i, lw=2.2, label="i_вх(t), А")
    ax_i.set_ylabel("Входной ток i_вх(t), А", color=color_i, fontsize=10.5, fontweight="bold")
    ax_i.tick_params(axis="y", labelcolor=color_i)
    ax_i.set_ylim(-18.0, 18.6)

    lines = line_u + line_i
    labels = [line.get_label() for line in lines]
    ax_u.legend(lines, labels, loc="upper right", frameon=True, facecolor="white", framealpha=0.95)
    ax_u.set_title(
        "Временные зависимости входного напряжения u(t) и входного тока i_вх(t)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
        color="#1B365D",
    )
    fig.tight_layout()
    plt.show()


def plot_branch_currents(
    params: CircuitParams,
    results: dict[str, complex],
    periods: int = 2,
) -> None:
    """Строит совмещённый график временных зависимостей токов во всех ветвях цепи."""
    period = 2.0 * np.pi / params.omega
    t = np.linspace(0.0, periods * period, 1200)
    t_ms = t * 1e3

    # Конфигурация кривых: (ключ, имя в легенде, цвет, толщина, стиль линии)
    curves = [
        ("I_bx", "i_вх(t)", "#1B365D", 2.4, "-"),
        ("I3", "i₃(t)  ", "#1E8449", 2.0, "--"),
        ("I4", "i₄(t)  ", "#C0392B", 1.9, "-"),
        ("I2", "i₂(t)  ", "#D68910", 1.8, "-"),
        ("I1", "i₁(t)  ", "#7D3C98", 1.8, "-."),
    ]

    fig, ax = plt.subplots(figsize=(8.2, 4.7))

    for key, name, color, lw, ls in curves:
        val = results[key]
        amp = abs(val) * np.sqrt(2.0)
        phase_rad = cmath.phase(val)
        phase_deg = np.rad2deg(phase_rad)
        i_t = amp * np.sin(params.omega * t + phase_rad)

        amp_str = f"{amp:.2f}".replace(".", ",")
        phase_str = f"{phase_deg:.2f}".replace(".", ",").replace("-", "−")
        label = f"{name}  (Iₘ = {amp_str} А, ψ = {phase_str}°)"
        ax.plot(t_ms, i_t, color=color, lw=lw, linestyle=ls, label=label)

    ax.set_xlabel("Время t, мс", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Ток i(t), А", fontsize=10.5, fontweight="bold")
    ax.set_xlim(0.0, periods * period * 1e3)
    ax.set_ylim(-17.2, 17.2)
    ax.axhline(0.0, color="#555555", lw=0.8)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=8.8,
    )
    ax.set_title(
        "Временные зависимости токов во всех ветвях электрической цепи",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
        color="#1B365D",
    )
    fig.tight_layout()
    plt.show()


def main() -> None:
    params = CircuitParams()
    results, c3 = solve_circuit(params)
    print_results(results, c3)
    plot_input_waveforms(params, results["I_bx"], periods=2)
    plot_branch_currents(params, results, periods=2)


if __name__ == "__main__":
    main()