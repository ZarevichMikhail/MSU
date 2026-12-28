"""Анализ устойчивости и синтез каскадной САУ канала X БПЛА методом РЧХ.

Скрипт объединяет расчёты для Глав 3 и 4 курсовой работы: анализирует исходную
систему без регуляторов и выполняет последовательный параметрический синтез
каскадного регулятора (внутренний ПИД-регулятор скорости ``xVelPID`` и внешний
П-регулятор положения ``xPosP``) методом расширенных частотных характеристик
Е. Г. Дудникова с сопоставлением против методов Циглера–Никольса, проверкой
подавления возмущения, сверкой методом Акульшина и анализом грубости ±10%.

Входные данные:
    Физические параметры линеаризованной модели БПЛА (``DroneXParams``) и
    параметры синтеза методом РЧХ (степени колебательности ``m``, сечение ``K2``).
Выходные данные:
    Графики ЛРЗ, переходных характеристик, ЛАЧХ/ЛФЧХ, реакции на возмущение,
    сверки по Акульшину и проверки грубости в PNG с префиксом «РЧХ», а также
    подробный отчёт по этапам в stdout.

Зависимости:
    numpy, matplotlib, control, локальный модуль efr_pid_tuner.py
    (установка: pip install numpy matplotlib control).

Запуск:
    python course_work_pid_tuning_efr.py
"""

from dataclasses import dataclass, replace
from pathlib import Path

import control as ct
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from efr_pid_tuner import (
    EfrControllerGains,
    EqualDampingCurve,
    plot_lrz,
    step_response_akulshin,
    tune_p_efr,
    tune_pid_efr,
)


@dataclass(frozen=True)
class DroneXParams:
    """Параметры линеаризованной модели горизонтального канала X БПЛА.

    Attributes
    ----------
    k_sbus : float
        Масштабный коэффициент преобразователя SBUS, ед. SBUS.
    t_comm_sec : float
        Постоянная времени командного канала SBUS (50 Гц), с.
    k_bf_rad_per_unit : float
        Коэффициент передачи Betaflight (Angle mode), рад/ед. SBUS.
    t_pitch_sec : float
        Эквивалентная постоянная времени контура тангажа и ВМГ, с.
    mass_kg : float
        Полная взлётная масса квадрокоптера, кг.
    drag_n_s_per_m : float
        Линеаризованный коэффициент аэродинамического сопротивления, Н*с/м.
    k_cam : float
        Коэффициент передачи откалиброванной системы зрения, м/м.
    t_cam_sec : float
        Суммарная постоянная времени СТЗ и фильтра Калмана, с.
    t_lpf_sec : float
        Эквивалентная постоянная времени ФНЧ скорости (Баттерворт 5-го пор.), с.
    gravity_mps2 : float
        Ускорение свободного падения, м/с^2.
    """

    k_sbus: float = 811.0
    t_comm_sec: float = 0.02
    k_bf_rad_per_unit: float = 6.165e-4
    t_pitch_sec: float = 0.12
    mass_kg: float = 0.075
    drag_n_s_per_m: float = 0.075
    k_cam: float = 1.0
    t_cam_sec: float = 0.05
    t_lpf_sec: float = 0.02
    gravity_mps2: float = 9.81

    @property
    def t_x_sec(self) -> float:
        """Постоянная времени поступательного движения по оси X, с."""
        return self.mass_kg / self.drag_n_s_per_m

    @property
    def k_x_mps_per_rad(self) -> float:
        """Статический коэффициент передачи скорости по углу тангажа, м/(с*рад)."""
        return self.mass_kg * self.gravity_mps2 / self.drag_n_s_per_m


@dataclass(frozen=True)
class PidGains:
    """Коэффициенты параллельного ПИД-регулятора вида Kp + Ki/s + Kd*s.

    Attributes
    ----------
    kp : float
        Пропорциональный коэффициент.
    ki : float, default=0.0
        Интегральный коэффициент.
    kd : float, default=0.0
        Дифференциальный коэффициент.
    """

    kp: float
    ki: float = 0.0
    kd: float = 0.0


@dataclass(frozen=True)
class CascadePidGains:
    """Пара коэффициентов для вложенного каскада (скорость внутри положения).

    Attributes
    ----------
    vel : PidGains
        Настройки внутреннего регулятора скорости (``xVelPID``).
    pos : PidGains
        Настройки внешнего регулятора положения (``xPosPID``).
    """

    vel: PidGains
    pos: PidGains


def efr_to_pid_gains(efr: EfrControllerGains, decimals: int = 3) -> PidGains:
    """Преобразует результат расчёта РЧХ в структуру ``PidGains``.

    Parameters
    ----------
    efr : EfrControllerGains
        Рассчитанные методом РЧХ настройки регулятора.
    decimals : int, default=3
        Количество знаков после запятой для округления коэффициентов.

    Returns
    -------
    PidGains
        Округлённые коэффициенты параллельного ПИД-регулятора.
    """
    return PidGains(
        kp=round(efr.kp, decimals),
        ki=round(efr.ki, decimals),
        kd=round(efr.kd, decimals),
    )


def build_uncompensated_models(params: DroneXParams) -> dict[str, ct.TransferFunction]:
    """Формирует разомкнутые и замкнутые ПФ исходной системы без регуляторов.

    Parameters
    ----------
    params : DroneXParams
        Физические параметры неизменяемой части и измерительного тракта.

    Returns
    -------
    dict[str, ct.TransferFunction]
        Словарь с передаточными функциями:
        - ``W_open_v`` — разомкнутый контур скорости без регулятора;
        - ``W_closed_v`` — замкнутый контур по истинной скорости ``v_x`` (без ПИД);
        - ``W_open_x_direct`` — разомкнутый контур положения (объект + СТЗ);
        - ``W_closed_x_direct`` — прямое замыкание по координате ``x`` (без ПИД);
        - ``W_open_x_cascade`` — разомкнутый внешний контур при замкнутой скорости;
        - ``W_closed_x_cascade`` — каскадное замыкание без регуляторов (единичные ОС).
    """
    w_pm = ct.tf([params.k_sbus], [params.t_comm_sec, 1.0])
    w_pk = ct.tf([params.k_bf_rad_per_unit], [params.t_pitch_sec, 1.0])
    w_v = ct.tf([params.k_x_mps_per_rad], [params.t_x_sec, 1.0])
    w_int = ct.tf([1.0], [1.0, 0.0])
    w_cam = ct.tf([params.k_cam], [params.t_cam_sec, 1.0])
    w_lpf = ct.tf([1.0], [params.t_lpf_sec, 1.0])

    w_ob_v = w_pm * w_pk * w_v
    w_fb_v = w_cam * w_lpf
    w_open_v = w_ob_v * w_fb_v
    w_closed_v = ct.feedback(w_ob_v, w_fb_v)

    w_ob_x = w_ob_v * w_int
    w_open_x_direct = w_ob_x * w_cam
    w_closed_x_direct = ct.feedback(w_ob_x, w_cam)

    # При каскадном замыкании без ПИД (оба регулятора = 1) внутренний контур
    # скорости работает как местная отрицательная обратная связь по скорости.
    w_open_x_cascade = w_closed_v * w_int * w_cam
    w_closed_x_cascade = ct.feedback(w_closed_v * w_int, w_cam)

    return {
        "W_open_v": w_open_v,
        "W_closed_v": w_closed_v,
        "W_open_x_direct": w_open_x_direct,
        "W_closed_x_direct": w_closed_x_direct,
        "W_open_x_cascade": w_open_x_cascade,
        "W_closed_x_cascade": w_closed_x_cascade,
    }


def compute_stability_margins(w_open: ct.TransferFunction) -> dict[str, float]:
    """Вычисляет частотные запасы устойчивости разомкнутой системы.

    Parameters
    ----------
    w_open : ct.TransferFunction
        Передаточная функция разомкнутого контура.

    Returns
    -------
    dict[str, float]
        Словарь со значениями ``gm_linear`` (линейный запас / K_кр), ``gm_db`` (дБ),
        ``pm_deg`` (запас по фазе, град.), ``wcg_rad_per_s`` (критическая частота,
        рад/с) и ``wcp_rad_per_s`` (частота среза, рад/с).
    """
    gm, pm_deg, wcg_rad_per_s, wcp_rad_per_s = ct.margin(w_open)
    gm_db = float(20.0 * np.log10(gm)) if np.isfinite(gm) and gm > 0.0 else float("inf")
    return {
        "gm_linear": float(gm),
        "gm_db": gm_db,
        "pm_deg": float(pm_deg),
        "wcg_rad_per_s": float(wcg_rad_per_s),
        "wcp_rad_per_s": float(wcp_rad_per_s),
    }


def build_pid_tf(gains: PidGains) -> ct.TransferFunction:
    """Строит передаточную функцию параллельного ПИД-регулятора.

    Parameters
    ----------
    gains : PidGains
        Коэффициенты регулятора ``(kp, ki, kd)``.

    Returns
    -------
    ct.TransferFunction
        Передаточная функция регулятора без фиктивного сокращения полюса в нуле.
    """
    if gains.ki == 0.0:
        num = [gains.kd, gains.kp] if gains.kd != 0.0 else [gains.kp]
        return ct.tf(num, [1.0])
    return ct.tf([gains.kd, gains.kp, gains.ki], [1.0, 0.0])


def build_cascade_models(
    params: DroneXParams,
    gains: CascadePidGains,
    derivative_on_measurement: bool = False,
) -> dict[str, ct.TransferFunction]:
    """Собирает ПФ каскадной САУ по заданию и по внешнему возмущению F_в.

    Parameters
    ----------
    params : DroneXParams
        Физические параметры неизменяемой части и измерительного тракта.
    gains : CascadePidGains
        Коэффициенты внутреннего (``vel``) и внешнего (``pos``) ПИД-регуляторов.
    derivative_on_measurement : bool, default=False
        Если ``True``, дифференциальная часть внутреннего регулятора переносится
        в цепь обратной связи (имитация поведения блока PID в среде ORPHYS).

    Returns
    -------
    dict[str, ct.TransferFunction]
        Словарь с передаточными функциями:
        - ``W_open_v`` — разомкнутый внутренний контур скорости;
        - ``W_closed_v`` — замкнутый внутренний контур по истинной скорости;
        - ``W_open_x`` — разомкнутый внешний каскадный контур положения;
        - ``W_closed_x`` — замкнутая САУ по истинной координате ``x``;
        - ``W_dist_x`` — канал возмущения от силы ``F_в`` (Н) к координате ``x`` (м).
    """
    w_pm = ct.tf([params.k_sbus], [params.t_comm_sec, 1.0])
    w_pk = ct.tf([params.k_bf_rad_per_unit], [params.t_pitch_sec, 1.0])
    w_v = ct.tf([params.k_x_mps_per_rad], [params.t_x_sec, 1.0])
    w_int = ct.tf([1.0], [1.0, 0.0])
    w_cam = ct.tf([params.k_cam], [params.t_cam_sec, 1.0])
    w_lpf = ct.tf([1.0], [params.t_lpf_sec, 1.0])

    w_ob_v = w_pm * w_pk * w_v
    w_fb_v = w_cam * w_lpf
    # Формируем s * W_fb_v напрямую как строго правильную дробь для канала возмущения
    w_s_fb_v = ct.tf([params.k_cam, 0.0], [params.t_cam_sec, 1.0]) * w_lpf

    w_pid_v = build_pid_tf(gains.vel)
    w_pid_x = build_pid_tf(gains.pos)
    w_open_v = w_pid_v * w_ob_v * w_fb_v

    if derivative_on_measurement and gains.vel.kd != 0.0:
        w_pi_v = build_pid_tf(PidGains(kp=gains.vel.kp, ki=gains.vel.ki, kd=0.0))
        w_d_fb_v = ct.tf([gains.vel.kd * params.k_cam, 0.0], [params.t_cam_sec, 1.0]) * w_lpf
        w_ob_v_damped = ct.feedback(w_ob_v, w_d_fb_v)
        w_closed_v = ct.feedback(w_pi_v * w_ob_v_damped, w_fb_v)
        h_fb_dist = w_pm * w_pk * (w_pid_v * w_s_fb_v + w_pi_v * w_pid_x * w_cam)
    else:
        w_closed_v = ct.feedback(w_pid_v * w_ob_v, w_fb_v)
        h_fb_dist = w_pm * w_pk * w_pid_v * (w_s_fb_v + w_pid_x * w_cam)

    w_open_x = w_pid_x * w_closed_v * w_int * w_cam
    w_closed_x = ct.feedback(w_pid_x * w_closed_v * w_int, w_cam)

    # Внешняя сила F_в эквивалентна возмущению угла тангажа F_в / (m * g) на входе W_v
    w_dist_x = (1.0 / (params.mass_kg * params.gravity_mps2)) * ct.feedback(
        w_v * w_int,
        h_fb_dist,
    )

    return {
        "W_open_v": w_open_v,
        "W_closed_v": w_closed_v,
        "W_open_x": w_open_x,
        "W_closed_x": w_closed_x,
        "W_dist_x": w_dist_x,
    }


def ziegler_nichols_ultimate_gain(
    w_open: ct.TransferFunction,
    controller_type: str = "PID",
    kp_factor_pid: float = 0.6,
) -> tuple[PidGains, float, float]:
    """Рассчитывает коэффициенты регулятора по границе устойчивости (Циглер–Никольс).

    Parameters
    ----------
    w_open : ct.TransferFunction
        Разомкнутая передаточная функция объекта (без регулятора).
    controller_type : str, default="PID"
        Тип регулятора: ``"P"``, ``"PI"`` или ``"PID"``.
    kp_factor_pid : float, default=0.6
        Множитель для ``Kp`` ПИД-регулятора (0.6 по классике и табл. 5.5 методички;
        при необходимости можно передать 0.5 по табл. 5.3).

    Returns
    -------
    tuple[PidGains, float, float]
        Кортеж ``(gains, k_cr, t_cr_sec)`` — коэффициенты регулятора, критический
        коэффициент усиления и период критических колебаний (с).
    """
    gm, _, wcg, _ = ct.margin(w_open)
    k_cr = float(gm)
    w_cr = float(wcg)
    if not (np.isfinite(k_cr) and np.isfinite(w_cr) and w_cr > 0.0):
        raise ValueError("Не удалось определить границу устойчивости (K_кр, ω_кр).")

    t_cr_sec = float(2.0 * np.pi / w_cr)
    mode = controller_type.upper()

    if mode == "P":
        gains = PidGains(kp=0.5 * k_cr)
    elif mode == "PI":
        gains = PidGains(kp=0.45 * k_cr, ki=0.54 * k_cr / t_cr_sec)
    elif mode == "PID":
        gains = PidGains(
            kp=kp_factor_pid * k_cr,
            ki=1.2 * k_cr / t_cr_sec,
            kd=0.075 * k_cr * t_cr_sec,
        )
    else:
        raise ValueError(f"Неизвестный тип регулятора: {controller_type}")

    return gains, k_cr, t_cr_sec


def ziegler_nichols_reaction_curve(
    w_open: ct.TransferFunction,
    t_sec: NDArray[np.float64],
    controller_type: str = "PID",
) -> tuple[PidGains, float, float, float]:
    """Рассчитывает коэффициенты ПИД по кривой разгона разомкнутого объекта.

    Parameters
    ----------
    w_open : ct.TransferFunction
        Разомкнутая передаточная функция статического объекта (без интегратора).
    t_sec : NDArray[np.float64]
        Вектор времени (с) формы ``(M,)``, ``dtype=float64`` для снятия кривой разгона.
    controller_type : str, default="PID"
        Тип регулятора: ``"P"``, ``"PI"`` или ``"PID"``.

    Returns
    -------
    tuple[PidGains, float, float, float]
        Кортеж ``(gains, k_gain, t_const_sec, tau_sec)`` — коэффициенты регулятора и
        параметры аппроксимации ``k * exp(-tau * s) / (T * s + 1)``.
    """
    t_out, y_out = ct.step_response(w_open, T=t_sec)
    k_gain = float(y_out[-1])

    # Касательная в точке перегиба (максимум производной) задаёт tau и T
    dy_dt = np.gradient(y_out, t_out)
    inf_idx = int(np.argmax(dy_dt))
    max_slope = float(dy_dt[inf_idx])

    t_inf = float(t_out[inf_idx])
    y_inf = float(y_out[inf_idx])
    tau_sec = max(1e-4, t_inf - y_inf / max_slope)
    t_const_sec = k_gain / max_slope

    mode = controller_type.upper()
    if mode == "P":
        gains = PidGains(kp=t_const_sec / (k_gain * tau_sec))
    elif mode == "PI":
        gains = PidGains(
            kp=0.9 * t_const_sec / (k_gain * tau_sec),
            ki=0.3 * t_const_sec / (k_gain * tau_sec**2),
        )
    elif mode == "PID":
        gains = PidGains(
            kp=1.2 * t_const_sec / (k_gain * tau_sec),
            ki=0.6 * t_const_sec / (k_gain * tau_sec**2),
            kd=0.6 * t_const_sec / k_gain,
        )
    else:
        raise ValueError(f"Неизвестный тип регулятора: {controller_type}")

    return gains, k_gain, t_const_sec, tau_sec


def synthesize_velocity_efr(
    w_open_v: ct.TransferFunction,
    m_vel: float = 0.70,
    kd_vel: float = 0.10,
    right_shift_fraction: float = 0.55,
    kd_family: NDArray[np.float64] | None = None,
) -> tuple[PidGains, EfrControllerGains, list[EqualDampingCurve]]:
    """Рассчитывает внутренний ПИД-регулятор скорости и семейство ЛРЗ методом РЧХ.

    Parameters
    ----------
    w_open_v : ct.TransferFunction
        Разомкнутая передаточная функция контура скорости без регулятора.
    m_vel : float, default=0.70
        Заданная степень колебательности внутреннего контура скорости.
    kd_vel : float, default=0.10
        Выбранное значение дифференциального коэффициента ``K2``.
    right_shift_fraction : float, default=0.55
        Доля от ``K0_max`` на правой ветви ЛРЗ для повышения быстродействия и запаса
        грубости.
    kd_family : NDArray[np.float64] | None, default=None
        Набор значений ``K2`` формы ``(K,)``, ``dtype=float64`` для семейства ЛРЗ.

    Returns
    -------
    tuple[PidGains, EfrControllerGains, list[EqualDampingCurve]]
        Округлённые коэффициенты ``xVelPID``, полный результат расчёта РЧХ и
        семейство кривых ЛРЗ.
    """
    omega_grid = np.logspace(-3, 2.5, 4000, dtype=np.float64)
    k2_values = (
        np.array([0.05, 0.08, 0.10, 0.12], dtype=np.float64)
        if kd_family is None
        else np.asarray(kd_family, dtype=np.float64)
    )

    lrz_family: list[EqualDampingCurve] = []
    for k2_val in k2_values:
        _, curve, _ = tune_pid_efr(
            w_plant=w_open_v,
            m=m_vel,
            kd=float(k2_val),
            right_shift_fraction=right_shift_fraction,
            omega_rad_per_s=omega_grid,
        )
        lrz_family.append(curve)

    efr_vel_raw, _, _ = tune_pid_efr(
        w_plant=w_open_v,
        m=m_vel,
        kd=kd_vel,
        right_shift_fraction=right_shift_fraction,
        omega_rad_per_s=omega_grid,
    )
    return efr_to_pid_gains(efr_vel_raw, decimals=3), efr_vel_raw, lrz_family


def synthesize_position_efr(
    w_equiv_x: ct.TransferFunction,
    m_pos: float = 0.50,
) -> tuple[PidGains, EfrControllerGains]:
    """Рассчитывает внешний П-регулятор положения методом РЧХ по формуле (41).

    Parameters
    ----------
    w_equiv_x : ct.TransferFunction
        Передаточная функция эквивалентного разомкнутого объекта по положению ``X``
        при замкнутом внутреннем контуре скорости.
    m_pos : float, default=0.50
        Заданная степень колебательности внешнего контура (должна быть ниже ``m_vel``
        для выполнения условия критерия Найквиста для РЧХ).

    Returns
    -------
    tuple[PidGains, EfrControllerGains]
        Округлённые коэффициенты ``xPosP`` и полный результат расчёта РЧХ.
    """
    omega_grid = np.logspace(-3, 2.5, 10000, dtype=np.float64)
    efr_pos_raw = tune_p_efr(
        w_plant=w_equiv_x,
        m=m_pos,
        omega_rad_per_s=omega_grid,
    )
    return efr_to_pid_gains(efr_pos_raw, decimals=3), efr_pos_raw


def plot_bode_characteristics(
    w_open: ct.TransferFunction,
    title: str,
    omega_rad_per_s: NDArray[np.float64],
    save_path: Path | None = None,
) -> dict[str, float]:
    """Строит ЛАЧХ и ЛФЧХ разомкнутой системы без регуляторов.

    Parameters
    ----------
    w_open : ct.TransferFunction
        Передаточная функция разомкнутого контура.
    title : str
        Заголовок фигуры.
    omega_rad_per_s : NDArray[np.float64]
        Сетка угловых частот (рад/с) формы ``(N,)``, ``dtype=float64``.
    save_path : Path | None, default=None
        Путь для сохранения PNG-файла; если ``None``, файл не сохраняется.

    Returns
    -------
    dict[str, float]
        Вычисленные запасы устойчивости.
    """
    resp = ct.frequency_response(w_open, omega_rad_per_s)
    mag = np.asarray(resp.magnitude, dtype=np.float64).squeeze()
    phase_rad = np.asarray(resp.phase, dtype=np.float64).squeeze()
    om = np.asarray(resp.omega, dtype=np.float64)

    mag_db = 20.0 * np.log10(np.maximum(mag, 1e-12))
    phase_deg = np.degrees(np.unwrap(phase_rad))
    margins = compute_stability_margins(w_open)

    fig, (ax_mag, ax_phase) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    fig.suptitle(title, fontsize=13)

    ax_mag.semilogx(om, mag_db, color="tab:blue", linewidth=2.2, label="ЛАЧХ L(ω)")
    ax_mag.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    if np.isfinite(margins["wcp_rad_per_s"]):
        ax_mag.axvline(
            margins["wcp_rad_per_s"],
            color="tab:green",
            linestyle=":",
            linewidth=1.4,
            label=f"ω_ср = {margins['wcp_rad_per_s']:.3f} рад/с",
        )
    ax_mag.set_ylabel("Амплитуда L(ω), дБ")
    ax_mag.grid(True, which="both", linestyle="--", alpha=0.6)
    ax_mag.legend(loc="best")

    ax_phase.semilogx(om, phase_deg, color="tab:orange", linewidth=2.2, label="ЛФЧХ φ(ω)")
    ax_phase.axhline(-180.0, color="red", linestyle="--", linewidth=1.2, label="−180°")
    if np.isfinite(margins["wcg_rad_per_s"]):
        ax_phase.axvline(
            margins["wcg_rad_per_s"],
            color="red",
            linestyle=":",
            linewidth=1.4,
            label=f"ω_кр = {margins['wcg_rad_per_s']:.3f} рад/с",
        )

    y_low = int(np.floor(np.min(phase_deg) / 45.0) * 45)
    y_high = int(np.ceil(np.max(phase_deg) / 45.0) * 45)
    ax_phase.set_yticks(np.arange(y_low, y_high + 1, 45))
    ax_phase.set_xlabel("Частота ω, рад/с")
    ax_phase.set_ylabel("Фаза φ(ω), град")
    ax_phase.grid(True, which="both", linestyle="--", alpha=0.6)
    ax_phase.legend(loc="best")

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    return margins


def plot_step_characteristic(
    w_closed: ct.TransferFunction,
    title: str,
    t_sec: NDArray[np.float64],
    ylabel: str,
    target_settling_sec: float | None = None,
    target_overshoot_pct: float | None = None,
    tolerance: float = 0.05,
    save_path: Path | None = None,
) -> dict[str, float]:
    """Строит переходную характеристику замкнутой системы и оценивает качество.

    Parameters
    ----------
    w_closed : ct.TransferFunction
        Передаточная функция замкнутого контура.
    title : str
        Заголовок графика.
    t_sec : NDArray[np.float64]
        Сетка времени (с) формы ``(M,)``, ``dtype=float64``.
    ylabel : str
        Подпись оси ординат.
    target_settling_sec : float | None, default=None
        Требуемое время переходного процесса по ТЗ, с.
    target_overshoot_pct : float | None, default=None
        Допустимое перерегулирование по ТЗ, %.
    tolerance : float, default=0.05
        Относительная ширина зоны установления (по ГОСТ/методичке ±5%).
    save_path : Path | None, default=None
        Путь для сохранения PNG-файла; если ``None``, файл не сохраняется.

    Returns
    -------
    dict[str, float]
        Словарь с ключами ``steady_state``, ``overshoot_pct``,
        ``settling_time_sec`` и ``peak_value``.
    """
    t_out, y_out = ct.step_response(w_closed, T=t_sec)
    poles = ct.poles(w_closed)
    is_stable = bool(np.all(np.real(poles) < 0.0))

    if is_stable:
        info = ct.step_info(w_closed, T=t_sec, SettlingTimeThreshold=tolerance)
        y_steady = float(info["SteadyStateValue"])
        overshoot_pct = float(info["Overshoot"])
        settling_time_sec = float(info["SettlingTime"])
        peak_value = float(info["Peak"])
    else:
        y_steady = float("nan")
        overshoot_pct = float("inf")
        settling_time_sec = float("inf")
        peak_value = float(np.max(y_out))

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(t_out, y_out, color="tab:blue", linewidth=2.2, label="Переходная характеристика h(t)")

    if is_stable and np.isfinite(y_steady):
        ax.axhline(
            y_steady,
            color="black",
            linestyle="--",
            linewidth=1.0,
            label=f"y_уст = {y_steady:.4f}",
        )
        ax.axhspan(
            y_steady * (1.0 - tolerance),
            y_steady * (1.0 + tolerance),
            color="tab:blue",
            alpha=0.12,
            label=f"Зона ±{int(tolerance * 100)}%",
        )
        if target_overshoot_pct is not None:
            ax.axhline(
                y_steady * (1.0 + target_overshoot_pct / 100.0),
                color="tab:orange",
                linestyle="--",
                linewidth=1.4,
                label=f"Допуск ТЗ: σ ≤ {target_overshoot_pct:.0f}%",
            )

    if target_settling_sec is not None:
        ax.axvline(
            target_settling_sec,
            color="tab:green",
            linestyle="-.",
            linewidth=1.5,
            label=f"Требование ТЗ: t_п ≤ {target_settling_sec:.1f} с",
        )

    if np.isfinite(settling_time_sec):
        ax.axvline(
            settling_time_sec,
            color="tab:purple",
            linestyle=":",
            linewidth=1.4,
            label=f"Факт: t_п = {settling_time_sec:.2f} с",
        )

    ax.set_title(title, fontsize=13)
    ax.set_xlabel("Время t, с")
    ax.set_ylabel(ylabel)
    ax.grid(True, which="both", linestyle="--", alpha=0.6)
    ax.legend(loc="best")

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()

    return {
        "steady_state": y_steady,
        "overshoot_pct": overshoot_pct,
        "settling_time_sec": settling_time_sec,
        "peak_value": peak_value,
    }


def print_summary(
    label: str,
    w_closed: ct.TransferFunction,
    margins: dict[str, float],
    step_metrics: dict[str, float],
) -> None:
    """Выводит отчёт по устойчивости, полюсам и показателям качества контура.

    Parameters
    ----------
    label : str
        Название анализируемой конфигурации.
    w_closed : ct.TransferFunction
        Передаточная функция замкнутой системы.
    margins : dict[str, float]
        Частотные запасы устойчивости.
    step_metrics : dict[str, float]
        Прямые показатели качества переходного процесса.
    """
    poles = ct.poles(w_closed)
    is_stable = bool(np.all(np.real(poles) < 0.0))
    dominant_pole = poles[np.argmax(np.real(poles))]

    print(f"\n=== {label} ===")
    print(f"Устойчивость замкнутой системы : {'Устойчива' if is_stable else 'НЕУСТОЙЧИВА'}")
    print(
        "Доминирующий полюс             : "
        f"{dominant_pole.real:.4f} {dominant_pole.imag:+.4f}j"
    )
    print(f"Частота среза ω_ср             : {margins['wcp_rad_per_s']:.4f} рад/с")
    print(f"Критическая частота ω_кр       : {margins['wcg_rad_per_s']:.4f} рад/с")
    print(
        f"Запас по амплитуде ΔL          : {margins['gm_db']:.2f} дБ "
        f"(K_кр = {margins['gm_linear']:.4f})"
    )
    print(f"Запас по фазе Δφ               : {margins['pm_deg']:.2f} град")
    print(f"Установившееся значение y_уст  : {step_metrics['steady_state']:.4f}")
    print(f"Статическая ошибка e_уст       : {abs(1.0 - step_metrics['steady_state']):.4f}")
    print(f"Перерегулирование σ            : {step_metrics['overshoot_pct']:.2f} %")
    print(f"Время переходного процесса t_п : {step_metrics['settling_time_sec']:.2f} с (±5%)")


def plot_step_comparison(
    systems: dict[str, ct.TransferFunction],
    title: str,
    t_sec: NDArray[np.float64],
    ylabel: str,
    target_settling_sec: float | None = None,
    target_overshoot_pct: float | None = None,
    tolerance: float = 0.05,
    save_path: Path | None = None,
) -> dict[str, dict[str, float]]:
    """Строит несколько переходных характеристик на одном графике и сводит метрики.

    Parameters
    ----------
    systems : dict[str, ct.TransferFunction]
        Словарь ``{подпись_в_легенде: замкнутая_ПФ}``.
    title : str
        Заголовок графика.
    t_sec : NDArray[np.float64]
        Сетка времени (с) формы ``(M,)``, ``dtype=float64``.
    ylabel : str
        Подпись оси ординат.
    target_settling_sec : float | None, default=None
        Допустимое время переходного процесса по ТЗ, с.
    target_overshoot_pct : float | None, default=None
        Допустимое перерегулирование по ТЗ, %.
    tolerance : float, default=0.05
        Относительная ширина зоны установления (±5%).
    save_path : Path | None, default=None
        Путь для сохранения PNG; если ``None``, файл не сохраняется.

    Returns
    -------
    dict[str, dict[str, float]]
        Метрики ``steady_state``, ``overshoot_pct`` и ``settling_time_sec`` для каждой
        кривой.
    """
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    metrics: dict[str, dict[str, float]] = {}

    for label, sys_cl in systems.items():
        t_out, y_out = ct.step_response(sys_cl, T=t_sec)
        is_stable = bool(np.all(np.real(ct.poles(sys_cl)) < 0.0))
        if is_stable:
            info = ct.step_info(sys_cl, T=t_sec, SettlingTimeThreshold=tolerance)
            y_ss = float(info["SteadyStateValue"])
            ov = float(info["Overshoot"])
            ts = float(info["SettlingTime"])
        else:
            y_ss, ov, ts = float("nan"), float("inf"), float("inf")

        metrics[label] = {
            "steady_state": y_ss,
            "overshoot_pct": ov,
            "settling_time_sec": ts,
        }
        ax.plot(t_out, y_out, linewidth=2.1, label=f"{label} (σ={ov:.1f}%, t_п={ts:.2f} с)")

    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    ax.axhspan(1.0 - tolerance, 1.0 + tolerance, color="gray", alpha=0.12, label="Зона ±5%")

    if target_overshoot_pct is not None:
        ax.axhline(
            1.0 + target_overshoot_pct / 100.0,
            color="tab:orange",
            linestyle="--",
            linewidth=1.4,
            label=f"Допуск ТЗ: σ ≤ {target_overshoot_pct:.0f}%",
        )
    if target_settling_sec is not None:
        ax.axvline(
            target_settling_sec,
            color="tab:green",
            linestyle="-.",
            linewidth=1.5,
            label=f"Требование ТЗ: t_п ≤ {target_settling_sec:.1f} с",
        )

    ax.set_title(title, fontsize=13)
    ax.set_xlabel("Время t, с")
    ax.set_ylabel(ylabel)
    ax.grid(True, which="both", linestyle="--", alpha=0.6)
    ax.legend(loc="best", fontsize=9)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    return metrics


def plot_bode_comparison(
    w_uncomp: ct.TransferFunction,
    w_comp: ct.TransferFunction,
    title: str,
    omega_rad_per_s: NDArray[np.float64],
    save_path: Path | None = None,
) -> None:
    """Накладывает ЛАЧХ и ЛФЧХ нескорректированной и скорректированной систем.

    Parameters
    ----------
    w_uncomp : ct.TransferFunction
        Разомкнутая ПФ нескорректированной каскадной системы (без ПИД).
    w_comp : ct.TransferFunction
        Разомкнутая ПФ скорректированной каскадной системы (с настроенными ПИД).
    title : str
        Заголовок фигуры.
    omega_rad_per_s : NDArray[np.float64]
        Сетка частот (рад/с) формы ``(N,)``, ``dtype=float64``.
    save_path : Path | None, default=None
        Путь для сохранения PNG; если ``None``, файл не сохраняется.
    """
    resp_u = ct.frequency_response(w_uncomp, omega_rad_per_s)
    resp_c = ct.frequency_response(w_comp, omega_rad_per_s)

    mag_u_db = 20.0 * np.log10(np.maximum(np.asarray(resp_u.magnitude).squeeze(), 1e-12))
    mag_c_db = 20.0 * np.log10(np.maximum(np.asarray(resp_c.magnitude).squeeze(), 1e-12))
    phase_u_deg = np.degrees(np.unwrap(np.asarray(resp_u.phase).squeeze()))
    phase_c_deg = np.degrees(np.unwrap(np.asarray(resp_c.phase).squeeze()))

    m_u = compute_stability_margins(w_uncomp)
    m_c = compute_stability_margins(w_comp)

    fig, (ax_mag, ax_phase) = plt.subplots(2, 1, figsize=(10.5, 8.2), sharex=True)
    fig.suptitle(title, fontsize=13)

    ax_mag.semilogx(
        omega_rad_per_s,
        mag_u_db,
        color="tab:blue",
        linestyle="--",
        linewidth=2.0,
        label=f"Нескорректированная (ω_ср={m_u['wcp_rad_per_s']:.2f} рад/с)",
    )
    ax_mag.semilogx(
        omega_rad_per_s,
        mag_c_db,
        color="tab:orange",
        linewidth=2.3,
        label=f"Скорректированная РЧХ (ω_ср={m_c['wcp_rad_per_s']:.2f} рад/с)",
    )
    ax_mag.axhline(0.0, color="black", linestyle=":", linewidth=1.0)
    ax_mag.set_ylabel("Амплитуда L(ω), дБ")
    ax_mag.grid(True, which="both", linestyle="--", alpha=0.6)
    ax_mag.legend(loc="best")

    ax_phase.semilogx(
        omega_rad_per_s,
        phase_u_deg,
        color="tab:blue",
        linestyle="--",
        linewidth=2.0,
        label=f"Нескорректированная (Δφ={m_u['pm_deg']:.1f}°, ΔL={m_u['gm_db']:.1f} дБ)",
    )
    ax_phase.semilogx(
        omega_rad_per_s,
        phase_c_deg,
        color="tab:orange",
        linewidth=2.3,
        label=f"Скорректированная РЧХ (Δφ={m_c['pm_deg']:.1f}°, ΔL={m_c['gm_db']:.1f} дБ)",
    )
    ax_phase.axhline(-180.0, color="red", linestyle="--", linewidth=1.2, label="−180°")
    ax_phase.set_xlabel("Частота ω, рад/с")
    ax_phase.set_ylabel("Фаза φ(ω), град")
    ax_phase.grid(True, which="both", linestyle="--", alpha=0.6)
    ax_phase.legend(loc="best")

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


def plot_disturbance_comparison(
    dist_systems: dict[str, ct.TransferFunction],
    force_n: float,
    t_sec: NDArray[np.float64],
    title: str | None = None,
    save_path: Path | None = None,
) -> None:
    """Сравнивает реакцию систем на постоянное боковое возмущение F_в.

    Parameters
    ----------
    dist_systems : dict[str, ct.TransferFunction]
        Словарь ``{подпись: ПФ_от_F_в_к_x}``.
    force_n : float
        Величина ступенчатого возмущающего усилия, Н.
    t_sec : NDArray[np.float64]
        Сетка времени (с) формы ``(M,)``, ``dtype=float64``.
    title : str | None, default=None
        Заголовок графика; если ``None``, формируется автоматически.
    save_path : Path | None, default=None
        Путь для сохранения PNG; если ``None``, файл не сохраняется.
    """
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    t_end = float(t_sec[-1])
    print(f"\n=== Подавление постоянного внешнего возмущения F_в = {force_n:.3f} Н ===")
    for label, sys_dist in dist_systems.items():
        t_out, y_unit = ct.step_response(sys_dist, T=t_sec)
        y_m = y_unit * force_n
        max_dev_cm = float(np.max(np.abs(y_m)) * 100.0)
        final_dev_cm = float(abs(y_m[-1]) * 100.0)
        print(
            f"  {label:38s}: max |Δx| = {max_dev_cm:5.2f} см, "
            f"|Δx({t_end:.0f} с)| = {final_dev_cm:5.2f} см"
        )
        ax.plot(
            t_out,
            y_m * 100.0,
            linewidth=2.1,
            label=f"{label} (Δx({t_end:.0f} с)={final_dev_cm:.2f} см)",
        )

    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    plot_title = (
        f"Реакция по координате X на постоянное возмущение F_в = {force_n:.2f} Н"
        if title is None
        else title
    )
    ax.set_title(plot_title, fontsize=13)
    ax.set_xlabel("Время t, с")
    ax.set_ylabel("Отклонение Δx(t), см")
    ax.grid(True, which="both", linestyle="--", alpha=0.6)
    ax.legend(loc="best")

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


def plot_akulshin_verification(
    w_closed: ct.TransferFunction,
    omega_work_rad_per_s: float,
    title: str,
    save_path: Path | None = None,
) -> float:
    """Сверяет переходную характеристику методом Акульшина с точным решением.

    Parameters
    ----------
    w_closed : ct.TransferFunction
        Передаточная функция замкнутой системы.
    omega_work_rad_per_s : float
        Рабочая частота колебаний ``omega_p`` из расчёта РЧХ, рад/с.
    title : str
        Заголовок графика.
    save_path : Path | None, default=None
        Путь для сохранения PNG; если ``None``, файл не сохраняется.

    Returns
    -------
    float
        Максимальная абсолютная погрешность аппроксимации методом Акульшина.
    """
    t_ak, y_ak = step_response_akulshin(
        w_closed,
        omega_work_rad_per_s=omega_work_rad_per_s,
        n_harmonics=25,
    )
    t_exact, y_exact = ct.step_response(w_closed, T=t_ak)
    max_err = float(np.max(np.abs(y_ak - y_exact)))

    fig, ax = plt.subplots(figsize=(10.0, 5.2))
    ax.plot(t_exact, y_exact, linewidth=2.4, label="Точное решение (python-control)")
    ax.plot(
        t_ak,
        y_ak,
        linestyle="--",
        linewidth=2.0,
        label=f"Метод Акульшина (25 гармоник, max |Δ|={max_err:.4f})",
    )
    ax.axhline(1.0, color="black", linestyle=":", linewidth=1.0)
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("Время t, с")
    ax.set_ylabel("Координата x(t), м")
    ax.grid(True, which="both", linestyle="--", alpha=0.6)
    ax.legend(loc="best")

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    return max_err


def check_robustness(
    params: DroneXParams,
    gains: CascadePidGains,
    target_settling_sec: float = 2.0,
    target_overshoot_pct: float = 10.0,
    t_sec: NDArray[np.float64] | None = None,
    title: str = "Проверка грубости замкнутой САУ при отклонении параметров на ±10%",
    save_path: Path | None = None,
) -> None:
    """Проверяет грубость замкнутой САУ при отклонении параметров на ±10%.

    Parameters
    ----------
    params : DroneXParams
        Номинальные физические параметры БПЛА.
    gains : CascadePidGains
        Итоговые коэффициенты каскадных ПИД-регуляторов.
    target_settling_sec : float, default=2.0
        Допустимое время переходного процесса по ТЗ, с.
    target_overshoot_pct : float, default=10.0
        Допустимое перерегулирование по ТЗ, %.
    t_sec : NDArray[np.float64] | None, default=None
        Сетка времени (с) формы ``(M,)``, ``dtype=float64``; по умолчанию ``0..5 с``.
    title : str, default="Проверка грубости замкнутой САУ при отклонении параметров на ±10%"
        Заголовок графика.
    save_path : Path | None, default=None
        Путь для сохранения графика грубости в PNG.
    """
    if t_sec is None:
        t_sec = np.linspace(0.0, 5.0, 1500, dtype=np.float64)

    def scale_gains(base: CascadePidGains, factor: float) -> CascadePidGains:
        return CascadePidGains(
            vel=PidGains(
                kp=base.vel.kp * factor,
                ki=base.vel.ki * factor,
                kd=base.vel.kd * factor,
            ),
            pos=PidGains(
                kp=base.pos.kp * factor,
                ki=base.pos.ki * factor,
                kd=base.pos.kd * factor,
            ),
        )

    scenarios: list[tuple[str, DroneXParams, CascadePidGains]] = [
        ("Номинал (0%)", params, gains),
        (
            "Объект +10% (все параметры)",
            replace(
                params,
                k_sbus=params.k_sbus * 1.1,
                t_comm_sec=params.t_comm_sec * 1.1,
                k_bf_rad_per_unit=params.k_bf_rad_per_unit * 1.1,
                t_pitch_sec=params.t_pitch_sec * 1.1,
                mass_kg=params.mass_kg * 1.1,
                drag_n_s_per_m=params.drag_n_s_per_m * 1.1,
                t_cam_sec=params.t_cam_sec * 1.1,
                t_lpf_sec=params.t_lpf_sec * 1.1,
            ),
            gains,
        ),
        (
            "Объект −10% (все параметры)",
            replace(
                params,
                k_sbus=params.k_sbus * 0.9,
                t_comm_sec=params.t_comm_sec * 0.9,
                k_bf_rad_per_unit=params.k_bf_rad_per_unit * 0.9,
                t_pitch_sec=params.t_pitch_sec * 0.9,
                mass_kg=params.mass_kg * 0.9,
                drag_n_s_per_m=params.drag_n_s_per_m * 0.9,
                t_cam_sec=params.t_cam_sec * 0.9,
                t_lpf_sec=params.t_lpf_sec * 0.9,
            ),
            gains,
        ),
        (
            "Наихудш. инерц. (+10% T, m; −10% b_x)",
            replace(
                params,
                t_comm_sec=params.t_comm_sec * 1.1,
                t_pitch_sec=params.t_pitch_sec * 1.1,
                mass_kg=params.mass_kg * 1.1,
                drag_n_s_per_m=params.drag_n_s_per_m * 0.9,
                t_cam_sec=params.t_cam_sec * 1.1,
                t_lpf_sec=params.t_lpf_sec * 1.1,
            ),
            gains,
        ),
        ("Регуляторы +10%", params, scale_gains(gains, 1.1)),
        ("Регуляторы −10%", params, scale_gains(gains, 0.9)),
    ]

    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    print("\n=== Проверка грубости скорректированной САУ (метод РЧХ, ±10%) ===")
    for label, p_var, g_var in scenarios:
        w_cl = build_cascade_models(p_var, g_var)["W_closed_x"]
        is_stable = bool(np.all(np.real(ct.poles(w_cl)) < 0.0))
        t_out, y_out = ct.step_response(w_cl, T=t_sec)
        info = ct.step_info(w_cl, T=t_sec, SettlingTimeThreshold=0.05)
        ov = float(info["Overshoot"])
        ts = float(info["SettlingTime"])
        ok = is_stable and ov <= target_overshoot_pct and ts <= target_settling_sec
        status = "OK" if ok else "ВНЕ ТЗ"
        print(f"  {label:38s}: σ = {ov:5.2f} %, t_п = {ts:4.2f} с [{status}]")

        lw = 2.6 if label.startswith("Номинал") else 1.5
        ls = "-" if label.startswith("Номинал") else "--"
        ax.plot(
            t_out,
            y_out,
            linewidth=lw,
            linestyle=ls,
            label=f"{label} (σ={ov:.1f}%, t_п={ts:.2f} с)",
        )

    ax.axhline(1.0, color="black", linestyle=":", linewidth=1.0)
    ax.axhspan(0.95, 1.05, color="gray", alpha=0.12, label="Зона ±5%")
    ax.axhline(
        1.0 + target_overshoot_pct / 100.0,
        color="tab:orange",
        linestyle="--",
        linewidth=1.4,
    )
    ax.axvline(target_settling_sec, color="tab:green", linestyle="-.", linewidth=1.5)
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("Время t, с")
    ax.set_ylabel("Координата x(t), м")
    ax.grid(True, which="both", linestyle="--", alpha=0.6)
    ax.legend(loc="best", fontsize=8.5)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


def run_chapter3_analysis(params: DroneXParams) -> None:
    """Выполняет анализ устойчивости и характеристик системы без регуляторов.

    Parameters
    ----------
    params : DroneXParams
        Номинальные физические параметры модели БПЛА.
    """
    models = build_uncompensated_models(params)

    omega = np.logspace(-2, 3, 2000, dtype=np.float64)
    t_vel_sec = np.linspace(0.0, 6.0, 2000, dtype=np.float64)
    t_pos_direct_sec = np.linspace(0.0, 60.0, 6000, dtype=np.float64)
    t_pos_cascade_sec = np.linspace(0.0, 12.0, 2000, dtype=np.float64)

    # 1. Внутренний контур скорости без регулятора (единичная ОС по v_x,изм)
    vel_margins = plot_bode_characteristics(
        models["W_open_v"],
        title="ЛАЧХ и ЛФЧХ разомкнутого контура скорости (без регулятора)",
        omega_rad_per_s=omega,
        save_path=Path("ЛАЧХ и ЛФЧХ разомкнутого контура скорости (без регулятора).png"),
    )
    vel_step = plot_step_characteristic(
        models["W_closed_v"],
        title="Переходная характеристика контура скорости (без регулятора)",
        t_sec=t_vel_sec,
        ylabel="Скорость v_x(t), м/с",
        save_path=Path("Переходная характеристика контура скорости (без регулятора).png"),
    )
    print_summary(
        "1. Контур скорости без регулятора",
        models["W_closed_v"],
        vel_margins,
        vel_step,
    )

    # 2. Прямое замыкание объекта по положению X без регуляторов (аналог одноконтурной САУ)
    pos_dir_margins = plot_bode_characteristics(
        models["W_open_x_direct"],
        title="ЛАЧХ и ЛФЧХ разомкнутого объекта по положению X (без регуляторов)",
        omega_rad_per_s=omega,
        save_path=Path(
            "ЛАЧХ и ЛФЧХ разомкнутого объекта по положению X (без регуляторов).png"
        ),
    )
    pos_dir_step = plot_step_characteristic(
        models["W_closed_x_direct"],
        title="Переходная характеристика по положению X (прямое замыкание без регуляторов)",
        t_sec=t_pos_direct_sec,
        ylabel="Координата x(t), м",
        target_settling_sec=2.0,
        target_overshoot_pct=10.0,
        save_path=Path(
            "Переходная характеристика по положению X (прямое замыкание без регуляторов).png"
        ),
    )
    print_summary(
        "2. Положение X без регуляторов (прямое замыкание)",
        models["W_closed_x_direct"],
        pos_dir_margins,
        pos_dir_step,
    )

    # 3. Каскадное замыкание без ПИД (единичные ОС по скорости и положению)
    pos_casc_margins = plot_bode_characteristics(
        models["W_open_x_cascade"],
        title="ЛАЧХ и ЛФЧХ каскадного контура положения (без регуляторов, единичные ОС)",
        omega_rad_per_s=omega,
        save_path=Path(
            "ЛАЧХ и ЛФЧХ каскадного контура положения (без регуляторов, единичные ОС).png"
        ),
    )
    pos_casc_step = plot_step_characteristic(
        models["W_closed_x_cascade"],
        title="Переходная характеристика по положению X (каскад без регуляторов)",
        t_sec=t_pos_cascade_sec,
        ylabel="Координата x(t), м",
        target_settling_sec=2.0,
        target_overshoot_pct=10.0,
        save_path=Path(
            "Переходная характеристика по положению X (каскад без регуляторов).png"
        ),
    )
    print_summary(
        "3. Положение X без регуляторов (каскадное замыкание с единичными ОС)",
        models["W_closed_x_cascade"],
        pos_casc_margins,
        pos_casc_step,
    )


def run_chapter4_synthesis(params: DroneXParams) -> None:
    """Выполняет все этапы синтеза (Глава 4) методом РЧХ и выводит отчёт с графиками.

    Parameters
    ----------
    params : DroneXParams
        Номинальные физические параметры модели БПЛА.
    """
    uncomp = build_uncompensated_models(params)
    omega = np.logspace(-2, 3, 2000, dtype=np.float64)
    t_vel = np.linspace(0.0, 5.0, 1500, dtype=np.float64)
    t_pos = np.linspace(0.0, 6.0, 1800, dtype=np.float64)
    t_dist = np.linspace(0.0, 10.0, 2000, dtype=np.float64)

    # ------------------------------------------------------------------
    # ЭТАП 1: Синтез внутреннего контура скорости (xVelPID)
    # ------------------------------------------------------------------
    zn_vel_ult, k_cr_v, t_cr_v = ziegler_nichols_ultimate_gain(
        uncomp["W_open_v"],
        controller_type="PID",
    )
    zn_vel_rc, k_v_rc, t_v_rc, tau_v_rc = ziegler_nichols_reaction_curve(
        uncomp["W_open_v"],
        t_sec=np.linspace(0.0, 10.0, 5000, dtype=np.float64),
        controller_type="PID",
    )
    efr_vel, efr_vel_raw, vel_lrz_family = synthesize_velocity_efr(
        w_open_v=uncomp["W_open_v"],
        m_vel=0.70,
        kd_vel=0.10,
        right_shift_fraction=0.55,
    )

    print("\n================ ЭТАП 1: ВНУТРЕННИЙ КОНТУР СКОРОСТИ (МЕТОД РЧХ) ================")
    print(f"Ц-Н (граница устойчивости): K_кр = {k_cr_v:.4f}, T_кр = {t_cr_v:.4f} с -> {zn_vel_ult}")
    print(
        f"Ц-Н (кривая разгона)      : k = {k_v_rc:.3f}, T = {t_v_rc:.3f} с, "
        f"τ = {tau_v_rc:.3f} с (τ/T = {tau_v_rc / t_v_rc:.2f}) -> {zn_vel_rc}"
    )
    print(
        f"Метод РЧХ (xVelPID)       : m = {efr_vel_raw.m_target:.2f}, "
        f"ψ = {efr_vel_raw.decay_ratio_psi:.3f}, "
        f"ω_p = {efr_vel_raw.omega_work_rad_per_s:.3f} рад/с -> {efr_vel}"
    )

    plot_lrz(
        vel_lrz_family,
        title="РЧХ — Этап 1: Семейство ЛРЗ внутреннего контура скорости (ПИД, m = 0.70)",
        save_path=Path("РЧХ Этап 1 Семейство ЛРЗ внутреннего контура скорости.png"),
    )

    dummy_pos = PidGains(kp=1.0)
    vel_systems = {
        "Без ПИД (Kp=1)": uncomp["W_closed_v"],
        "Ц-Н (граница уст.)": build_cascade_models(
            params, CascadePidGains(vel=zn_vel_ult, pos=dummy_pos)
        )["W_closed_v"],
        "Ц-Н (кривая разгона)": build_cascade_models(
            params, CascadePidGains(vel=zn_vel_rc, pos=dummy_pos)
        )["W_closed_v"],
        "Метод РЧХ (Python)": build_cascade_models(
            params, CascadePidGains(vel=efr_vel, pos=dummy_pos)
        )["W_closed_v"],
        "Метод РЧХ (модель ORPHYS)": build_cascade_models(
            params,
            CascadePidGains(vel=efr_vel, pos=dummy_pos),
            derivative_on_measurement=True,
        )["W_closed_v"],
    }

    vel_metrics = plot_step_comparison(
        vel_systems,
        title="РЧХ — Этап 1: Переходные характеристики внутреннего контура скорости",
        t_sec=t_vel,
        ylabel="Скорость v_x(t), м/с",
        target_overshoot_pct=10.0,
        save_path=Path("РЧХ Этап 1 Переходные характеристики внутреннего контура скорости.png"),
    )

    efr_v_models = build_cascade_models(params, CascadePidGains(vel=efr_vel, pos=dummy_pos))
    print_summary(
        "Настроенный внутренний контур скорости (метод РЧХ)",
        efr_v_models["W_closed_v"],
        compute_stability_margins(efr_v_models["W_open_v"]),
        vel_metrics["Метод РЧХ (Python)"],
    )

    # ------------------------------------------------------------------
    # ЭТАП 2: Синтез внешнего контура положения (xPosPID)
    # ------------------------------------------------------------------
    w_equiv_x = efr_v_models["W_open_x"]
    zn_pos_p, k_cr_x, t_cr_x = ziegler_nichols_ultimate_gain(w_equiv_x, controller_type="P")
    zn_pos_pid, _, _ = ziegler_nichols_ultimate_gain(w_equiv_x, controller_type="PID")

    efr_pos, efr_pos_raw = synthesize_position_efr(w_equiv_x=w_equiv_x, m_pos=0.50)

    final_cascade = CascadePidGains(vel=efr_vel, pos=efr_pos)
    author_cascade = CascadePidGains(
        vel=PidGains(kp=0.2, ki=0.03, kd=0.05),
        pos=PidGains(kp=1.0, ki=0.0, kd=0.0),
    )

    print("\n================ ЭТАП 2: ВНЕШНИЙ КОНТУР ПОЛОЖЕНИЯ (МЕТОД РЧХ) ================")
    print(f"Эквивалентный объект X    : K_кр = {k_cr_x:.4f}, T_кр = {t_cr_x:.4f} с")
    print(f"Ц-Н (П-регулятор по X)    : {zn_pos_p}")
    print(f"Ц-Н (ПИД-регулятор по X)  : {zn_pos_pid}")
    print(
        f"Метод РЧХ (xPosP)         : m = {efr_pos_raw.m_target:.2f}, "
        f"ψ = {efr_pos_raw.decay_ratio_psi:.3f}, "
        f"ω_p = {efr_pos_raw.omega_work_rad_per_s:.3f} рад/с -> {efr_pos}"
    )
    print(f"Итоговый каскад (РЧХ)     : {final_cascade}")

    pos_systems = {
        "Каскад без ПИД": uncomp["W_closed_x_cascade"],
        "Авторские (прошивка)": build_cascade_models(params, author_cascade)["W_closed_x"],
        "Ц-Н (П по X)": build_cascade_models(
            params, CascadePidGains(vel=efr_vel, pos=zn_pos_p)
        )["W_closed_x"],
        "Ц-Н (ПИД по X)": build_cascade_models(
            params, CascadePidGains(vel=efr_vel, pos=zn_pos_pid)
        )["W_closed_x"],
        "Итог РЧХ (Python)": build_cascade_models(params, final_cascade)["W_closed_x"],
        "Итог РЧХ (модель ORPHYS)": build_cascade_models(
            params, final_cascade, derivative_on_measurement=True
        )["W_closed_x"],
    }

    pos_metrics = plot_step_comparison(
        pos_systems,
        title="РЧХ — Этап 2: Переходные характеристики каскадной САУ по положению X",
        t_sec=t_pos,
        ylabel="Координата x(t), м",
        target_settling_sec=2.0,
        target_overshoot_pct=10.0,
        save_path=Path("РЧХ Этап 2 Переходные характеристики каскадной САУ по положению X.png"),
    )

    final_models = build_cascade_models(params, final_cascade)
    print_summary(
        "Итоговая скорректированная каскадная САУ (метод РЧХ)",
        final_models["W_closed_x"],
        compute_stability_margins(final_models["W_open_x"]),
        pos_metrics["Итог РЧХ (Python)"],
    )

    # ------------------------------------------------------------------
    # ЭТАП 3: Частотные характеристики, возмущение F_в, Акульшин и грубость ±10%
    # ------------------------------------------------------------------
    print("\n================ ЭТАП 3: ВЕРИФИКАЦИЯ И ГРУБОСТЬ САУ (МЕТОД РЧХ) ================")
    plot_bode_comparison(
        w_uncomp=uncomp["W_open_x_cascade"],
        w_comp=final_models["W_open_x"],
        title="РЧХ — Этап 3: ЛАЧХ и ЛФЧХ нескорректированной и скорректированной САУ",
        omega_rad_per_s=omega,
        save_path=Path(
            "РЧХ Этап 3 ЛАЧХ и ЛФЧХ нескорректированной и скорректированной САУ.png"
        ),
    )

    no_pid_cascade = CascadePidGains(vel=PidGains(kp=1.0), pos=PidGains(kp=1.0))
    dist_systems = {
        "Каскад без ПИД (Ki_v=0)": build_cascade_models(params, no_pid_cascade)["W_dist_x"],
        "Авторские (прошивка)": build_cascade_models(params, author_cascade)["W_dist_x"],
        "Скорректированный каскад (РЧХ)": final_models["W_dist_x"],
    }
    plot_disturbance_comparison(
        dist_systems,
        force_n=0.05,
        t_sec=t_dist,
        title="РЧХ — Реакция по координате X на постоянное возмущение F_в = 0.05 Н",
        save_path=Path(
            "РЧХ Сравнение реакции систем на постоянное боковое возмущение F_в.png"
        ),
    )

    akulshin_err = plot_akulshin_verification(
        w_closed=final_models["W_closed_x"],
        omega_work_rad_per_s=efr_pos_raw.omega_work_rad_per_s,
        title="РЧХ — Сверка переходной характеристики по положению X методом Акульшина",
        save_path=Path(
            "РЧХ Сверка переходной характеристики по положению X методом Акульшина.png"
        ),
    )
    print(f"\n=== Сверка методом Акульшина (25 гармоник) ===\n  max |Δx| = {akulshin_err:.4f} м")

    check_robustness(
        params=params,
        gains=final_cascade,
        target_settling_sec=2.0,
        target_overshoot_pct=10.0,
        title="РЧХ — Проверка грубости замкнутой САУ при отклонении параметров на ±10%",
        save_path=Path(
            "РЧХ Проверка грубости замкнутой САУ при отклонении параметров на ±10%.png"
        ),
    )


def main() -> None:
    """Точка входа: последовательный расчёт для Глав 3 и 4 курсовой работы."""
    params = DroneXParams()

    # run_chapter3_analysis(params)
    run_chapter4_synthesis(params)


if __name__ == "__main__":
    main()
