"""Синтез каскадной САУ канала X БПЛА методом расширенных частотных характеристик (РЧХ).


Скрипт объединяет расчёты для Глав 3 и 4 курсовой работы: анализирует исходную
систему без регуляторов и выполняет последовательный параметрический синтез
каскадного регулятора (внутренний ПИД-регулятор скорости ``xVelPID`` и внешний
П-регулятор положения ``xPosP``) методом расширенных частотных характеристик
Е. Г. Дудникова через модуль ``efr_pid_tuner`` 
с сопоставлением против методов Циглера–Никольса, проверкой
подавления возмущения, сверкой методом Акульшина
сравнивает результат с методами Циглера–Никольса и
численной оптимизацией SciPy (Нелдер–Мид).
Производит анализ грубости ±10%.


Входные данные:
    Физические параметры модели БПЛА и измерительного тракта (``DroneXParams``),
    заданные степени колебательности внутреннего и внешнего контуров.
Выходные данные:
    Сводка коэффициентов регуляторов, запасов устойчивости, показателей качества и
    грубости ±10% в stdout, а также графики ЛРЗ, переходных характеристик, ЛАЧХ/ЛФЧХ
    и реакции на внешнее возмущение F_в.

Зависимости:
    numpy, scipy, matplotlib, control, локальный модуль efr_pid_tuner.py
    (установка: pip install numpy scipy matplotlib control).

Запуск:
    python course_work_pid_tuning_efr.py
"""

from dataclasses import dataclass, replace
from pathlib import Path

import control as ct
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import differential_evolution, minimize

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
        Словарь с передаточными функциями исходной системы.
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


def build_pid_tf(gains: PidGains) -> ct.TransferFunction:
    """Строит передаточную функцию параллельного ПИД-регулятора.

    Parameters
    ----------
    gains : PidGains
        Коэффициенты регулятора ``(kp, ki, kd)``.

    Returns
    -------
    ct.TransferFunction
        Передаточная функция регулятора.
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
        Коэффициенты внутреннего (``vel``) и внешнего (``pos``) регуляторов.
    derivative_on_measurement : bool, default=False
        Если ``True``, Д-составляющая внутреннего регулятора переносится в цепь ОС
        (модель блока PID в среде ORPHYS).

    Returns
    -------
    dict[str, ct.TransferFunction]
        Словарь с ПФ ``W_open_v``, ``W_closed_v``, ``W_open_x``, ``W_closed_x``,
        ``W_dist_x``.
    """
    w_pm = ct.tf([params.k_sbus], [params.t_comm_sec, 1.0])
    w_pk = ct.tf([params.k_bf_rad_per_unit], [params.t_pitch_sec, 1.0])
    w_v = ct.tf([params.k_x_mps_per_rad], [params.t_x_sec, 1.0])
    w_int = ct.tf([1.0], [1.0, 0.0])
    w_cam = ct.tf([params.k_cam], [params.t_cam_sec, 1.0])
    w_lpf = ct.tf([1.0], [params.t_lpf_sec, 1.0])

    w_ob_v = w_pm * w_pk * w_v
    w_fb_v = w_cam * w_lpf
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


def compute_stability_margins(w_open: ct.TransferFunction) -> dict[str, float]:
    """Вычисляет частотные запасы устойчивости разомкнутой системы.

    Parameters
    ----------
    w_open : ct.TransferFunction
        Передаточная функция разомкнутого контура.

    Returns
    -------
    dict[str, float]
        Запасы устойчивости по амплитуде и фазе и характерные частоты.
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


def synthesize_cascade_efr(
    params: DroneXParams,
    m_vel: float = 0.70,
    kd_vel: float = 0.10,
    vel_right_shift_fraction: float = 0.55,
    m_pos: float = 0.50,
    kd_family: NDArray[np.float64] | None = None,
) -> tuple[CascadePidGains, EfrControllerGains, EfrControllerGains, list[EqualDampingCurve]]:
    """Последовательно рассчитывает каскад (xVelPID + xPosP) методом РЧХ.

    Parameters
    ----------
    params : DroneXParams
        Номинальные физические параметры модели БПЛА.
    m_vel : float, default=0.70
        Заданная степень колебательности внутреннего контура скорости.
    kd_vel : float, default=0.10
        Дифференциальный коэффициент ``K2`` внутреннего ПИД-регулятора скорости.
    vel_right_shift_fraction : float, default=0.55
        Доля от ``K0_max`` на правой ветви ЛРЗ внутреннего контура. Смещение правее
        максимума уменьшает перерегулирование скорости и повышает запас по фазе.
    m_pos : float, default=0.50
        Заданная степень колебательности внешнего контура положения (П-регулятор).
    kd_family : NDArray[np.float64] | None, default=None
        Набор значений ``K2`` формы ``(K,)`` для построения семейства ЛРЗ на графике.

    Returns
    -------
    tuple[CascadePidGains, EfrControllerGains, EfrControllerGains, list[EqualDampingCurve]]
        Округлённые настройки каскада, полные результаты РЧХ для внутреннего и
        внешнего контуров и семейство кривых ЛРЗ внутреннего контура.
    """
    uncomp = build_uncompensated_models(params)
    omega_grid = np.logspace(-3, 2.5, 4000, dtype=np.float64)

    # Строим семейство ЛРЗ для визуализации влияния K2 (стр. 60, 70 методички)
    k2_values = (
        np.array([0.05, 0.08, 0.10, 0.12], dtype=np.float64)
        if kd_family is None
        else np.asarray(kd_family, dtype=np.float64)
    )
    lrz_family: list[EqualDampingCurve] = []
    for k2_val in k2_values:
        _, curve, _ = tune_pid_efr(
            w_plant=uncomp["W_open_v"],
            m=m_vel,
            kd=float(k2_val),
            right_shift_fraction=vel_right_shift_fraction,
            omega_rad_per_s=omega_grid,
        )
        lrz_family.append(curve)

    # Этап 1: расчёт внутреннего ПИД-регулятора скорости по выбранному сечению K2
    efr_vel, _, _ = tune_pid_efr(
        w_plant=uncomp["W_open_v"],
        m=m_vel,
        kd=kd_vel,
        right_shift_fraction=vel_right_shift_fraction,
        omega_rad_per_s=omega_grid,
    )
    vel_gains = efr_to_pid_gains(efr_vel, decimals=3)

    # Этап 2: расчёт внешнего П-регулятора положения по формуле (41) РЧХ
    # для эквивалентного объекта W_экв,x = W_замк,v * (1/s) * W_СТЗ
    inner_models = build_cascade_models(
        params, CascadePidGains(vel=vel_gains, pos=PidGains(kp=1.0))
    )
    efr_pos = tune_p_efr(
        w_plant=inner_models["W_open_x"],
        m=m_pos,
        omega_rad_per_s=np.logspace(-3, 2.5, 10000, dtype=np.float64),
    )
    pos_gains = efr_to_pid_gains(efr_pos, decimals=3)

    return CascadePidGains(vel=vel_gains, pos=pos_gains), efr_vel, efr_pos, lrz_family


def ziegler_nichols_ultimate_gain(
    w_open: ct.TransferFunction,
    controller_type: str = "PID",
    kp_factor_pid: float = 0.6,
) -> tuple[PidGains, float, float]:
    """Рассчитывает коэффициенты регулятора по границе устойчивости (Циглер–Никольс).

    Parameters
    ----------
    w_open : ct.TransferFunction
        Разомкнутая передаточная функция объекта.
    controller_type : str, default="PID"
        Тип регулятора: ``"P"``, ``"PI"`` или ``"PID"``.
    kp_factor_pid : float, default=0.6
        Множитель для ``Kp`` ПИД-регулятора.

    Returns
    -------
    tuple[PidGains, float, float]
        Кортеж ``(gains, k_cr, t_cr_sec)``.
    """
    gm, _, wcg, _ = ct.margin(w_open)
    k_cr, w_cr = float(gm), float(wcg)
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


def optimize_velocity_pid(
    params: DroneXParams,
    initial_gains: PidGains,
    method: str = "nelder-mead",
    include_orphys_model: bool = True,
) -> PidGains:
    """Оптимизирует внутренний регулятор скорости средствами SciPy (для сравнения).

    Parameters
    ----------
    params : DroneXParams
        Физические параметры модели БПЛА.
    initial_gains : PidGains
        Начальное приближение.
    method : str, default="nelder-mead"
        Алгоритм оптимизации: ``"nelder-mead"`` или ``"differential-evolution"``.
    include_orphys_model : bool, default=True
        Учитывать ли модель PI-D (среда ORPHYS) в целевой функции.

    Returns
    -------
    PidGains
        Оптимизированные коэффициенты внутреннего контура.
    """
    t_eval_v = np.linspace(0.0, 6.0, 600, dtype=np.float64)
    dummy_pos = PidGains(kp=1.0)

    def objective(vec: NDArray[np.float64]) -> float:
        kp_v, ki_v, kd_v = (float(val) for val in vec)
        if min(kp_v, ki_v, kd_v) <= 1e-4 or kp_v > 5.0 or ki_v > 10.0 or kd_v > 0.25:
            return 1e6

        trial = CascadePidGains(vel=PidGains(kp=kp_v, ki=ki_v, kd=kd_v), pos=dummy_pos)
        models_std = build_cascade_models(params, trial, derivative_on_measurement=False)
        if np.any(np.real(ct.poles(models_std["W_closed_v"])) >= -0.05):
            return 1e6

        info_std = ct.step_info(models_std["W_closed_v"], T=t_eval_v, SettlingTimeThreshold=0.05)
        ts_std, ov_std = float(info_std["SettlingTime"]), float(info_std["Overshoot"])
        if not (np.isfinite(ts_std) and np.isfinite(ov_std)):
            return 1e5

        ts_worst, ov_worst, ov_orphys = ts_std, ov_std, 0.0
        if include_orphys_model:
            models_orp = build_cascade_models(params, trial, derivative_on_measurement=True)
            if np.any(np.real(ct.poles(models_orp["W_closed_v"])) >= -0.05):
                return 1e6
            info_orp = ct.step_info(
                models_orp["W_closed_v"], T=t_eval_v, SettlingTimeThreshold=0.05
            )
            ts_orp, ov_orphys = float(info_orp["SettlingTime"]), float(info_orp["Overshoot"])
            if not (np.isfinite(ts_orp) and np.isfinite(ov_orphys)):
                return 1e5
            ts_worst = max(ts_std, ts_orp)
            ov_worst = max(ov_std, ov_orphys)

        margins_v = compute_stability_margins(models_std["W_open_v"])
        cost = ts_worst + 0.05 * ov_worst
        if ov_std > 5.0:
            cost += 5.0 * (ov_std - 5.0) ** 2
        if include_orphys_model and ov_orphys > 8.0:
            cost += 5.0 * (ov_orphys - 8.0) ** 2
        if margins_v["pm_deg"] < 60.0:
            cost += 2.0 * (60.0 - margins_v["pm_deg"]) ** 2
        if margins_v["gm_db"] < 12.0:
            cost += 2.0 * (12.0 - margins_v["gm_db"]) ** 2
        return float(cost)

    x0 = np.array([initial_gains.kp, initial_gains.ki, initial_gains.kd], dtype=np.float64)
    if method.lower() == "differential-evolution":
        res = differential_evolution(
            objective, bounds=[(0.1, 4.0), (0.05, 8.0), (0.01, 0.25)], x0=x0, seed=42, tol=1e-3
        )
    elif method.lower() == "nelder-mead":
        res = minimize(
            objective, x0, method="Nelder-Mead", options={"maxiter": 600, "xatol": 1e-4}
        )
    else:
        raise ValueError(f"Неизвестный метод оптимизации: {method}")

    kp_opt, ki_opt, kd_opt = (round(float(val), 3) for val in res.x)
    return PidGains(kp=kp_opt, ki=ki_opt, kd=kd_opt)


def optimize_position_pid(
    params: DroneXParams,
    vel_gains: PidGains,
    initial_kp_pos: float,
    target_settling_sec: float = 2.0,
    target_overshoot_pct: float = 10.0,
    include_orphys_model: bool = True,
) -> PidGains:
    """Оптимизирует внешний П-регулятор положения средствами SciPy (для сравнения).

    Parameters
    ----------
    params : DroneXParams
        Физические параметры модели БПЛА.
    vel_gains : PidGains
        Зафиксированные коэффициенты внутреннего контура.
    initial_kp_pos : float
        Начальное приближение ``Kp`` внешнего контура.
    target_settling_sec : float, default=2.0
        Целевое время переходного процесса по ТЗ, с.
    target_overshoot_pct : float, default=10.0
        Допустимое перерегулирование по ТЗ, %.
    include_orphys_model : bool, default=True
        Учитывать ли модель ORPHYS.

    Returns
    -------
    PidGains
        Оптимизированный П-регулятор положения.
    """
    t_eval_x = np.linspace(0.0, 6.0, 800, dtype=np.float64)
    w_open_v = build_cascade_models(params, CascadePidGains(vel=vel_gains, pos=PidGains(1.0)))[
        "W_open_v"
    ]
    wcp_vel = compute_stability_margins(w_open_v)["wcp_rad_per_s"]

    def objective(vec: NDArray[np.float64]) -> float:
        kp_x = float(vec[0])
        if kp_x <= 0.05 or kp_x > 10.0:
            return 1e6

        trial = CascadePidGains(vel=vel_gains, pos=PidGains(kp=kp_x))
        models_std = build_cascade_models(params, trial, derivative_on_measurement=False)
        if np.any(np.real(ct.poles(models_std["W_closed_x"])) >= -0.05):
            return 1e6

        info_std = ct.step_info(models_std["W_closed_x"], T=t_eval_x, SettlingTimeThreshold=0.05)
        ts_std, ov_std = float(info_std["SettlingTime"]), float(info_std["Overshoot"])
        if not (np.isfinite(ts_std) and np.isfinite(ov_std)):
            return 1e5

        ts_worst, ov_worst, ov_orphys = ts_std, ov_std, 0.0
        if include_orphys_model:
            models_orp = build_cascade_models(params, trial, derivative_on_measurement=True)
            if np.any(np.real(ct.poles(models_orp["W_closed_x"])) >= -0.05):
                return 1e6
            info_orp = ct.step_info(
                models_orp["W_closed_x"], T=t_eval_x, SettlingTimeThreshold=0.05
            )
            ts_orp, ov_orphys = float(info_orp["SettlingTime"]), float(info_orp["Overshoot"])
            if not (np.isfinite(ts_orp) and np.isfinite(ov_orphys)):
                return 1e5
            ts_worst = max(ts_std, ts_orp)
            ov_worst = max(ov_std, ov_orphys)

        margins_x = compute_stability_margins(models_std["W_open_x"])
        safe_ov = max(1.0, target_overshoot_pct - 5.0)
        cost = ts_worst + 0.05 * ov_worst
        if ov_std > safe_ov:
            cost += 10.0 * (ov_std - safe_ov) ** 2
        if include_orphys_model and ov_orphys > safe_ov:
            cost += 10.0 * (ov_orphys - safe_ov) ** 2
        if ts_worst > target_settling_sec:
            cost += 20.0 * (ts_worst - target_settling_sec) ** 2
        if margins_x["pm_deg"] < 60.0:
            cost += 2.0 * (60.0 - margins_x["pm_deg"]) ** 2
        if margins_x["gm_db"] < 12.0:
            cost += 2.0 * (12.0 - margins_x["gm_db"]) ** 2
        if margins_x["wcp_rad_per_s"] > wcp_vel / 2.5:
            cost += 10.0 * (margins_x["wcp_rad_per_s"] - wcp_vel / 2.5) ** 2
        return float(cost)

    res = minimize(
        objective,
        np.array([initial_kp_pos], dtype=np.float64),
        method="Nelder-Mead",
        options={"maxiter": 300, "xatol": 1e-4},
    )
    return PidGains(kp=round(float(res.x[0]), 3))


def print_summary(
    label: str,
    w_closed: ct.TransferFunction,
    margins: dict[str, float],
    step_metrics: dict[str, float],
) -> None:
    """Выводит сводку по полюсам, запасам устойчивости и показателям качества.

    Parameters
    ----------
    label : str
        Название конфигурации.
    w_closed : ct.TransferFunction
        Передаточная функция замкнутой системы.
    margins : dict[str, float]
        Частотные запасы устойчивости.
    step_metrics : dict[str, float]
        Показатели переходного процесса.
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
    save_path: Path | str | None = None,
) -> dict[str, dict[str, float]]:
    """Строит сравнительный график переходных характеристик и возвращает метрики.

    Parameters
    ----------
    systems : dict[str, ct.TransferFunction]
        Словарь ``{подпись: замкнутая_ПФ}``.
    title : str
        Заголовок графика.
    t_sec : NDArray[np.float64]
        Сетка времени (с) формы ``(M,)``, ``dtype=float64``.
    ylabel : str
        Подпись оси ординат.
    target_settling_sec : float | None, default=None
        Допуск времени переходного процесса по ТЗ, с.
    target_overshoot_pct : float | None, default=None
        Допуск перерегулирования по ТЗ, %.
    tolerance : float, default=0.05
        Ширина зоны установления (±5%).
    save_path : Path | str | None, default=None
        Путь для сохранения PNG.

    Returns
    -------
    dict[str, dict[str, float]]
        Метрики ``steady_state``, ``overshoot_pct`` и ``settling_time_sec``.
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
        fig.savefig(Path(save_path), dpi=300, bbox_inches="tight")
    plt.show()
    return metrics


def plot_akulshin_verification(
    w_closed: ct.TransferFunction,
    omega_work_rad_per_s: float,
    title: str,
    save_path: Path | str | None = None,
) -> None:
    """Сверяет переходную характеристику методом Акульшина с точным решением control.

    Parameters
    ----------
    w_closed : ct.TransferFunction
        Передаточная функция замкнутой системы.
    omega_work_rad_per_s : float
        Рабочая частота колебаний ``omega_p`` из расчёта РЧХ, рад/с.
    title : str
        Заголовок графика.
    save_path : Path | str | None, default=None
        Путь для сохранения PNG.
    """
    t_ak, y_ak = step_response_akulshin(
        w_closed, omega_work_rad_per_s=omega_work_rad_per_s, n_harmonics=25
    )
    t_exact, y_exact = ct.step_response(w_closed, T=t_ak)
    max_err = float(np.max(np.abs(y_ak - y_exact)))

    fig, ax = plt.subplots(figsize=(9.5, 5.0))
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
    ax.set_ylabel("Выход y(t)")
    ax.grid(True, which="both", linestyle="--", alpha=0.6)
    ax.legend(loc="best")

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(Path(save_path), dpi=300, bbox_inches="tight")
    plt.show()


def check_robustness(
    params: DroneXParams,
    gains: CascadePidGains,
    target_settling_sec: float = 2.0,
    target_overshoot_pct: float = 10.0,
    t_sec: NDArray[np.float64] | None = None,
    save_path: Path | str | None = None,
) -> None:
    """Проверяет грубость замкнутой САУ при отклонении параметров на ±10%.

    Parameters
    ----------
    params : DroneXParams
        Номинальные физические параметры БПЛА.
    gains : CascadePidGains
        Коэффициенты каскадных регуляторов.
    target_settling_sec : float, default=2.0
        Допустимое время переходного процесса по ТЗ, с.
    target_overshoot_pct : float, default=10.0
        Допустимое перерегулирование по ТЗ, %.
    t_sec : NDArray[np.float64] | None, default=None
        Сетка времени (с).
    save_path : Path | str | None, default=None
        Путь для сохранения PNG.
    """
    if t_sec is None:
        t_sec = np.linspace(0.0, 5.0, 1500, dtype=np.float64)

    def scale_gains(base: CascadePidGains, factor: float) -> CascadePidGains:
        return CascadePidGains(
            vel=PidGains(
                kp=base.vel.kp * factor, ki=base.vel.ki * factor, kd=base.vel.kd * factor
            ),
            pos=PidGains(
                kp=base.pos.kp * factor, ki=base.pos.ki * factor, kd=base.pos.kd * factor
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
    print("\n=== Проверка грубости скорректированной САУ методом РЧХ (±10%) ===")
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
        ax.plot(t_out, y_out, linewidth=lw, linestyle=ls, label=f"{label} (σ={ov:.1f}%, t_п={ts:.2f} с)")

    ax.axhline(1.0, color="black", linestyle=":", linewidth=1.0)
    ax.axhspan(0.95, 1.05, color="gray", alpha=0.12, label="Зона ±5%")
    ax.axhline(1.0 + target_overshoot_pct / 100.0, color="tab:orange", linestyle="--", linewidth=1.4)
    ax.axvline(target_settling_sec, color="tab:green", linestyle="-.", linewidth=1.5)
    ax.set_title("Проверка грубости замкнутой САУ (РЧХ) при отклонении параметров на ±10%", fontsize=13)
    ax.set_xlabel("Время t, с")
    ax.set_ylabel("Координата x(t), м")
    ax.grid(True, which="both", linestyle="--", alpha=0.6)
    ax.legend(loc="best", fontsize=8.5)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(Path(save_path), dpi=300, bbox_inches="tight")
    plt.show()


def run_efr_synthesis_and_comparison(params: DroneXParams) -> None:
    """Выполняет синтез каскадной САУ методом РЧХ и сравнивает его со SciPy и Ц-Н.

    Parameters
    ----------
    params : DroneXParams
        Номинальные физические параметры модели БПЛА.
    """
    uncomp = build_uncompensated_models(params)
    t_vel = np.linspace(0.0, 5.0, 1500, dtype=np.float64)
    t_pos = np.linspace(0.0, 6.0, 1800, dtype=np.float64)

    # 1. Синтез каскада методом РЧХ (Дудников)
    efr_cascade, efr_vel_raw, efr_pos_raw, vel_lrz_family = synthesize_cascade_efr(
        params=params,
        m_vel=0.70,
        kd_vel=0.10,
        vel_right_shift_fraction=0.55,
        m_pos=0.50,
    )

    print("\n================ СИНТЕЗ МЕТОДОМ РЧХ (ДУДНИКОВ) ================")
    print(
        f"Этап 1 (xVelPID, m={efr_vel_raw.m_target:.2f}, ω_p={efr_vel_raw.omega_work_rad_per_s:.3f} рад/с): "
        f"{efr_cascade.vel}"
    )
    print(
        f"Этап 2 (xPosP,   m={efr_pos_raw.m_target:.2f}, ω_p={efr_pos_raw.omega_work_rad_per_s:.3f} рад/с): "
        f"{efr_cascade.pos}"
    )

    plot_lrz(
        vel_lrz_family,
        title="Семейство ЛРЗ внутреннего контура скорости (ПИД, m = 0.70)",
        save_path="ЛРЗ_внутренний_контур_скорости.png",
    )

    # 2. Базовые варианты для сравнения (Циглер–Никольс и SciPy из исходной работы)
    zn_vel, _, _ = ziegler_nichols_ultimate_gain(uncomp["W_open_v"], controller_type="PID")
    scipy_vel = optimize_velocity_pid(params, initial_gains=zn_vel, method="nelder-mead")
    scipy_v_models = build_cascade_models(
        params, CascadePidGains(vel=scipy_vel, pos=PidGains(kp=1.0))
    )
    zn_pos_p, _, _ = ziegler_nichols_ultimate_gain(
        scipy_v_models["W_open_x"], controller_type="P"
    )
    scipy_pos = optimize_position_pid(params, vel_gains=scipy_vel, initial_kp_pos=zn_pos_p.kp)
    scipy_cascade = CascadePidGains(vel=scipy_vel, pos=scipy_pos)

    author_cascade = CascadePidGains(
        vel=PidGains(kp=0.2, ki=0.03, kd=0.05),
        pos=PidGains(kp=1.0, ki=0.0, kd=0.0),
    )

    print("\n================ СРАВНЕНИЕ КОЭФФИЦИЕНТОВ ================")
    print(f"Метод РЧХ (Дудников) : {efr_cascade}")
    print(f"SciPy (Нелдер–Мид)   : {scipy_cascade}")

    # 3. Сравнение внутреннего контура скорости
    dummy_pos = PidGains(kp=1.0)
    vel_systems = {
        "Без ПИД (Kp=1)": uncomp["W_closed_v"],
        "Ц-Н (граница уст.)": build_cascade_models(
            params, CascadePidGains(vel=zn_vel, pos=dummy_pos)
        )["W_closed_v"],
        "SciPy (Нелдер–Мид)": build_cascade_models(
            params, CascadePidGains(vel=scipy_vel, pos=dummy_pos)
        )["W_closed_v"],
        "Метод РЧХ (Python)": build_cascade_models(
            params, CascadePidGains(vel=efr_cascade.vel, pos=dummy_pos)
        )["W_closed_v"],
        "Метод РЧХ (ORPHYS)": build_cascade_models(
            params,
            CascadePidGains(vel=efr_cascade.vel, pos=dummy_pos),
            derivative_on_measurement=True,
        )["W_closed_v"],
    }
    vel_metrics = plot_step_comparison(
        vel_systems,
        title="Этап 1: Внутренний контур скорости (РЧХ vs SciPy vs Ц-Н)",
        t_sec=t_vel,
        ylabel="Скорость v_x(t), м/с",
        target_overshoot_pct=10.0,
        save_path="РЧХ_Этап_1_контур_скорости.png",
    )

    efr_models = build_cascade_models(params, efr_cascade)
    print_summary(
        "Внутренний контур скорости (метод РЧХ)",
        efr_models["W_closed_v"],
        compute_stability_margins(efr_models["W_open_v"]),
        vel_metrics["Метод РЧХ (Python)"],
    )

    # 4. Сравнение замкнутого каскада по положению X
    pos_systems = {
        "Каскад без ПИД": uncomp["W_closed_x_cascade"],
        "Авторские (прошивка)": build_cascade_models(params, author_cascade)["W_closed_x"],
        "SciPy (Нелдер–Мид)": build_cascade_models(params, scipy_cascade)["W_closed_x"],
        "Метод РЧХ (Python)": efr_models["W_closed_x"],
        "Метод РЧХ (ORPHYS)": build_cascade_models(
            params, efr_cascade, derivative_on_measurement=True
        )["W_closed_x"],
    }
    pos_metrics = plot_step_comparison(
        pos_systems,
        title="Этап 2: Каскадная САУ по положению X (РЧХ vs SciPy)",
        t_sec=t_pos,
        ylabel="Координата x(t), м",
        target_settling_sec=2.0,
        target_overshoot_pct=10.0,
        save_path="РЧХ_Этап_2_положение_X.png",
    )

    print_summary(
        "Итоговая каскадная САУ по положению X (метод РЧХ)",
        efr_models["W_closed_x"],
        compute_stability_margins(efr_models["W_open_x"]),
        pos_metrics["Метод РЧХ (Python)"],
    )

    # 5. Сверка переходного процесса методом Акульшина (п. 3.5 методички)
    plot_akulshin_verification(
        w_closed=efr_models["W_closed_x"],
        omega_work_rad_per_s=efr_pos_raw.omega_work_rad_per_s,
        title="Сверка переходной характеристики по положению X методом Акульшина",
        save_path="РЧХ_метод_Акульшина_X.png",
    )

    # 6. Проверка грубости ±10%
    check_robustness(
        params=params,
        gains=efr_cascade,
        target_settling_sec=2.0,
        target_overshoot_pct=10.0,
        save_path="РЧХ_проверка_грубости.png",
    )


def main() -> None:
    """Точка входа: запускает синтез методом РЧХ и сравнение с исходными методами."""
    params = DroneXParams()
    run_efr_synthesis_and_comparison(params)


if __name__ == "__main__":
    main()
