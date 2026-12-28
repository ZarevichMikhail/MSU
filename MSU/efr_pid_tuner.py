"""Расчёт настроек типовых регуляторов методом расширенных частотных характеристик (РЧХ).

Модуль реализует методику Е. Г. Дудникова для линейных объектов с передаточной функцией
произвольного порядка (с опциональным чистым запаздыванием): расчёт расширенных АЧХ и
ФЧХ, построение линий равного затухания (ЛРЗ) в плоскости настроечных параметров,
проверку заданной степени колебательности m по корням характеристического уравнения,
подбор оптимальных коэффициентов П-, И-, ПИ-, ПД- и ПИД-регуляторов, а также
построение переходного процесса методом Акульшина.

Входные данные:
    Передаточная функция разомкнутого объекта ``control.TransferFunction``, заданная
    степень колебательности ``m`` (или степень затухания ``psi``) и параметры сетки
    частот.
Выходные данные:
    Структуры с оптимальными коэффициентами регулятора (``EfrControllerGains``),
    массивы точек ЛРЗ (``EqualDampingCurve``) и графики ЛРЗ / переходных процессов.

Зависимости:
    numpy, scipy, matplotlib, control
    (установка: pip install numpy scipy matplotlib control).
"""

from dataclasses import dataclass
from pathlib import Path

import control as ct
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class EfrControllerGains:
    """Результат расчёта настроек регулятора методом РЧХ.

    Attributes
    ----------
    kp : float
        Пропорциональный коэффициент (``K1`` в обозначениях метода РЧХ).
    ki : float
        Интегральный коэффициент (``K0`` в обозначениях метода РЧХ).
    kd : float
        Дифференциальный коэффициент (``K2`` в обозначениях метода РЧХ).
    omega_work_rad_per_s : float
        Рабочая частота колебаний в выбранной точке ЛРЗ, рад/с.
    m_target : float
        Заданная степень колебательности ``m``.
    m_actual : float
        Фактическая минимальная степень колебательности корней замкнутой системы.
    decay_ratio_psi : float
        Расчётная степень затухания ``psi = 1 - exp(-2 * pi * m_actual)``.
    controller_type : str
        Тип регулятора (``"P"``, ``"I"``, ``"PI"``, ``"PD"`` или ``"PID"``).
    """

    kp: float
    ki: float
    kd: float
    omega_work_rad_per_s: float
    m_target: float
    m_actual: float
    decay_ratio_psi: float
    controller_type: str


@dataclass(frozen=True)
class EqualDampingCurve:
    """Линия равного затухания (ЛРЗ) в плоскости настроечных параметров.

    Attributes
    ----------
    omega_rad_per_s : NDArray[np.float64]
        Вектор частот (рад/с) формы ``(N,)``, ``dtype=float64`` вдоль m-устойчивого
        участка ЛРЗ.
    k1 : NDArray[np.float64]
        Пропорциональный коэффициент ``Kp(omega)`` формы ``(N,)``, ``dtype=float64``.
    k0 : NDArray[np.float64]
        Интегральный коэффициент ``Ki(omega)`` формы ``(N,)``, ``dtype=float64``.
    k2 : NDArray[np.float64]
        Дифференциальный коэффициент ``Kd(omega)`` формы ``(N,)``, ``dtype=float64``.
    m_target : float
        Заданная степень колебательности ``m``.
    controller_type : str
        Тип регулятора (``"PI"``, ``"PD"`` или ``"PID"``).
    peak_index : int
        Индекс максимума ``K0`` (для ПИ/ПИД) или ``K1`` (для ПД) на ЛРЗ.
    selected_index : int
        Индекс выбранной рабочей точки на ЛРЗ.
    """

    omega_rad_per_s: NDArray[np.float64]
    k1: NDArray[np.float64]
    k0: NDArray[np.float64]
    k2: NDArray[np.float64]
    m_target: float
    controller_type: str
    peak_index: int
    selected_index: int


def decay_ratio_to_m(psi: float) -> float:
    """Переводит заданную степень затухания psi в степень колебательности m.

    Parameters
    ----------
    psi : float
        Степень затухания колебаний в диапазоне ``(0.0, 1.0)``.

    Returns
    -------
    float
        Степень колебательности ``m = -ln(1 - psi) / (2 * pi)``.
    """
    if not (0.0 < psi < 1.0):
        raise ValueError(f"Степень затухания psi должна лежать в (0, 1), получено: {psi}")
    return float(-np.log(1.0 - psi) / (2.0 * np.pi))


def m_to_decay_ratio(m: float) -> float:
    """Переводит степень колебательности m в степень затухания psi.

    Parameters
    ----------
    m : float
        Степень колебательности (``m >= 0``).

    Returns
    -------
    float
        Степень затухания ``psi = 1 - exp(-2 * pi * m)``.
    """
    if m < 0.0:
        raise ValueError(f"Степень колебательности m должна быть >= 0, получено: {m}")
    return float(1.0 - np.exp(-2.0 * np.pi * m))


def _extract_siso_poly(
    w_tf: ct.TransferFunction,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Извлекает одномерные массивы коэффициентов числителя и знаменателя ПФ.

    Parameters
    ----------
    w_tf : ct.TransferFunction
        Одномерная (SISO) передаточная функция.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]]
        Кортеж ``(num, den)`` с отброшенными ведущими нулями, ``dtype=float64``.
    """
    num = np.asarray(w_tf.num[0][0], dtype=np.float64).ravel()
    den = np.asarray(w_tf.den[0][0], dtype=np.float64).ravel()

    nz_num = np.flatnonzero(np.abs(num) > 0.0)
    nz_den = np.flatnonzero(np.abs(den) > 0.0)
    if len(nz_num) == 0 or len(nz_den) == 0:
        raise ValueError("Передаточная функция содержит тождественно нулевой полином.")

    return num[nz_num[0] :], den[nz_den[0] :]


def compute_extended_frequency_response(
    w_plant: ct.TransferFunction,
    m: float,
    omega_rad_per_s: NDArray[np.float64],
    delay_sec: float = 0.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Вычисляет расширенные АЧХ и непрерывную ФЧХ объекта при p = omega * (j - m).

    Parameters
    ----------
    w_plant : ct.TransferFunction
        Передаточная функция неизменяемой части разомкнутой системы.
    m : float
        Заданная степень колебательности (``m >= 0``).
    omega_rad_per_s : NDArray[np.float64]
        Возрастающий массив частот (рад/с) формы ``(N,)``, ``dtype=float64``.
    delay_sec : float, default=0.0
        Чистое транспортное запаздывание объекта ``tau``, с.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]]
        Кортеж ``(amp, phase_rad)`` — расширенная АЧХ ``A_об(m, omega)`` и
        непрерывно развёрнутая расширенная ФЧХ ``phi_об(m, omega)`` (рад)
        формы ``(N,)``, ``dtype=float64``.
    """
    omega = np.asarray(omega_rad_per_s, dtype=np.float64)
    if omega.ndim != 1 or omega.size == 0 or np.any(omega <= 0.0):
        raise ValueError("omega_rad_per_s должен быть 1D-массивом положительных частот.")

    num, den = _extract_siso_poly(w_plant)
    s = (-m + 1j) * omega
    resp = np.polyval(num, s) / np.polyval(den, s)
    if delay_sec > 0.0:
        resp = resp * np.exp(-s * delay_sec)

    amp = np.abs(resp).astype(np.float64)

    # Аналитически привязываем начальную фазу в первой точке сетки через нули и полюсы,
    # чтобы исключить смещение на кратное 2*pi после np.unwrap.
    zeros = np.roots(num) if num.size > 1 else np.array([], dtype=np.complex128)
    poles = np.roots(den) if den.size > 1 else np.array([], dtype=np.complex128)
    s0 = (-m + 1j) * omega[0]
    phase0 = 0.0 if (num[0] / den[0]) > 0.0 else -np.pi
    integrator_phase = 0.5 * np.pi + np.arctan(m)

    for z in zeros:
        phase0 += integrator_phase if abs(z) < 1e-12 else float(np.angle(s0 - z))
    for p in poles:
        phase0 -= integrator_phase if abs(p) < 1e-12 else float(np.angle(s0 - p))
    phase0 -= float(omega[0]) * delay_sec

    raw_phase = np.unwrap(np.angle(resp))
    branch_shift = np.round((phase0 - raw_phase[0]) / (2.0 * np.pi)) * (2.0 * np.pi)
    phase_rad = (raw_phase + branch_shift).astype(np.float64)
    return amp, phase_rad


def check_m_stability(
    w_plant: ct.TransferFunction,
    kp: float,
    ki: float,
    kd: float,
    m_target: float,
    tolerance: float = 1e-3,
) -> tuple[bool, float]:
    """Проверяет, что все корни замкнутой системы лежат левее луча заданной колебательности.

    Parameters
    ----------
    w_plant : ct.TransferFunction
        Передаточная функция разомкнутого объекта без регулятора.
    kp : float
        Пропорциональный коэффициент регулятора.
    ki : float
        Интегральный коэффициент регулятора.
    kd : float
        Дифференциальный коэффициент регулятора.
    m_target : float
        Заданная степень колебательности ``m``.
    tolerance : float, default=1e-3
        Численный допуск при сравнении фактического ``m`` с ``m_target``.

    Returns
    -------
    tuple[bool, float]
        Кортеж ``(is_m_stable, m_actual)`` — признак выполнения условия
        ``m_actual >= m_target`` и фактическая минимальная степень колебательности.
    """
    num_p, den_p = _extract_siso_poly(w_plant)
    if abs(ki) > 0.0:
        num_c = np.array([kd, kp, ki], dtype=np.float64)
        den_c = np.array([1.0, 0.0], dtype=np.float64)
    else:
        num_c = (
            np.array([kd, kp], dtype=np.float64)
            if abs(kd) > 0.0
            else np.array([kp], dtype=np.float64)
        )
        den_c = np.array([1.0], dtype=np.float64)

    char_poly = np.polyadd(np.polymul(den_p, den_c), np.polymul(num_p, num_c))
    poles = np.roots(char_poly)
    if np.any(np.real(poles) >= 0.0):
        return False, float("-inf")

    imag_abs = np.abs(np.imag(poles))
    complex_mask = imag_abs > 1e-9
    if not np.any(complex_mask):
        return True, float("inf")

    m_actual = float(np.min(-np.real(poles[complex_mask]) / imag_abs[complex_mask]))
    return (m_actual >= m_target - tolerance), m_actual


def _find_first_phase_crossing(
    omega_rad_per_s: NDArray[np.float64],
    phase_rad: NDArray[np.float64],
    target_phase_rad: float,
) -> float | None:
    """Находит первую частоту пересечения расширенной ФЧХ заданного уровня.

    Parameters
    ----------
    omega_rad_per_s : NDArray[np.float64]
        Сетка частот (рад/с) формы ``(N,)``, ``dtype=float64``.
    phase_rad : NDArray[np.float64]
        Развёрнутая расширенная ФЧХ (рад) формы ``(N,)``, ``dtype=float64``.
    target_phase_rad : float
        Целевое значение фазы, рад.

    Returns
    -------
    float | None
        Интерполированная частота пересечения (рад/с) или ``None``, если пересечения нет.
    """
    diff = phase_rad - target_phase_rad
    crossings = np.flatnonzero(np.diff(np.sign(diff)) != 0)
    if crossings.size == 0:
        return None
    idx = int(crossings[0])
    denom = float(phase_rad[idx + 1] - phase_rad[idx])
    if abs(denom) < 1e-15:
        return float(omega_rad_per_s[idx])
    frac = (target_phase_rad - float(phase_rad[idx])) / denom
    return float(omega_rad_per_s[idx] + frac * (omega_rad_per_s[idx + 1] - omega_rad_per_s[idx]))


def tune_p_efr(
    w_plant: ct.TransferFunction,
    m: float,
    omega_rad_per_s: NDArray[np.float64] | None = None,
    delay_sec: float = 0.0,
) -> EfrControllerGains:
    """Рассчитывает П-регулятор методом РЧХ по формулам (41).

    Parameters
    ----------
    w_plant : ct.TransferFunction
        Передаточная функция разомкнутого объекта.
    m : float
        Заданная степень колебательности ``m``.
    omega_rad_per_s : NDArray[np.float64] | None, default=None
        Сетка частот (рад/с) формы ``(N,)``; по умолчанию ``10^-3..10^3`` (10 000 точек).
    delay_sec : float, default=0.0
        Чистое запаздывание объекта, с.

    Returns
    -------
    EfrControllerGains
        Оптимальные параметры П-регулятора.
    """
    omega = (
        np.logspace(-3, 3, 10000, dtype=np.float64)
        if omega_rad_per_s is None
        else np.asarray(omega_rad_per_s, dtype=np.float64)
    )
    _, phase = compute_extended_frequency_response(w_plant, m, omega, delay_sec=delay_sec)
    w1 = _find_first_phase_crossing(omega, phase, -np.pi)
    if w1 is None:
        raise ValueError(
            "Расширенная ФЧХ объекта не достигает уровня -pi; расчёт П-регулятора "
            f"для m={m:.3f} невозможен (ЛРЗ разомкнута по K1)."
        )

    amp_w1, _ = compute_extended_frequency_response(
        w_plant, m, np.array([w1], dtype=np.float64), delay_sec=delay_sec
    )
    kp = float(1.0 / amp_w1[0])
    _, m_actual = (
        check_m_stability(w_plant, kp, 0.0, 0.0, m)
        if delay_sec == 0.0
        else (True, m)
    )
    return EfrControllerGains(
        kp=kp,
        ki=0.0,
        kd=0.0,
        omega_work_rad_per_s=w1,
        m_target=m,
        m_actual=m_actual,
        decay_ratio_psi=m_to_decay_ratio(m_actual) if np.isfinite(m_actual) else 1.0,
        controller_type="P",
    )


def tune_i_efr(
    w_plant: ct.TransferFunction,
    m: float,
    omega_rad_per_s: NDArray[np.float64] | None = None,
    delay_sec: float = 0.0,
) -> EfrControllerGains:
    """Рассчитывает И-регулятор методом РЧХ по формулам (43).

    Parameters
    ----------
    w_plant : ct.TransferFunction
        Передаточная функция разомкнутого объекта.
    m : float
        Заданная степень колебательности ``m``.
    omega_rad_per_s : NDArray[np.float64] | None, default=None
        Сетка частот (рад/с) формы ``(N,)``; по умолчанию ``10^-3..10^3`` (10 000 точек).
    delay_sec : float, default=0.0
        Чистое запаздывание объекта, с.

    Returns
    -------
    EfrControllerGains
        Оптимальные параметры И-регулятора.
    """
    omega = (
        np.logspace(-3, 3, 10000, dtype=np.float64)
        if omega_rad_per_s is None
        else np.asarray(omega_rad_per_s, dtype=np.float64)
    )
    _, phase = compute_extended_frequency_response(w_plant, m, omega, delay_sec=delay_sec)
    target_phase = -0.5 * np.pi + np.arctan(m)
    w0 = _find_first_phase_crossing(omega, phase, target_phase)
    if w0 is None:
        raise ValueError(
            f"Расширенная ФЧХ объекта не пересекает -pi/2 + arctg(m) для m={m:.3f}."
        )

    amp_w0, _ = compute_extended_frequency_response(
        w_plant, m, np.array([w0], dtype=np.float64), delay_sec=delay_sec
    )
    ki = float(w0 * np.sqrt(1.0 + m**2) / amp_w0[0])
    _, m_actual = (
        check_m_stability(w_plant, 0.0, ki, 0.0, m)
        if delay_sec == 0.0
        else (True, m)
    )
    return EfrControllerGains(
        kp=0.0,
        ki=ki,
        kd=0.0,
        omega_work_rad_per_s=w0,
        m_target=m,
        m_actual=m_actual,
        decay_ratio_psi=m_to_decay_ratio(m_actual) if np.isfinite(m_actual) else 1.0,
        controller_type="I",
    )


def _select_point_right_of_peak(
    k0_values: NDArray[np.float64],
    peak_index: int,
    right_shift_fraction: float,
) -> int:
    """Выбирает индекс рабочей точки на правой ветви ЛРЗ по доле от K0_max.

    Parameters
    ----------
    k0_values : NDArray[np.float64]
        Массив значений ``K0`` вдоль m-устойчивой ЛРЗ формы ``(N,)``, ``dtype=float64``.
    peak_index : int
        Индекс максимума ``K0`` на кривой.
    right_shift_fraction : float
        Целевая доля от ``K0_max`` на правой ветви (в диапазоне ``(0.0, 1.0]``).
        Значение ``1.0`` соответствует самому максимуму ``K0``; значения ``0.80..0.90``
        рекомендованы методикой РЧХ для повышения быстродействия и запаса грубости.

    Returns
    -------
    int
        Индекс выбранной точки в массиве ``k0_values``.
    """
    if not (0.0 < right_shift_fraction <= 1.0):
        raise ValueError(
            f"right_shift_fraction должен быть в (0, 1], получено: {right_shift_fraction}"
        )
    if right_shift_fraction == 1.0 or peak_index >= k0_values.size - 1:
        return peak_index

    target_k0 = right_shift_fraction * float(k0_values[peak_index])
    right_branch = k0_values[peak_index:]
    offset = int(np.argmin(np.abs(right_branch - target_k0)))
    return peak_index + offset


def compute_pid_lrz(
    w_plant: ct.TransferFunction,
    m: float,
    kd: float = 0.0,
    omega_rad_per_s: NDArray[np.float64] | None = None,
    right_shift_fraction: float = 0.85,
    delay_sec: float = 0.0,
    verify_m_stability: bool = True,
) -> EqualDampingCurve:
    """Строит ЛРЗ для ПИ- (kd=0) или ПИД-регулятора (kd>0) по формулам (50), (59).

    Parameters
    ----------
    w_plant : ct.TransferFunction
        Передаточная функция разомкнутого объекта.
    m : float
        Заданная степень колебательности ``m``.
    kd : float, default=0.0
        Фиксированный дифференциальный коэффициент ``K2`` (при ``0.0`` — ПИ-регулятор).
    omega_rad_per_s : NDArray[np.float64] | None, default=None
        Сетка частот (рад/с) формы ``(N,)``; по умолчанию ``10^-3..10^2.5`` (3000 точек).
    right_shift_fraction : float, default=0.85
        Доля от ``K0_max`` на правой ветви ЛРЗ для выбора рабочей точки.
    delay_sec : float, default=0.0
        Чистое транспортное запаздывание объекта, с.
    verify_m_stability : bool, default=True
        Проверять ли условие доминирования корня (``m_actual >= m``) для отсечения
        вторичных витков спирали ЛРЗ (применяется при ``delay_sec == 0``).

    Returns
    -------
    EqualDampingCurve
        Построенный первый (m-устойчивый) участок ЛРЗ с отмеченным оптимумом.
    """
    omega = (
        np.logspace(-3, 2.5, 3000, dtype=np.float64)
        if omega_rad_per_s is None
        else np.asarray(omega_rad_per_s, dtype=np.float64)
    )
    amp, phase = compute_extended_frequency_response(w_plant, m, omega, delay_sec=delay_sec)

    # Формулы (47), (50) и (59) из методички Дудникова
    gamma_pi = -0.5 * np.pi + np.arctan(m) - phase
    sqrt_factor = np.sqrt(1.0 + m**2)

    k1_all = (sqrt_factor / amp) * np.sin(gamma_pi) + 2.0 * m * kd * omega
    k0_all = (
        (omega * sqrt_factor / amp) * (np.cos(gamma_pi) + m * np.sin(gamma_pi))
        + (1.0 + m**2) * kd * (omega**2)
    )

    # Ограничиваем поиск первым витком спирали в первом квадранте (отрицательная ОС)
    phase_limit = -1.5 * np.pi - np.arctan(m) if kd > 0.0 else -np.pi
    first_quadrant_mask = (k1_all > 0.0) & (k0_all > 0.0) & (phase >= phase_limit)
    cand_indices = np.flatnonzero(first_quadrant_mask)
    if cand_indices.size == 0:
        raise ValueError(
            f"Не найден участок ЛРЗ в первом квадранте для m={m:.3f}, Kd={kd:.4f}."
        )

    if verify_m_stability and delay_sec == 0.0:
        valid_indices = np.array(
            [
                idx
                for idx in cand_indices
                if check_m_stability(w_plant, float(k1_all[idx]), float(k0_all[idx]), kd, m)[0]
            ],
            dtype=np.intp,
        )
        if valid_indices.size == 0:
            raise ValueError(
                f"На ЛРЗ при m={m:.3f}, Kd={kd:.4f} отсутствуют m-устойчивые точки."
            )
    else:
        valid_indices = cand_indices

    omega_v = omega[valid_indices]
    k1_v = k1_all[valid_indices]
    k0_v = k0_all[valid_indices]
    k2_v = np.full_like(omega_v, kd, dtype=np.float64)

    peak_index = int(np.argmax(k0_v))
    selected_index = _select_point_right_of_peak(k0_v, peak_index, right_shift_fraction)

    return EqualDampingCurve(
        omega_rad_per_s=omega_v,
        k1=k1_v,
        k0=k0_v,
        k2=k2_v,
        m_target=m,
        controller_type="PID" if kd > 0.0 else "PI",
        peak_index=peak_index,
        selected_index=selected_index,
    )


def tune_pi_efr(
    w_plant: ct.TransferFunction,
    m: float,
    right_shift_fraction: float = 0.85,
    omega_rad_per_s: NDArray[np.float64] | None = None,
    delay_sec: float = 0.0,
) -> tuple[EfrControllerGains, EqualDampingCurve]:
    """Рассчитывает оптимальный ПИ-регулятор методом РЧХ.

    Parameters
    ----------
    w_plant : ct.TransferFunction
        Передаточная функция разомкнутого объекта.
    m : float
        Заданная степень колебательности ``m``.
    right_shift_fraction : float, default=0.85
        Доля от ``K0_max`` на правой ветви ЛРЗ.
    omega_rad_per_s : NDArray[np.float64] | None, default=None
        Сетка частот (рад/с) формы ``(N,)``.
    delay_sec : float, default=0.0
        Чистое запаздывание объекта, с.

    Returns
    -------
    tuple[EfrControllerGains, EqualDampingCurve]
        Оптимальные коэффициенты ПИ-регулятора и соответствующая ЛРЗ.
    """
    curve = compute_pid_lrz(
        w_plant=w_plant,
        m=m,
        kd=0.0,
        omega_rad_per_s=omega_rad_per_s,
        right_shift_fraction=right_shift_fraction,
        delay_sec=delay_sec,
    )
    idx = curve.selected_index
    kp = float(curve.k1[idx])
    ki = float(curve.k0[idx])
    w_work = float(curve.omega_rad_per_s[idx])
    _, m_actual = (
        check_m_stability(w_plant, kp, ki, 0.0, m) if delay_sec == 0.0 else (True, m)
    )
    gains = EfrControllerGains(
        kp=kp,
        ki=ki,
        kd=0.0,
        omega_work_rad_per_s=w_work,
        m_target=m,
        m_actual=m_actual,
        decay_ratio_psi=m_to_decay_ratio(m_actual) if np.isfinite(m_actual) else 1.0,
        controller_type="PI",
    )
    return gains, curve


def tune_pd_efr(
    w_plant: ct.TransferFunction,
    m: float,
    omega_rad_per_s: NDArray[np.float64] | None = None,
    delay_sec: float = 0.0,
) -> tuple[EfrControllerGains, EqualDampingCurve]:
    """Рассчитывает оптимальный ПД-регулятор методом РЧХ по формулам (55)–(56).

    Parameters
    ----------
    w_plant : ct.TransferFunction
        Передаточная функция разомкнутого объекта.
    m : float
        Заданная степень колебательности ``m``.
    omega_rad_per_s : NDArray[np.float64] | None, default=None
        Сетка частот (рад/с) формы ``(N,)``.
    delay_sec : float, default=0.0
        Чистое запаздывание объекта, с.

    Returns
    -------
    tuple[EfrControllerGains, EqualDampingCurve]
        Оптимальные коэффициенты ПД-регулятора (в максимуме ``K1``) и ЛРЗ.
    """
    omega = (
        np.logspace(-3, 2.5, 3000, dtype=np.float64)
        if omega_rad_per_s is None
        else np.asarray(omega_rad_per_s, dtype=np.float64)
    )
    amp, phase = compute_extended_frequency_response(w_plant, m, omega, delay_sec=delay_sec)

    # Формулы (53) и (55) из методички Дудникова
    gamma_pd = -np.pi - phase
    k2_all = np.sin(gamma_pd) / (omega * amp)
    k1_all = (np.cos(gamma_pd) + m * np.sin(gamma_pd)) / amp

    phase_low = -1.5 * np.pi - np.arctan(m)
    cand_indices = np.flatnonzero(
        (k1_all > 0.0) & (k2_all > 0.0) & (phase <= -np.pi) & (phase >= phase_low)
    )
    if cand_indices.size == 0:
        raise ValueError(f"Не найден участок ЛРЗ ПД-регулятора для m={m:.3f}.")

    if delay_sec == 0.0:
        valid_indices = np.array(
            [
                idx
                for idx in cand_indices
                if check_m_stability(w_plant, float(k1_all[idx]), 0.0, float(k2_all[idx]), m)[0]
            ],
            dtype=np.intp,
        )
        if valid_indices.size == 0:
            raise ValueError(f"На ЛРЗ ПД-регулятора при m={m:.3f} нет m-устойчивых точек.")
    else:
        valid_indices = cand_indices

    omega_v = omega[valid_indices]
    k1_v = k1_all[valid_indices]
    k2_v = k2_all[valid_indices]
    k0_v = np.zeros_like(omega_v, dtype=np.float64)

    peak_index = int(np.argmax(k1_v))
    curve = EqualDampingCurve(
        omega_rad_per_s=omega_v,
        k1=k1_v,
        k0=k0_v,
        k2=k2_v,
        m_target=m,
        controller_type="PD",
        peak_index=peak_index,
        selected_index=peak_index,
    )
    kp = float(k1_v[peak_index])
    kd = float(k2_v[peak_index])
    w_work = float(omega_v[peak_index])
    _, m_actual = (
        check_m_stability(w_plant, kp, 0.0, kd, m) if delay_sec == 0.0 else (True, m)
    )
    gains = EfrControllerGains(
        kp=kp,
        ki=0.0,
        kd=kd,
        omega_work_rad_per_s=w_work,
        m_target=m,
        m_actual=m_actual,
        decay_ratio_psi=m_to_decay_ratio(m_actual) if np.isfinite(m_actual) else 1.0,
        controller_type="PD",
    )
    return gains, curve


def tune_pid_efr(
    w_plant: ct.TransferFunction,
    m: float,
    kd: float | None = None,
    kd_grid: NDArray[np.float64] | None = None,
    max_td_to_ti_ratio: float = 0.25,
    right_shift_fraction: float = 0.85,
    omega_rad_per_s: NDArray[np.float64] | None = None,
    delay_sec: float = 0.0,
) -> tuple[EfrControllerGains, EqualDampingCurve, list[EqualDampingCurve]]:
    """Рассчитывает оптимальный ПИД-регулятор методом РЧХ по семейству ЛРЗ.

    Parameters
    ----------
    w_plant : ct.TransferFunction
        Передаточная функция разомкнутого объекта.
    m : float
        Заданная степень колебательности ``m``.
    kd : float | None, default=None
        Если задано, строится ЛРЗ для фиксированного ``K2 = kd``; если ``None``,
        выполняется перебор по ``kd_grid`` с отбором максимального ``K0`` при
        соблюдении ограничения ``Td / Ti = K0 * K2 / K1^2 <= max_td_to_ti_ratio``.
    kd_grid : NDArray[np.float64] | None, default=None
        Сетка значений ``K2`` формы ``(K,)`` для построения семейства ЛРЗ.
    max_td_to_ti_ratio : float, default=0.25
        Предельное соотношение ``Td / Ti`` (ограничение (30) в методичке для
        сохранения помехозащищённости и вещественности нулей ПИД-регулятора).
    right_shift_fraction : float, default=0.85
        Доля от ``K0_max`` на правой ветви ЛРЗ для выбора рабочей точки.
    omega_rad_per_s : NDArray[np.float64] | None, default=None
        Сетка частот (рад/с) формы ``(N,)``.
    delay_sec : float, default=0.0
        Чистое запаздывание объекта, с.

    Returns
    -------
    tuple[EfrControllerGains, EqualDampingCurve, list[EqualDampingCurve]]
        Оптимальные коэффициенты ПИД-регулятора, выбранная ЛРЗ и всё семейство
        построенных кривых ЛРЗ.
    """
    if kd is not None:
        curve = compute_pid_lrz(
            w_plant=w_plant,
            m=m,
            kd=kd,
            omega_rad_per_s=omega_rad_per_s,
            right_shift_fraction=right_shift_fraction,
            delay_sec=delay_sec,
        )
        idx = curve.selected_index
        kp = float(curve.k1[idx])
        ki = float(curve.k0[idx])
        w_work = float(curve.omega_rad_per_s[idx])
        _, m_actual = (
            check_m_stability(w_plant, kp, ki, kd, m) if delay_sec == 0.0 else (True, m)
        )
        gains = EfrControllerGains(
            kp=kp,
            ki=ki,
            kd=kd,
            omega_work_rad_per_s=w_work,
            m_target=m,
            m_actual=m_actual,
            decay_ratio_psi=m_to_decay_ratio(m_actual) if np.isfinite(m_actual) else 1.0,
            controller_type="PID",
        )
        return gains, curve, [curve]

    grid = (
        np.linspace(0.02, 0.20, 10, dtype=np.float64)
        if kd_grid is None
        else np.asarray(kd_grid, dtype=np.float64)
    )
    family: list[EqualDampingCurve] = []
    best_curve: EqualDampingCurve | None = None
    best_k0 = -1.0

    for kd_val in grid:
        try:
            curve = compute_pid_lrz(
                w_plant=w_plant,
                m=m,
                kd=float(kd_val),
                omega_rad_per_s=omega_rad_per_s,
                right_shift_fraction=right_shift_fraction,
                delay_sec=delay_sec,
            )
        except ValueError:
            continue

        family.append(curve)
        idx = curve.selected_index
        kp_val = float(curve.k1[idx])
        ki_val = float(curve.k0[idx])
        td_to_ti = (ki_val * float(kd_val)) / (kp_val**2)
        if td_to_ti <= max_td_to_ti_ratio and ki_val > best_k0:
            best_k0 = ki_val
            best_curve = curve

    if best_curve is None:
        if not family:
            raise ValueError(f"Не удалось построить ни одной ЛРЗ ПИД для m={m:.3f}.")
        best_curve = max(family, key=lambda c: float(c.k0[c.selected_index]))

    idx = best_curve.selected_index
    kp = float(best_curve.k1[idx])
    ki = float(best_curve.k0[idx])
    kd_best = float(best_curve.k2[idx])
    w_work = float(best_curve.omega_rad_per_s[idx])
    _, m_actual = (
        check_m_stability(w_plant, kp, ki, kd_best, m) if delay_sec == 0.0 else (True, m)
    )
    gains = EfrControllerGains(
        kp=kp,
        ki=ki,
        kd=kd_best,
        omega_work_rad_per_s=w_work,
        m_target=m,
        m_actual=m_actual,
        decay_ratio_psi=m_to_decay_ratio(m_actual) if np.isfinite(m_actual) else 1.0,
        controller_type="PID",
    )
    return gains, best_curve, family


def step_response_akulshin(
    w_closed: ct.TransferFunction,
    omega_work_rad_per_s: float,
    t_sec: NDArray[np.float64] | None = None,
    n_harmonics: int = 25,
    x0: float = 1.0,
    delay_sec: float = 0.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Рассчитывает переходную характеристику замкнутой АСР методом Акульшина.

    Реализует разложение реакции на прямоугольную волну в ряд Фурье по нечётным
    гармоникам согласно формулам (60)–(63) методички.

    Parameters
    ----------
    w_closed : ct.TransferFunction
        Передаточная функция замкнутой системы.
    omega_work_rad_per_s : float
        Рабочая частота колебаний ``omega_p`` из точки ЛРЗ, рад/с.
    t_sec : NDArray[np.float64] | None, default=None
        Сетка времени (с) формы ``(M,)``; по умолчанию ``[0, pi / omega_0]`` (600 точек).
    n_harmonics : int, default=25
        Количество нечётных гармоник ряда (1, 3, 5, ..., ``2*n_harmonics - 1``).
    x0 : float, default=1.0
        Амплитуда ступенчатого входного воздействия.
    delay_sec : float, default=0.0
        Чистое запаздывание в прямом канале замкнутой системы (если задано отдельно), с.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]]
        Кортеж ``(t_out, y_out)`` формы ``(M,)``, ``dtype=float64``.
    """
    omega0 = omega_work_rad_per_s / 6.0
    t_half_period = np.pi / omega0
    t_out = (
        np.linspace(0.0, t_half_period, 600, dtype=np.float64)
        if t_sec is None
        else np.asarray(t_sec, dtype=np.float64)
    )

    num, den = _extract_siso_poly(w_closed)
    a_dc = float(np.real(np.polyval(num, 0.0) / np.polyval(den, 0.0)))

    odd_orders = np.arange(1, 2 * n_harmonics, 2, dtype=np.float64)
    freqs = odd_orders * omega0
    s_vals = 1j * freqs
    resp = np.polyval(num, s_vals) / np.polyval(den, s_vals)
    if delay_sec > 0.0:
        resp = resp * np.exp(-s_vals * delay_sec)

    amps = np.abs(resp)
    phases = np.angle(resp)

    # Векторизованное суммирование ряда Фурье (63)
    harmonic_terms = (amps / odd_orders)[:, None] * np.sin(
        freqs[:, None] * t_out[None, :] + phases[:, None]
    )
    y_out = (a_dc * 0.5 * x0 + (2.0 * x0 / np.pi) * np.sum(harmonic_terms, axis=0)).astype(
        np.float64
    )
    return t_out, y_out


def plot_lrz(
    curves: EqualDampingCurve | list[EqualDampingCurve],
    title: str = "Линия равного затухания (ЛРЗ)",
    save_path: Path | str | None = None,
) -> None:
    """Строит график одной ЛРЗ или семейства ЛРЗ с выделением рабочих точек.

    Parameters
    ----------
    curves : EqualDampingCurve | list[EqualDampingCurve]
        Одна кривая ЛРЗ или список кривых (например, для разных ``K2`` ПИД-регулятора).
    title : str, default="Линия равного затухания (ЛРЗ)"
        Заголовок графика.
    save_path : Path | str | None, default=None
        Путь для сохранения PNG-файла; если ``None``, файл не сохраняется.
    """
    curve_list = [curves] if isinstance(curves, EqualDampingCurve) else curves
    if not curve_list:
        raise ValueError("Список кривых ЛРЗ пуст.")

    is_pd = curve_list[0].controller_type == "PD"
    fig, ax = plt.subplots(figsize=(9.5, 5.8))

    for curve in curve_list:
        if is_pd:
            x_vals, y_vals = curve.k2, curve.k1
            label = f"ПД (m={curve.m_target:.2f})"
        elif curve.controller_type == "PID":
            x_vals, y_vals = curve.k1, curve.k0
            label = f"ПИД (K2={curve.k2[0]:.3f}, m={curve.m_target:.2f})"
        else:
            x_vals, y_vals = curve.k1, curve.k0
            label = f"ПИ (m={curve.m_target:.2f})"

        (line,) = ax.plot(x_vals, y_vals, linewidth=2.0, label=label)
        color = line.get_color()

        p_idx = curve.peak_index
        s_idx = curve.selected_index
        ax.scatter(
            x_vals[p_idx],
            y_vals[p_idx],
            color=color,
            marker="^",
            s=55,
            zorder=4,
        )
        ax.scatter(
            x_vals[s_idx],
            y_vals[s_idx],
            color=color,
            edgecolor="black",
            marker="o",
            s=75,
            zorder=5,
        )

    ax.scatter([], [], color="gray", marker="^", s=55, label="Максимум ЛРЗ (min I_лин)")
    ax.scatter(
        [],
        [],
        color="gray",
        edgecolor="black",
        marker="o",
        s=75,
        label="Выбранная точка (правее max)",
    )

    ax.set_title(title, fontsize=13)
    ax.set_xlabel("Дифференциальный коэффициент K2 (Kd)" if is_pd else "Пропорциональный коэффициент K1 (Kp)")
    ax.set_ylabel("Пропорциональный коэффициент K1 (Kp)" if is_pd else "Интегральный коэффициент K0 (Ki)")
    ax.grid(True, which="both", linestyle="--", alpha=0.6)
    ax.legend(loc="best", fontsize=9)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(Path(save_path), dpi=300, bbox_inches="tight")
    plt.show()
