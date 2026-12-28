"""Расчёт и визуализация резонансных характеристик последовательной RLC-цепи.

Входные данные: параметры цепи (R, L, C, амплитуда ЭДС) и диапазон угловых частот.
Выходные данные: расчётные значения действующей ЭДС и резонансной частоты в консоли,
а также окно с тремя графиками зависимостей Z(w), I(w) и U_R(w), U_C(w).

Зависимости: numpy, matplotlib.

"""
import numpy as np
import matplotlib.pyplot as plt

# Параметры цепи
C = 0.000053
L = 0.2
R = 0.01
E_max = 10
E = E_max / np.sqrt(2)

# Резонансная частота, период и параметры в точке резонанса
w0 = 1 / np.sqrt(L * C)
T0 = 2 * np.pi / w0
t_peak_I = T0 / 4  # момент первого максимума тока

Xc0 = 1 / (w0 * C)
Xl0 = w0 * L
Ze0 = np.sqrt(R**2 + (Xl0 - Xc0) ** 2)
I0 = E / Ze0
Ur0 = I0 * R
Ul0 = I0 * Xl0
Uc0 = I0 * Xc0

# Вывод расчёта параметров по формулам
print("Расчёт параметров цепи:")
print(f"E = E_max/sqrt(2) = {E_max}/sqrt(2) = {E:.3f} В")
print(f"w0 = 1/sqrt(L*C) = 1/sqrt({L}*{C}) = {w0:.3f} рад/с\n")

print("Расчёт параметров при резонансе (w = w0):")
print(f"Xc(w0) = 1/(w0*C) = 1/({w0:.3f}*{C}) = {Xc0:.3f} Ом")
print(f"Xl(w0) = w0*L = {w0:.3f}*{L} = {Xl0:.3f} Ом")
print(f"Ze(w0) = sqrt(R^2 + (Xl - Xc)^2) = sqrt({R}^2 + ({Xl0:.3f} - {Xc0:.3f})^2) = {Ze0:.3f} Ом")
print(f"I(w0) = E/Ze(w0) = {E:.3f}/{Ze0:.3f} = {I0:.3f} А")
print(f"Ur(w0) = I(w0)*R = {I0:.3f}*{R} = {Ur0:.3f} В")
print(f"Ul(w0) = I(w0)*Xl(w0) = {I0:.3f}*{Xl0:.3f} = {Ul0:.3f} В")
print(f"Uc(w0) = I(w0)*Xc(w0) = {I0:.3f}*{Xc0:.3f} = {Uc0:.3f} В")

# Диапазон частот: от 10 до 1200 с шагом 10
w = np.arange(10, 1201, 10)

# Расчёт характеристик для графиков
Xc = 1 / (w * C)
Xl = w * L
Ze = np.sqrt(R**2 + (Xl - Xc) ** 2)
I = E / Ze

Ur = I * R
Uc = I * Xc
Ul = I * Xl

# Расчёт тока через резистор и напряжения на конденсаторе от времени (w = w0)
t = np.linspace(0, 0.016, 500)
I_max = I0 * np.sqrt(2)
i_t = I_max * np.sin(w0 * t)
uc_t = I_max * Xc0 * np.sin(w0 * t - np.pi / 2)

# Построение графиков
fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(8, 12))

ax1.plot(w, Ze)
ax1.axvline(w0, color="gray", linestyle="--", label=f"w0 = {w0:.2f}")
ax1.set_title("Полное сопротивление Ze(w)")
ax1.set_ylabel("Ze, Ом")
ax1.grid(True)
ax1.legend()

ax2.plot(w, I, color="green")
ax2.axvline(w0, color="gray", linestyle="--")
ax2.set_title("Действующий ток I(w)")
ax2.set_ylabel("I, А")
ax2.grid(True)

ax3.plot(w, Ur, label="Ur(w)", color="red")
ax3.plot(w, Ul, label="Ul(w)", color="green")
ax3.plot(w, Uc, label="Uc(w)", color="orange")
ax3.axvline(w0, color="gray", linestyle="--")
ax3.set_title("Напряжения на элементах от частоты")
ax3.set_xlabel("w, рад/с")
ax3.set_ylabel("U, В")
ax3.grid(True)
ax3.legend()

# График i(t) и uc(t) на двух вертикальных осях
line1 = ax4.plot(t, i_t, label="i(t) через резистор", color="blue")
ax4.axvline(T0, color="gray", linestyle="--", label=f"T0 = {T0:.4f} с")
ax4.set_title("Ток через резистор и напряжение на конденсаторе при резонансе")
ax4.set_xlabel("t, с")
ax4.set_ylabel("i(t), А", color="blue")
ax4.grid(True)

ax4_right = ax4.twinx()
line2 = ax4_right.plot(t, uc_t, label="uc(t) на конденсаторе", color="orange")
ax4_right.set_ylabel("uc(t), В", color="orange")

# Общая легенда для обеих осей
lines = line1 + line2
labels = [line.get_label() for line in lines]
ax4.legend(lines, labels, loc="upper right")

plt.tight_layout()
plt.show()