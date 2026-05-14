import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# Параметры
m, L, g = 1.0, 0.5, 9.8
I = m * L**2
b1, F1 = 0.1, 0.0   # Вязкое
b2, F2 = 0.0, 0.2   # Сухое
b3, F3 = 0.1, 0.2   # Оба

def system(t, y, b, F):
    theta, omega = y
    dtheta = omega
    domega = - (b/I)*omega - (F/I)*np.sign(omega) - (m*g*L/I)*np.sin(theta)
    return [dtheta, domega]

# Начальные условия
y0 = [1.0, 0.0]
t_span = (0, 20)
t_eval = np.linspace(0, 20, 1000)

# Интегрирование для каждого случая
sol1 = solve_ivp(lambda t, y: system(t, y, b1, F1), t_span, y0, t_eval=t_eval)
sol2 = solve_ivp(lambda t, y: system(t, y, b2, F2), t_span, y0, t_eval=t_eval)
sol3 = solve_ivp(lambda t, y: system(t, y, b3, F3), t_span, y0, t_eval=t_eval)

# Построение графиков
plt.figure(figsize=(10,5))
plt.plot(sol1.t, sol1.y[0], label='Вязкое трение')
plt.plot(sol2.t, sol2.y[0], label='Сухое трение')
plt.plot(sol3.t, sol3.y[0], label='Комбинированное')
plt.xlabel('Время t (с)')
plt.ylabel('Угол θ (рад)')
plt.legend()
plt.grid()
plt.title('Угловая координата физического маятника')
plt.show()

# Фазовый портрет
plt.figure(figsize=(10,5))
plt.plot(sol1.y[0], sol1.y[1], label='Вязкое')
plt.plot(sol2.y[0], sol2.y[1], label='Сухое')
plt.plot(sol3.y[0], sol3.y[1], label='Комбинированное')
plt.xlabel('θ (рад)')
plt.ylabel('ω (рад/с)')
plt.legend()
plt.grid()
plt.title('Фазовые кривые')
plt.show()