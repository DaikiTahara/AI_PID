import matplotlib.pyplot as plt
import optuna


TAU = 3600.0
K = 0.000004
DELTA_T = 10.0
MAX_POWER = 2000.0

TEMP_CONDITIONS = [15.0]


class ThermalModel:
    def __init__(self, initial_temp):
        self.temp = initial_temp

    def update(self, power, t_out):
        dT_dt = (1/TAU) * (t_out - self.temp) + K * power
        self.temp += dT_dt * DELTA_T
        return self.temp


class PIDController:
    def __init__(self, Kp, Ki, Kd):
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.integral = 0.0
        self.last_measurement = None

    def calculate(self, target, current):
        error = target - current
        p_out = self.Kp * error

        if self.last_measurement is not None:
            derivative = (current - self.last_measurement) / DELTA_T
        else:
            derivative = 0.0
        d_out = -self.Kd * derivative

        tentative_i_out = self.Ki * self.integral

        tentative_power = p_out + tentative_i_out + d_out

        if tentative_power >= MAX_POWER and error > 0:
            pass
        elif tentative_power <= 0 and error < 0:
            pass
        else:
            self.integral += error * DELTA_T
        
        i_out = self.Ki * self.integral

        self.last_measurement = current
        power = p_out + i_out + d_out
        return max(0.0, min(power, MAX_POWER))


def run_simulation(kp, ki, kd, outdoor_temp, return_history=False):
    current_temp = outdoor_temp
    target_temp = 20.0
    model = ThermalModel(initial_temp=current_temp)
    pid = PIDController(Kp=kp, Ki=ki, Kd=kd)

    steps = 360  # 360ステップ(60分)

    total_error_score = 0.0
    temp_history = []
    time_history = []
    power_history = []

    for step in range(steps):
        t = step * DELTA_T

        t_out = outdoor_temp

        power = pid.calculate(target_temp, model.temp)

        model.update(power, t_out)

        if return_history:
            temp_history.append(model.temp)
            time_history.append(t/60)
            power_history.append(power)

        # --- AIの評価基準 (スコア計算) ---
        error = target_temp - model.temp
        total_error_score += error ** 2

    if return_history:
        return time_history, temp_history, power_history
    else:
        return total_error_score


def objective(trial):
    # 探索範囲の設定
    kp = trial.suggest_float('kp', 1000.0, 1000.0)
    ki = trial.suggest_float('ki', 0.0, 1000.0)
    kd = trial.suggest_float('kd', 0.0, 1000.0)

    scores = []
    for outdoor_temp in TEMP_CONDITIONS:
        score = run_simulation(kp, ki, kd, outdoor_temp, return_history=False)
        scores.append(score)

    average_score = sum(scores) / len(scores)
    return average_score


print("AIによるPID探索を開始します...")
study = optuna.create_study(direction='minimize')
study.optimize(objective, n_trials=100)

print("------------------------------------------------")
print(f"最適パラメータ: {study.best_params}")
print(f"その時の最小誤差スコア: {study.best_value:.2f}")
print("------------------------------------------------")


# result

VISUALIZATION_TEMP = 15.0

best_kp = study.best_params['kp']
best_ki = study.best_params['ki']
best_kd = study.best_params['kd']
t_best, temp_best, power_best = run_simulation(best_kp, best_ki, best_kd, VISUALIZATION_TEMP, return_history=True)

t_human, temp_human, power_human = run_simulation(1000, 5, 0, VISUALIZATION_TEMP, return_history=True)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

ax1.plot(t_best, temp_best, label=f'AI Tuned (Kp={best_kp:.1f}, Ki={best_ki:.2f}, Kd={best_kd:.1f})', linewidth=2, color='red')
ax1.plot(t_human, temp_human, label='Manual (Kp=1000, Ki=5, Kd=0)', linestyle='--', color='blue')
ax1.axhline(y=20.0, color='green', linestyle=':', label='Target (20C)')
ax1.set_title(f'Temperature (Outdoor Temp: {VISUALIZATION_TEMP}°C)')
ax1.set_xlabel('Time [min]')
ax1.set_ylabel('Temperature [C]')
ax1.legend()
ax1.grid(True)

ax2.plot(t_best, power_best, label='AI Tuned', linewidth=2, color='red')
ax2.plot(t_human, power_human, label='Manual', linestyle='--', color='blue')
ax2.set_title('Heater Power')
ax2.set_xlabel('Time [min]')
ax2.set_ylabel('Heater Power [W]')
ax2.set_ylim(0, MAX_POWER * 1.05)
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.show()