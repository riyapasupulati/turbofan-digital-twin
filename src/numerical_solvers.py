import numpy as np
from .health_dynamics import health_derivative, interpolate_settings

def integrate_health(time, settings_z, k, alpha, method="rk4", step_size=1.0):
    """Integrate the health ODE and return values at the requested time points."""
    time = np.asarray(time, dtype=float)
    settings_z = np.asarray(settings_z, dtype=float)
    if time.ndim != 1 or len(time) < 2:
        raise ValueError("time must be a one-dimensional array with at least two points.")
    if settings_z.shape[0] != len(time):
        raise ValueError("settings_z must have one row per time point.")
    if step_size <= 0:
        raise ValueError("step_size must be positive.")

    method = method.lower()
    if method not in {"euler", "rk4"}:
        raise ValueError("method must be 'euler' or 'rk4'.")

    health = np.empty(len(time), dtype=float)
    health[0] = 1.0

    for i in range(len(time) - 1):
        start, end = time[i], time[i + 1]
        n_steps = max(1, int(np.ceil((end - start) / step_size)))
        dt = (end - start) / n_steps
        current_time = start
        current_health = health[i]

        for _ in range(n_steps):
            u0 = interpolate_settings(time, settings_z, current_time)
            if method == "euler":
                slope = health_derivative(current_health, u0, k, alpha)
                current_health += dt * slope
            else:
                midpoint = current_time + 0.5 * dt
                endpoint = current_time + dt
                um = interpolate_settings(time, settings_z, midpoint)
                u1 = interpolate_settings(time, settings_z, endpoint)

                k1 = health_derivative(current_health, u0, k, alpha)
                k2 = health_derivative(current_health + 0.5*dt*k1, um, k, alpha)
                k3 = health_derivative(current_health + 0.5*dt*k2, um, k, alpha)
                k4 = health_derivative(current_health + dt*k3, u1, k, alpha)
                current_health += (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

            current_time += dt

        health[i + 1] = current_health

    return health
