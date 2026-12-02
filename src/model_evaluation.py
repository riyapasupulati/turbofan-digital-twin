import numpy as np
from scipy.optimize import least_squares
from .numerical_solvers import integrate_health
from .sensor_analysis import rmse

def calibrate_parameters(time, settings_z, target_health, initial=None):
    """Fit k and three operating-condition coefficients against sensor health."""
    if initial is None:
        initial = np.array([0.004, 0.0, 0.0, 0.0], dtype=float)

    def residual(parameters):
        k = np.exp(parameters[0])
        alpha = parameters[1:]
        prediction = integrate_health(
            time, settings_z, k, alpha, method="rk4", step_size=1.0
        )
        return prediction - target_health

    result = least_squares(
        residual,
        np.r_[np.log(initial[0]), initial[1:]],
        max_nfev=5000,
    )
    return float(np.exp(result.x[0])), result.x[1:].copy(), result

def convergence_table(time, settings_z, k, alpha, step_sizes=(1.0, 0.5, 0.25, 0.125),
                      reference_step=0.01):
    reference = integrate_health(
        time, settings_z, k, alpha, method="rk4", step_size=reference_step
    )
    rows = []
    for h in step_sizes:
        euler = integrate_health(time, settings_z, k, alpha, "euler", h)
        rk4 = integrate_health(time, settings_z, k, alpha, "rk4", h)
        rows.append({
            "step_size": float(h),
            "euler_error": float(np.linalg.norm(euler-reference) / np.sqrt(len(time))),
            "rk4_error": float(np.linalg.norm(rk4-reference) / np.sqrt(len(time))),
        })
    return rows
