import numpy as np

def operating_multiplier(settings_z, alpha):
    settings_z = np.asarray(settings_z, dtype=float)
    alpha = np.asarray(alpha, dtype=float)
    return 1.0 + settings_z @ alpha

def health_derivative(health, settings_z, k, alpha):
    return -float(k) * operating_multiplier(settings_z, alpha) * health

def interpolate_settings(time_grid, settings_grid, time_value):
    """Linearly interpolate standardized operating settings at a time value."""
    return np.array([
        np.interp(time_value, time_grid, settings_grid[:, j])
        for j in range(settings_grid.shape[1])
    ])
