import numpy as np
from .config import SENSOR_NAME

def empirical_health(engine, sensor_name=SENSOR_NAME):
    """Scale a degradation-sensitive sensor to start at 1 and end at 0."""
    if sensor_name not in engine.columns:
        raise ValueError(f"{sensor_name} is not present in the engine data.")
    signal = engine[sensor_name].to_numpy(dtype=float)
    denominator = signal[-1] - signal[0]
    if abs(denominator) < 1e-12:
        raise ValueError(f"{sensor_name} has no endpoint change for this engine.")
    health = 1.0 - (signal - signal[0]) / denominator
    return health

def rmse(prediction, reference):
    prediction = np.asarray(prediction, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if prediction.shape != reference.shape:
        raise ValueError("prediction and reference must have the same shape.")
    return float(np.sqrt(np.mean((prediction - reference) ** 2)))

def relative_l2(prediction, reference):
    prediction = np.asarray(prediction, dtype=float)
    reference = np.asarray(reference, dtype=float)
    denominator = np.linalg.norm(reference)
    if denominator < 1e-12:
        raise ValueError("Reference vector has near-zero norm.")
    return float(np.linalg.norm(prediction - reference) / denominator)
