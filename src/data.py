from pathlib import Path
import numpy as np
import pandas as pd
from .config import DATA_PATH

COLUMNS = (
    ["unit", "cycle", "setting_1", "setting_2", "setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)
SETTING_COLUMNS = ["setting_1", "setting_2", "setting_3"]

def load_fd001(path=DATA_PATH):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {path}. Place the original train_FD001.txt file "
            "in data/raw/."
        )
    frame = pd.read_csv(path, sep=r"\s+", header=None)
    if frame.shape[1] != 26:
        raise ValueError(
            f"Expected 26 columns in the FD001 file, found {frame.shape[1]}."
        )
    frame.columns = COLUMNS
    return frame

def get_engine(frame, unit_id):
    engine = frame.loc[frame["unit"] == unit_id].copy()
    if engine.empty:
        raise ValueError(f"Engine unit {unit_id} was not found.")
    engine = engine.sort_values("cycle").reset_index(drop=True)
    engine["time"] = engine["cycle"] - engine["cycle"].iloc[0]
    engine["tau"] = engine["time"] / max(float(engine["time"].iloc[-1]), 1.0)
    return engine

def standardize_settings(engine, reference=None):
    reference = engine if reference is None else reference
    means = reference[SETTING_COLUMNS].mean()
    scales = reference[SETTING_COLUMNS].std(ddof=1)
    scales = scales.mask(scales.abs() < 1e-12, 1.0)

    result = engine.copy()
    normalized = (result[SETTING_COLUMNS] - means) / scales
    # FD001's third operating setting is constant; represent it as zero.
    normalized["setting_3"] = 0.0
    for column in SETTING_COLUMNS:
        result[f"{column}_z"] = normalized[column]
    return result, means, scales

def load_engine_data(unit_id=1, path=DATA_PATH, reference_unit_id=None):
    frame = load_fd001(path)
    engine = get_engine(frame, unit_id)
    if reference_unit_id is None or reference_unit_id == unit_id:
        reference = engine
    else:
        reference = get_engine(frame, reference_unit_id)
    normalized, means, scales = standardize_settings(engine, reference)
    return frame, normalized, means, scales
