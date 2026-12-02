from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "train_FD001.txt"
FIGURE_DIR = ROOT / "results" / "figures"
METRIC_DIR = ROOT / "results" / "metrics"

SENSOR_NAME = "sensor_13"
