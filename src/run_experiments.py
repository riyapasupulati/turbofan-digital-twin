import json
import numpy as np
from .data import load_fd001, get_engine, standardize_settings
from .sensor_analysis import empirical_health, rmse
from .model_evaluation import calibrate_parameters, convergence_table
from .numerical_solvers import integrate_health
from .visualizations import plot_health_comparison, plot_convergence
from .config import DATA_PATH, FIGURE_DIR, METRIC_DIR

def prepare_engine(frame, unit_id, reference):
    engine = get_engine(frame, unit_id)
    engine, _, _ = standardize_settings(engine, reference)
    time_grid = engine["time"].to_numpy(dtype=float)
    setting_columns = [f"setting_{i}_z" for i in range(1, 4)]
    settings = engine[setting_columns].to_numpy(dtype=float)
    observed = empirical_health(engine)
    return engine, time_grid, settings, observed

def main():
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    frame = load_fd001(DATA_PATH)

    calibration_engine = get_engine(frame, 1)
    calibration_engine, _, _ = standardize_settings(calibration_engine)
    t1 = calibration_engine["time"].to_numpy(dtype=float)
    u1 = calibration_engine[[f"setting_{i}_z" for i in range(1, 4)]].to_numpy(dtype=float)
    h1 = empirical_health(calibration_engine)

    k, alpha, fit = calibrate_parameters(t1, u1, h1)
    euler1 = integrate_health(t1, u1, k, alpha, "euler", 1.0)
    rk41 = integrate_health(t1, u1, k, alpha, "rk4", 1.0)
    convergence1 = convergence_table(t1, u1, k, alpha)

    plot_health_comparison(
        t1, h1, euler1, rk41,
        "Engine health model — Unit 1",
        FIGURE_DIR / "unit1_health_comparison.png",
    )
    plot_convergence(convergence1, FIGURE_DIR / "unit1_solver_convergence.png")

    # Apply Unit 1 normalization statistics and fitted parameters to Unit 3.
    engine3, t3, u3, h3 = prepare_engine(frame, 3, calibration_engine)
    euler3 = integrate_health(t3, u3, k, alpha, "euler", 1.0)
    rk43 = integrate_health(t3, u3, k, alpha, "rk4", 1.0)
    plot_health_comparison(
        t3, h3, euler3, rk43,
        "Engine health model — Unit 3",
        FIGURE_DIR / "unit3_health_comparison.png",
    )

    metrics = {
        "dataset": "NASA C-MAPSS FD001",
        "rows": int(len(frame)),
        "engine_units": int(frame["unit"].nunique()),
        "sensor_channel": "sensor_13",
        "calibration_engine": 1,
        "evaluation_engine": 3,
        "fitted_parameters": {"k": k, "alpha": alpha.tolist()},
        "sensor_health_rmse": {
            "unit1_forward_euler": rmse(euler1, h1),
            "unit1_rk4": rmse(rk41, h1),
            "unit3_forward_euler": rmse(euler3, h3),
            "unit3_rk4": rmse(rk43, h3),
        },
        "unit1_convergence": convergence1,
        "optimizer_cost": float(fit.cost),
        "note": "Fresh results from the current repository implementation.",
    }
    (METRIC_DIR / "numerical_analysis.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
