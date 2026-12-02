import argparse
import json
import time
import numpy as np
import torch
from .data import load_fd001, get_engine, standardize_settings
from .sensor_analysis import empirical_health, relative_l2, rmse
from .numerical_solvers import integrate_health
from .pinn_architecture import HealthPINN
from .config import DATA_PATH, FIGURE_DIR, METRIC_DIR

REPORTED_PARAMETERS = {
    "k": 0.004219647,
    "alpha": [0.0, 0.629480139, 0.0],
}

def moving_average(values, window):
    values = np.asarray(values, dtype=float)
    if window <= 1:
        return values.copy()
    if window % 2 == 0:
        raise ValueError("moving-average window must be odd.")
    pad = window // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    kernel = np.ones(window) / window
    return np.convolve(padded, kernel, mode="valid")

def train_pinn(engine_id=1, steps=1000, data_weight=0.0, hidden_layers=(20,),
               smoothing_window=1, seed=42, dataset_path=DATA_PATH):
    torch.manual_seed(seed)
    np.random.seed(seed)

    frame = load_fd001(dataset_path)
    engine = get_engine(frame, engine_id)
    # Match the reference normalization: sample standard deviation (ddof=1).
    engine, _, _ = standardize_settings(engine)
    time_grid = engine["time"].to_numpy(dtype=float)
    T = float(time_grid[-1])
    tau = (time_grid / max(T, 1.0)).reshape(-1, 1)

    setting_cols = [f"setting_{i}_z" for i in range(1, 4)]
    settings = engine[setting_cols].to_numpy(dtype=float)
    if smoothing_window > 1:
        settings = np.column_stack([
            moving_average(settings[:, j], smoothing_window)
            for j in range(settings.shape[1])
        ])

    empirical = empirical_health(engine)
    k = REPORTED_PARAMETERS["k"]
    alpha = np.asarray(REPORTED_PARAMETERS["alpha"], dtype=float)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tau_tensor = torch.tensor(tau, dtype=torch.float32, device=device, requires_grad=True)
    forcing = 1.0 + settings @ alpha
    forcing_tensor = torch.tensor(forcing.reshape(-1, 1), dtype=torch.float32, device=device)
    empirical_tensor = torch.tensor(empirical.reshape(-1, 1), dtype=torch.float32, device=device)

    model = HealthPINN(hidden_layers=hidden_layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    history = {"total": [], "physics": [], "data": []}

    start = time.perf_counter()
    for _ in range(steps):
        optimizer.zero_grad()
        prediction = model(tau_tensor)
        derivative = torch.autograd.grad(
            prediction,
            tau_tensor,
            grad_outputs=torch.ones_like(prediction),
            create_graph=True,
        )[0]
        residual_scaled = derivative + (k * T) * forcing_tensor * prediction
        physics_loss = torch.mean(residual_scaled ** 2)
        data_loss = torch.mean((prediction - empirical_tensor) ** 2)
        loss = physics_loss + float(data_weight) * data_loss
        loss.backward()
        optimizer.step()

        history["total"].append(float(loss.detach().cpu()))
        history["physics"].append(float(physics_loss.detach().cpu()))
        history["data"].append(float(data_loss.detach().cpu()))

    elapsed = time.perf_counter() - start
    with torch.no_grad():
        predicted = model(tau_tensor).cpu().numpy().ravel()

    # Numerical reference uses the same forcing used in PINN training.
    reference = integrate_health(
        time_grid, settings, k, alpha, method="rk4", step_size=0.01
    )
    result = {
        "engine_id": int(engine_id),
        "steps": int(steps),
        "hidden_layers": list(hidden_layers),
        "data_weight": float(data_weight),
        "smoothing_window": int(smoothing_window),
        "device": str(device),
        "training_seconds": float(elapsed),
        "relative_l2_vs_rk4": relative_l2(predicted, reference),
        "rmse_vs_empirical": rmse(predicted, empirical),
        "time": time_grid,
        "tau": tau.ravel(),
        "empirical_health": empirical,
        "rk4_health": reference,
        "pinn_health": predicted,
        "loss_history": history,
    }
    return result

def save_result(result, label="pinn"):
    import matplotlib.pyplot as plt
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    METRIC_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(result["time"], result["empirical_health"], label="Sensor-derived health", alpha=0.65)
    ax.plot(result["time"], result["rk4_health"], label="RK4 reference")
    ax.plot(result["time"], result["pinn_health"], label="PINN")
    ax.set_xlabel("Operating cycle")
    ax.set_ylabel("Health index")
    ax.set_title("PINN and numerical health estimates")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"{label}_health_comparison.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogy(result["loss_history"]["physics"], label="Physics loss")
    ax.semilogy(np.maximum(result["loss_history"]["data"], 1e-16), label="Sensor-data loss")
    ax.set_xlabel("Training iteration")
    ax.set_ylabel("Loss")
    ax.set_title("PINN training history")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"{label}_training_loss.png", dpi=180)
    plt.close(fig)

    serializable = {
        key: value for key, value in result.items()
        if key not in {"time", "tau", "empirical_health", "rk4_health", "pinn_health", "loss_history"}
    }
    (METRIC_DIR / f"{label}_metrics.json").write_text(json.dumps(serializable, indent=2))
    np.savez_compressed(
        METRIC_DIR / f"{label}_predictions.npz",
        time=result["time"],
        tau=result["tau"],
        empirical_health=result["empirical_health"],
        rk4_health=result["rk4_health"],
        pinn_health=result["pinn_health"],
    )

def main():
    parser = argparse.ArgumentParser(description="Train a PINN for turbofan engine health dynamics.")
    parser.add_argument("--unit", type=int, default=1)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--data-weight", type=float, default=0.0)
    parser.add_argument("--layers", type=int, nargs="+", default=[20])
    parser.add_argument("--smoothing-window", type=int, default=1)
    parser.add_argument("--label", default="pinn_unit1")
    args = parser.parse_args()

    result = train_pinn(
        engine_id=args.unit,
        steps=args.steps,
        data_weight=args.data_weight,
        hidden_layers=tuple(args.layers),
        smoothing_window=args.smoothing_window,
    )
    save_result(result, args.label)
    print(json.dumps({
        "engine_id": result["engine_id"],
        "relative_l2_vs_rk4": result["relative_l2_vs_rk4"],
        "rmse_vs_empirical": result["rmse_vs_empirical"],
        "training_seconds": result["training_seconds"],
        "device": result["device"],
    }, indent=2))

if __name__ == "__main__":
    main()
