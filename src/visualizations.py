from pathlib import Path
import matplotlib.pyplot as plt

def plot_health_comparison(time, empirical, euler, rk4, title, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(time, empirical, label="Sensor-derived health", alpha=0.65)
    ax.plot(time, euler, label="Forward Euler")
    ax.plot(time, rk4, label="RK4")
    ax.set_xlabel("Operating cycle")
    ax.set_ylabel("Health index")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)

def plot_convergence(rows, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    steps = [row["step_size"] for row in rows]
    euler = [row["euler_error"] for row in rows]
    rk4 = [row["rk4_error"] for row in rows]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(steps, euler, "o-", label="Forward Euler")
    ax.loglog(steps, rk4, "s-", label="RK4")
    ax.set_xlabel("Step size")
    ax.set_ylabel("RMS difference from fine-step RK4")
    ax.set_title("Numerical solver convergence")
    ax.legend()
    ax.invert_xaxis()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
