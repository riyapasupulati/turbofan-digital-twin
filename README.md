# Turbofan Engine Digital Twin

**Physics-based degradation modeling · Numerical simulation · Physics-informed machine learning**

This project explores how a turbofan engine's operating conditions can be connected to an evolving estimate of engine health. Using NASA's C-MAPSS FD001 run-to-failure data, I built a degradation model from an ordinary differential equation, compared two numerical solvers, and implemented a physics-informed neural network (PINN) to solve the same dynamics.

The main question is whether a neural network trained to respect the governing physics can reproduce the numerical solution, and how its behavior changes when sensor-derived health measurements are included.

## What the project includes

- A health-decay model driven by measured engine operating settings.
- Parameter calibration against a sensor-derived health index.
- Forward Euler and fourth-order Runge–Kutta (RK4) solvers.
- Step-size and convergence analysis using a fine-step RK4 reference.
- A PyTorch PINN trained with automatic differentiation.
- Experiments with network size, smoothed operating settings, and an optional sensor-data loss.
- Engine-to-engine evaluation using parameters calibrated on one engine and applied to another.

## Model

The health state \(H(t)\) follows

\[
\frac{dH}{dt}=-k\,g(u(t))H(t), \qquad H(0)=1,
\]

with operating-condition multiplier

\[
g(u(t))=1+\alpha_1\tilde u_1(t)+\alpha_2\tilde u_2(t)+\alpha_3\tilde u_3(t).
\]

Here, \(u(t)\) contains the three measured operating settings and \(\tilde u_i(t)\) are standardized settings. In FD001, the third setting is constant, so its standardized value is set to zero.

The sensor-derived health index is

\[
H_{\mathrm{emp}}(t)=1-\frac{s(t)-s(0)}{s(T)-s(0)},
\]

where \(s(t)\) is sensor 13, \(s(0)\) is its first reading, and \(s(T)\) is its final reading for the selected engine. This maps the first and final observations to 1 and 0. It is a normalized sensor proxy, not a direct measurement of physical engine health.

## PINN formulation

The PINN uses normalized time \(\tau=t/T\). Its physics residual is scaled by \(T\):

\[
\hat r_\theta(\tau)=
\frac{dH_\theta}{d\tau}
+kTg(u(t))H_\theta(\tau).
\]

The network derivative is calculated with PyTorch automatic differentiation. The initial condition can be imposed directly with

\[
H_\theta(\tau)=1+\tau N_\theta(\tau).
\]

The training objective combines the physics residual with an optional sensor-data term. Setting the data-loss weight to zero makes the network act as an ODE solver; a positive weight also pulls the prediction toward the sensor-derived health curve.

## Data

The analysis uses NASA's **C-MAPSS FD001** training data. The file `train_FD001.txt` contains complete run-to-failure trajectories. The FD001 training subset contains 100 engine units and 20,631 observations, with three operating settings and 21 sensor channels.

The dataset is not redistributed in this repository. Obtain it from the [NASA Prognostics Center of Excellence data repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) and place the original file here:

```text
data/
└── raw/
    └── train_FD001.txt
```

## Reported reference results

The following values are transcribed from the project's analysis reports. They are included as historical reference points; they are **not presented as outputs freshly reproduced by the reorganized code in this repository**. Run the scripts with the dataset to generate new outputs.

### Numerical health model

| Engine | Solver | RMSE against sensor-derived health |
|---|---|---:|
| Unit 1 | Forward Euler | 0.160626 |
| Unit 1 | RK4 | 0.160873 |
| Unit 3 | Forward Euler | 0.191065 |
| Unit 3 | RK4 | 0.190722 |

The reported Unit 1 calibration parameters were \(k=0.004219647\), \(\alpha_1=0\), \(\alpha_2=0.629480139\), and \(\alpha_3=0\). The Unit 3 comparison reused the Unit 1 parameters without recalibration.

### PINN experiments

| Experiment | Relative \(L_2\) error |
|---|---:|
| Exponential test, scaled residual, 192 collocation points | 0.146204 |
| Exponential test, unscaled residual, 192 collocation points | 0.268517 |
| Exponential test, 10 collocation points | 0.062427 |
| Exponential test, 50 collocation points | 0.041240 |
| Exponential test, 200 collocation points | 0.064450 |
| Unit 1, one hidden layer with 20 neurons | 0.040787 |
| Unit 1, three hidden layers with 50 neurons each | 0.041487 |
| Unit 1, 9-cycle smoothed operating settings | 0.007365 |

For the Unit 1 PINN, the reported training times were approximately 3.69 seconds for the smaller network and 7.22 seconds for the larger network. The fine-step RK4 reference took approximately 0.048 seconds in that run. These timings depend on hardware and software environment.

Adding the sensor-data term changed the relative error against RK4 from 0.041051 to 0.032793 and the RMSE against sensor-derived health from 0.165672 to 0.162717. This is expected: with a data term, the network is no longer solving only the ODE and initial condition.

## Repository layout

```text
turbofan-digital-twin/
├── data/
│   ├── raw/
│   └── README.md
├── results/
│   ├── figures/
│   └── metrics/
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── health_dynamics.py
│   ├── numerical_solvers.py
│   ├── sensor_analysis.py
│   ├── pinn_architecture.py
│   ├── pinn_training.py
│   ├── model_evaluation.py
│   ├── visualizations.py
│   └── run_experiments.py
├── .gitignore
└── requirements.txt
```

## Setup

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/riyapasupulati/turbofan-digital-twin.git
cd turbofan-digital-twin

python -m venv .venv
```

Activate the environment:

```bash
# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Place `train_FD001.txt` in `data/raw/`.

## Run the numerical analysis

```bash
python -m src.run_experiments
```

This generates the numerical-model figures and a JSON metrics file under `results/`.

## Train the PINN

```bash
python -m src.pinn_training
```

The default run trains the Unit 1 model with the physics loss and initial condition. Optional arguments are available:

```bash
python -m src.pinn_training --unit 1 --steps 1000 --data-weight 0
python -m src.pinn_training --unit 1 --steps 1000 --data-weight 1
```

## Notes on implementation and reproducibility

The Python modules in this repository are a clean, documented implementation reconstructed from the recorded model specification and experiment reports; they are not the original working files. The reference values above are preserved separately from fresh outputs generated by these scripts. Small differences are possible because of optimization initialization, library versions, and hardware.

The sensor-derived health index is only a proxy built from one sensor channel. It should not be interpreted as a certified remaining-useful-life estimate or a direct physical measurement of engine condition.

## References

- NASA Prognostics Center of Excellence, C-MAPSS turbofan engine degradation data.
- Raissi, M., Perdikaris, P., and Karniadakis, G. E. (2019). “Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations.” *Journal of Computational Physics*.
