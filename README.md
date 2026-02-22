# Rocket PINN

Physics-Informed Neural Network for rocket flight state estimation. Estimates altitude, velocity, and acceleration from noisy sensor data by embedding Newton's laws directly into the neural network's loss function.

## Results

| Method | Alt RMSE | Vel RMSE | Apogee Error |
|---|---|---|---|
| Raw Barometer | 5.04 m | — | — |
| Extended Kalman Filter | 2.23 m | 2.77 m/s | — |
| **PINN** | **2.89 m** | **2.95 m/s** | **0.08%** |

Tested on a simulated Cesaroni L1115 flight reaching 2,633 m apogee.

## How It Works

A 6-layer MLP maps time → [altitude, velocity]. The loss function combines sensor data fitting with a physics residual: PyTorch autograd computes dh/dt and dv/dt from the network output, then penalises violations of Newton's second law (m·dv/dt = Thrust − Drag − Weight) and kinematic constraints (dh/dt = v) at collocation points across the flight. The physics acts as a regulariser — the network cannot overfit sensor noise because noise doesn't obey the equations of motion.

## Project Structure

```
sim/                        # Flight simulation
  rocket_sim.py             # RK4 integrator with drag, thrust, gravity
  motor_data.py             # Cesaroni L1115 thrust curve + .eng loader
  noise_model.py            # Barometer, accelerometer, GPS noise models

pinn/                       # Physics-Informed Neural Network
  model.py                  # 6-layer MLP with tanh activations
  physics.py                # Autograd physics residual computation
  train.py                  # Adam → L-BFGS two-phase training

baselines/
  kalman_filter.py          # Extended Kalman Filter for comparison

viz/
  index.html                # Mission-control-style web dashboard

openrocket_analysis/        # OpenRocket CSV flight data analyzer
  analyze.py                # Parses exports, generates flight reports

run.py                      # Main pipeline: simulate → train → evaluate → export
```

## Quick Start

```bash
pip install -r requirements.txt
python run.py
python -m http.server 8080    # open http://localhost:8080/viz/
```

## Tech Stack

Python, PyTorch, NumPy/SciPy, Chart.js
